"""
Second round of the per-layer selector (docs/PLAN.md item 23): budget-constrained local search that scores full
configurations with the 30-epoch fine-tune proxy (3 seeds, each paired with the dense init of the same seed) instead
of the one-slot additive model, whose optimism the first round exposed.

Each iteration takes the best measured configuration within the cycle budget as the centre, lists its neighbours
(one or two slots changed, cycles in [budget - window, budget]), measures k of them (k - n_random ranked by the
additive model, n_random at random) and adds them to the archive. Afterwards the top configurations are trained from
scratch (flow.train, 500 epochs) and quantization-aware trained (w4a6), each step a tools/training.sh queue.

  python -m flow.search --filters 24 --budget 152424 --iters 5 --k 8 --train_top 2
Archive: runs/analysis/search_f{f}_{budget}.json
"""
import argparse
import itertools
import json
import random
import subprocess
import time
from pathlib import Path

from flow.models import SLOTS, parse_layers
from flow.select import FT, ROOT, SEL, candidates, cost, load_sensitivity, predict, spec, write_train_jobs

TS = ROOT / "tools" / "training.sh"


def log(msg):
    print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


def measured(f, seeds, metric="final_val_acc"):
    """spec -> {seed: acc} for every full configuration fine-tuned in runs/sel"""
    out = {}
    for r in SEL.glob(f"sel_f{f}_s*_*/result.json"):
        res = json.loads(r.read_text())
        if res["seed"] in seeds:
            out.setdefault(res["layers"], {})[res["seed"]] = res[metric]
    return out


def unit(name):
    return "train-" + name.replace(".", "_")


def run_queue(path, parallel):
    """start a tools/training.sh queue on a job file and block until every job's service has ended"""
    names = [line.split()[0] for line in path.read_text().splitlines() if line.strip()]
    qlog = ROOT / "runs" / "logs" / f"queue_{path.stem}.log"
    subprocess.run(["bash", str(TS), "queue", str(parallel), str(path)], check=True, capture_output=True)
    time.sleep(30)
    while True:
        done = qlog.exists() and "queue empty" in qlog.read_text()
        active = subprocess.run(["systemctl", "--user", "is-active", "--quiet", *map(unit, names)]).returncode == 0
        if done and not active:
            return
        time.sleep(30)


def neighbours(f, centre, budget, window):
    cands = {s: [(k, r) for k, r, _ in opts] for s, opts in candidates(f).items()}
    cur = parse_layers(centre)
    out = set()
    for n_changed in (1, 2):
        for slots in itertools.combinations(SLOTS, n_changed):
            for opts in itertools.product(*(cands[s] for s in slots)):
                lay = dict(cur)
                for s, o in zip(slots, opts):
                    lay[s] = o if o[0] != "dense" else ("dense", None)
                if any(lay[s] == cur[s] for s in slots):
                    continue
                c = cost(f, lay)["cycles"]
                if budget - window <= c <= budget:
                    out.add(spec(lay))
    return sorted(out)


def main(args):
    seeds = [int(s) for s in args.seeds.split(",")]
    rng = random.Random(args.rng)
    f, B = args.filters, args.budget
    _, delta, _ = load_sensitivity(f)
    archive_path = ROOT / "runs" / "analysis" / f"search_f{f}_{B}.json"
    history = []

    def table():
        m = measured(f, seeds)
        rows = [{"layers": sp, "cycles": cost(f, sp)["cycles"], "acc": sum(v.values()) / len(v),
                 "per_seed": [v[s] for s in seeds]} for sp, v in m.items() if all(s in v for s in seeds)]
        return sorted([r for r in rows if r["cycles"] <= B], key=lambda r: -r["acc"])

    for it in range(args.iters):
        rows = table()
        centre = rows[0]["layers"]
        log(f"iteration {it}: centre {centre} ({rows[0]['acc'] * 100:.2f}, {rows[0]['cycles']} cycles); "
            f"{len(rows)} configurations measured within the budget")
        seen = set(measured(f, seeds))
        nb = [sp for sp in neighbours(f, centre, B, args.window) if sp not in seen]
        ranked = sorted(nb, key=lambda sp: -predict(f, delta, sp))
        pick = ranked[:args.k - args.n_random]
        rest = [sp for sp in nb if sp not in pick]
        pick += rng.sample(rest, min(args.n_random, len(rest)))
        log(f"  {len(nb)} new neighbours, measuring {len(pick)}: {pick}")
        path = SEL / f"search_f{f}_{B}_it{it}.txt"
        path.write_text("".join(
            f"sel_f{f}_s{s}_{sp} --filters {f} --seed {s} --layers {sp} --init runs/resnet8_f{f}_s{s} "
            f"--run_name sel_f{f}_s{s}_{sp} " + FT.format(ep=args.epochs) + "\n" for sp in pick for s in seeds))
        run_queue(path, args.parallel)
        history.append({"iteration": it, "centre": centre, "measured": pick})
        archive_path.write_text(json.dumps({"budget": B, "history": history, "table": table()}, indent=1))

    rows = table()
    log("top configurations: " + "; ".join(f"{r['layers']} {r['acc'] * 100:.2f}" for r in rows[:5]))
    archive_path.write_text(json.dumps({"budget": B, "history": history, "table": rows}, indent=1))
    if args.train_top:
        top = [r["layers"] for r in rows if r["layers"] not in args.skip_train.split(",")][:args.train_top]
        train, qat = write_train_jobs(f, top, seeds, f"search{B}")
        log(f"training from scratch: {top}")
        run_queue(train, args.parallel)
        log("QAT w4a6")
        run_queue(qat, args.parallel)
    log("done")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--filters", type=int, default=24)
    p.add_argument("--budget", type=int, default=152424)
    p.add_argument("--window", type=int, default=8000, help="neighbours use at least budget - window cycles")
    p.add_argument("--iters", type=int, default=5)
    p.add_argument("--k", type=int, default=8, help="configurations measured per iteration")
    p.add_argument("--n_random", type=int, default=3)
    p.add_argument("--seeds", default="0,1,2")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--parallel", type=int, default=8)
    p.add_argument("--rng", type=int, default=0)
    p.add_argument("--train_top", type=int, default=2, help="train the best N from scratch + QAT afterwards")
    p.add_argument("--skip_train", default="s8.s8.s16.s16.s32.f24,s8.s8.s8.s24.s24.s48",
                   help="already trained from scratch")
    main(p.parse_args())
