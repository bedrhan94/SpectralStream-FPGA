"""
Hardware-aware per-layer selection of decomposition type and rank for the shared core (rtl/net_core.sv).

Cost (exact for net_core, PAR x PAR engine): every conv layer takes h_out * w_out * ceil(c_out/PAR) * kh * kw *
ceil(c_in/PAR) cycles plus a fixed per-layer overhead (24 cycles, matches the board's CYCLES counter); conv0's
uint8 pixels are split into two AW-bit halves (3 channels -> 6 lanes, one pass). Identity shortcuts are fused
into conv2, projection shortcuts are stride-2 1x1 convs.

  python -m flow.select --filters 24 --candidates          # per-slot options and their cycles
  python -m flow.select --filters 24 --check               # cost model vs the two board designs
"""
import argparse
import itertools
import json
import math
from pathlib import Path

from flow.models import SLOTS, parse_layers

ROOT = Path(__file__).resolve().parent.parent
PAR = 8
OVERHEAD = 24  # cycles per layer on net_core (descriptor load, pipeline fill/drain)


def slot_shapes(f):
    """slot -> (c_in, c_out, h_in, stride)"""
    return {"stack1.conv1": (f, f, 32, 1), "stack1.conv2": (f, f, 32, 1),
            "stack2.conv1": (f, 2 * f, 32, 2), "stack2.conv2": (2 * f, 2 * f, 16, 1),
            "stack3.conv1": (2 * f, 4 * f, 16, 2), "stack3.conv2": (4 * f, 4 * f, 8, 1)}


def slot_layers(c_in, c_out, h, s, kind, r):
    """-> list of (c_in, c_out, kh, kw, h_out, w_out) for one 3x3 slot"""
    ho = h // s
    if kind == "dense":
        return [(c_in, c_out, 3, 3, ho, ho)]
    if kind == "spatial":  # 3x1 stride (s,1) at full width, then 1x3 stride (1,s)
        return [(c_in, r, 3, 1, ho, h), (r, c_out, 1, 3, ho, ho)]
    return [(c_in, r, 3, 3, ho, ho), (r, c_out, 1, 1, ho, ho)]


def layer_cycles(c_in, c_out, kh, kw, ho, wo, par=PAR):
    return ho * wo * math.ceil(c_out / par) * kh * kw * math.ceil(c_in / par) + OVERHEAD


def slot_cycles(f, slot, kind, r, par=PAR):
    return sum(layer_cycles(*L, par=par) for L in slot_layers(*slot_shapes(f)[slot], kind, r))


def fixed_cycles(f, par=PAR):
    """conv0 (pixels split into two halves) and the two projection shortcuts"""
    conv0 = 32 * 32 * math.ceil(f / par) * 9 * math.ceil(2 * 3 / par) + OVERHEAD
    sc = sum(layer_cycles(c, 2 * c, 1, 1, h // 2, h // 2, par) for c, h in ((f, 32), (2 * f, 16)))
    return conv0 + sc


def cost(f, layers, par=PAR):
    """layers: spec string or parse_layers dict -> dict(cycles, mults, weight_words, act_words, slots)"""
    if isinstance(layers, str):
        layers = parse_layers(layers)
    per = {s: slot_cycles(f, s, *layers[s], par=par) for s in SLOTS}
    mults = 32 * 32 * 3 * f * 9 + 16 * 16 * f * 2 * f + 8 * 8 * 2 * f * 4 * f
    w_words = math.ceil(f / par) * 9  # conv0
    w_words += math.ceil(2 * f / par) * math.ceil(f / par) + math.ceil(4 * f / par) * math.ceil(2 * f / par)
    act = [32 * 32 * math.ceil(f / par), 16 * 16 * math.ceil(2 * f / par), 8 * 8 * math.ceil(4 * f / par)]
    out_words = act[0] + act[1] + act[2]  # conv0 and the two projection shortcuts
    for s in SLOTS:
        for ci, co, kh, kw, ho, wo in slot_layers(*slot_shapes(f)[s], *layers[s]):
            mults += ho * wo * co * ci * kh * kw
            w_words += math.ceil(co / par) * kh * kw * math.ceil(ci / par)
            act.append(ho * wo * math.ceil(co / par))
            out_words += ho * wo * math.ceil(co / par)
    # out_words: PAR-lane output words written per inference = requant-stage operations and region RAM writes
    return {"cycles": fixed_cycles(f, par) + sum(per.values()), "mults": mults, "weight_words": w_words,
            "act_words": max(act), "out_words": out_words, "slots": per}


def candidates(f, multiple=8, par=PAR):
    """slot -> list of (kind, rank, cycles): dense plus every aligned rank that needs fewer cycles than dense"""
    out = {}
    for s, (ci, co, h, st) in slot_shapes(f).items():
        dense = slot_cycles(f, s, "dense", None, par)
        opts = [("dense", None, dense)]
        for kind, rmax in (("spatial", 3 * min(ci, co)), ("filter", min(co, 9 * ci))):
            for r in range(multiple, rmax + 1, multiple):
                c = slot_cycles(f, s, kind, r, par)
                # net_core prefetches the residual operand between two outputs: the slot's last layer in a conv2
                # (residual) slot needs kh*kw*ceil(c_in/PAR) >= 3, which a filter split's 1x1 has only for r >= 3*PAR
                residual_ok = not (s.endswith("conv2") and kind == "filter" and math.ceil(r / par) < 3)
                if c < dense and residual_ok:
                    opts.append((kind, r, c))
        out[s] = opts
    return out


def spec(layers):
    """parse_layers dict -> spec string"""
    return ".".join("d" if layers[s][0] == "dense" else f"{layers[s][0][0]}{layers[s][1]}" for s in SLOTS)


# ------------------------------------------------------------------ accuracy side (one-slot fine-tunes)
SEL = ROOT / "runs" / "sel"
FT = "--epochs {ep} --eval_every {ep} --lr 2e-4 --lr_decay 0.92 --no_test --out_dir runs/sel"


def single_slot_specs(f):
    """dense control plus every candidate of every slot with all other slots dense"""
    out = ["d.d.d.d.d.d"]
    for j, (s, opts) in enumerate(candidates(f).items()):
        for k, r, _ in opts[1:]:
            toks = ["d"] * len(SLOTS)
            toks[j] = f"{k[0]}{r}"
            out.append(".".join(toks))
    return out


def write_jobs(f, seeds, epochs, extra=()):
    """job file for tools/training.sh queue: fine-tune each spec from the dense run of the same seed"""
    SEL.mkdir(parents=True, exist_ok=True)
    lines = []
    for seed in seeds:
        for sp in list(single_slot_specs(f)) + list(extra):
            name = f"sel_f{f}_s{seed}_{sp}"
            lines.append(f"{name} --filters {f} --seed {seed} --layers {sp} --init runs/resnet8_f{f}_s{seed} "
                         f"--run_name {name} " + FT.format(ep=epochs))
    path = SEL / f"jobs_f{f}_{'_'.join(map(str, seeds))}.txt"
    path.write_text("\n".join(lines) + "\n")
    return path, len(lines)


def write_train_jobs(f, specs, seeds, tag, config="w4a6"):
    """from-scratch training (flow.train, 500 epochs) and the QAT that follows it, one job file each"""
    SEL.mkdir(parents=True, exist_ok=True)
    train, qat = [], []
    for sp in specs:
        for seed in seeds:
            run = f"resnet8_f{f}_L{sp}_s{seed}"
            train.append(f"f{f}_L{sp}_s{seed} --filters {f} --layers {sp} --seed {seed}")
            qat.append(f"qat2_{run}_{config} -m flow.qat --run runs/{run} --config {config} --epochs 30")
    paths = SEL / f"train_{tag}.txt", SEL / f"qat_{tag}.txt"
    paths[0].write_text("\n".join(train) + "\n")
    paths[1].write_text("\n".join(qat) + "\n")
    return paths


def isotonic(y):
    """pool-adjacent-violators: non-decreasing least-squares fit"""
    blocks = [[v, 1] for v in y]
    i = 0
    while i < len(blocks) - 1:
        if blocks[i][0] > blocks[i + 1][0]:
            (a, n), (b, m) = blocks[i], blocks[i + 1]
            blocks[i:i + 2] = [[(a * n + b * m) / (n + m), n + m]]
            i = max(i - 1, 0)
        else:
            i += 1
    return [v for v, n in blocks for _ in range(n)]


def load_sensitivity(f, metric="final_val_acc"):
    """-> control accuracy, {slot: {(kind, r): delta}} averaged over seeds, monotone in rank per (slot, kind)"""
    runs = {}
    for d in SEL.glob(f"sel_f{f}_s*_*"):
        r = d / "result.json"
        if r.exists():
            res = json.loads(r.read_text())
            runs.setdefault(res["layers"], {})[res["seed"]] = res[metric]
    ctrl = runs.pop("d.d.d.d.d.d")
    seeds = sorted(ctrl)
    delta = {s: {("dense", None): 0.0} for s in SLOTS}
    raw = {}
    for sp, acc in runs.items():
        lay = parse_layers(sp)
        changed = [s for s in SLOTS if lay[s][0] != "dense"]
        if len(changed) != 1 or any(x not in acc for x in seeds):
            continue
        s = changed[0]
        raw.setdefault((s, lay[s][0]), []).append((lay[s][1], sum(acc[x] - ctrl[x] for x in seeds) / len(seeds)))
    for (s, kind), pts in raw.items():
        pts.sort()
        for (r, _), v in zip(pts, isotonic([min(v, 0.0) for _, v in pts])):
            delta[s][(kind, r)] = v
    return sum(ctrl.values()) / len(ctrl), delta, seeds


def pareto(f, delta):
    """additive model -> Pareto front of (cycles, predicted delta, layers dict), cycles ascending"""
    cyc = {s: {(k, r): c for k, r, c in opts} for s, opts in candidates(f).items()}
    front = [(fixed_cycles(f), 0.0, {})]
    for s in SLOTS:
        new = [(c + cyc[s][o], d + dv, {**lay, s: o}) for c, d, lay in front for o, dv in delta[s].items() if o in cyc[s]]
        new.sort(key=lambda x: (x[0], -x[1]))
        front, best = [], -1e9
        for x in new:
            if x[1] > best + 1e-12:
                front.append(x)
                best = x[1]
    return front


def predict(f, delta, layers):
    if isinstance(layers, str):
        layers = parse_layers(layers)
    return sum(delta[s][layers[s] if layers[s][0] != "dense" else ("dense", None)] for s in SLOTS)


def select(f, budgets, refs, metric="final_val_acc"):
    """Pareto front of the additive model, best config per cycle budget, and the additivity check on refs"""
    ctrl, delta, seeds = load_sensitivity(f, metric)
    front = pareto(f, delta)
    picks = []
    for b in budgets:
        ok = [x for x in front if x[0] <= b]
        if ok:
            c, d, lay = ok[-1]
            picks.append({"budget": b, "layers": spec(lay), "cycles": c, "pred": ctrl + d, **{
                k: v for k, v in cost(f, lay).items() if k in ("mults", "act_words", "out_words")}})
    checks = []
    for r in refs:
        acc = []
        for x in seeds:
            res = SEL / f"sel_f{f}_s{x}_{r}" / "result.json"
            if res.exists():
                acc.append(json.loads(res.read_text())[metric])
        same = [x for x in front if x[1] >= predict(f, delta, r) - 1e-12]
        checks.append({"layers": r, "cycles": cost(f, r)["cycles"], "pred": ctrl + predict(f, delta, r),
                       "measured": sum(acc) / len(acc) if acc else None, "n": len(acc),
                       "front_same_pred": {"layers": spec(same[0][2]), "cycles": same[0][0]} if same else None})
    out = {"filters": f, "metric": metric, "seeds": seeds, "control": ctrl,
           "delta": {s: {f"{k[0]}{r or ''}": v for (k, r), v in d.items()} for s, d in delta.items()},
           "front": [{"cycles": c, "pred": ctrl + d, "layers": spec(lay)} for c, d, lay in front],
           "picks": picks, "checks": checks}
    (ROOT / "runs" / "analysis" / f"select_f{f}.json").write_text(json.dumps(out, indent=1))
    return out


def main(args):
    if args.select:
        out = select(args.filters, [int(b) for b in args.budgets.split(",")], [x for x in args.extra.split(",") if x])
        print(f"control (dense f{args.filters}, fine-tuned): {out['control']:.4f}, seeds {out['seeds']}")
        for s, d in out["delta"].items():
            print(f"  {s:13s} " + " ".join(f"{k}:{v * 100:+.2f}" for k, v in d.items()))
        print(f"Pareto front: {len(out['front'])} points")
        for x in out["picks"]:
            print(f"  budget {x['budget']:6d}: {x['layers']:28s} cycles {x['cycles']:6d} pred {x['pred'] * 100:.2f} "
                  f"out_words {x['out_words']}")
        for x in out["checks"]:
            m = f"{x['measured'] * 100:.2f} (n={x['n']})" if x["measured"] is not None else "-"
            print(f"  check {x['layers']:28s} cycles {x['cycles']:6d} pred {x['pred'] * 100:.2f} measured {m}; "
                  f"same pred on the front: {x['front_same_pred']}")
    if args.train:
        for path in write_train_jobs(args.filters, args.train.split(","), [int(s) for s in args.seeds.split(",")],
                                     args.tag):
            print(path)
    if args.jobs:
        path, n = write_jobs(args.filters, [int(s) for s in args.seeds.split(",")], args.epochs,
                             [x for x in args.extra.split(",") if x])
        print(f"{n} jobs -> {path}")
    if args.check:
        for name, f, layers, board in (("f16_s0_w4a6_qat", 16, "d.d.d.d.d.d", 207064),
                                       ("f24_spatial0.305_m8_s0_w4a6_qat", 24, "s8.s8.s8.s24.s24.s48", 152424)):
            c = cost(f, layers)
            net = json.loads((ROOT / "runs" / "net" / name / "net.json").read_text())
            print(f"{name}: model {c['cycles']}, board {board}, net.json conv_cycles {net['conv_cycles']} "
                  f"(+{OVERHEAD}/layer = {net['conv_cycles'] + OVERHEAD * len(net['plan'])})")
    if args.candidates:
        cands = candidates(args.filters)
        for s, opts in cands.items():
            print(s, " ".join(f"{k[0]}{r or ''}:{c}" for k, r, c in opts))
        n = math.prod(len(o) for o in cands.values())
        print(f"{n} configurations; dense f{args.filters}: {cost(args.filters, 'd.d.d.d.d.d')['cycles']} cycles")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--filters", type=int, default=24)
    p.add_argument("--check", action="store_true")
    p.add_argument("--candidates", action="store_true")
    p.add_argument("--jobs", action="store_true", help="write the one-slot fine-tune job file (runs/sel/)")
    p.add_argument("--seeds", default="0,1,2")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--extra", default="", help="comma-separated extra specs to fine-tune (additivity checks)")
    p.add_argument("--select", action="store_true", help="Pareto front + picks from the finished fine-tunes")
    p.add_argument("--budgets", default="100000,125000,152424,175000,207064")
    p.add_argument("--train", default="", help="comma-separated specs: write from-scratch training + QAT job files")
    p.add_argument("--tag", default="picks")
    main(p.parse_args())
