"""
Runs the ORIGINAL drivers flow.quant / flow.qat / flow.hawq / flow.mixed (and, for the selector, flow.select /
flow.search) in-process on a satellite dataset, without copying or editing them. Only these injection points are
replaced, as module attributes of the imported original modules (nothing on disk changes):

  data         flow.*.load_cifar10        -> dataloaders.eurosat.load(<dataset>)    (same dict interface)
  model        flow.*.load_run            -> ResNet8Geo from the extension's run registry (same return value)
  shapes       flow.mixed.layer_info      -> identical function with the dataset's C x H x W probe instead of 3x32x32
               flow.select.slot_shapes / fixed_cycles / cost (and flow.search.cost)
                                           -> identical formulas with H, H/2, H/4 and C_in instead of 32/16/8 and 3
  output root  flow.*.ROOT, flow.select.SEL, flow.search.SEL -> 04_Experiments/<Dataset>/pipeline (original layout:
               runs/qat/<tag>/, runs/analysis/, runs/sel/)
  job runner   flow.search.run_queue      -> the extension queue (scripts/satx_queue.py) instead of tools/training.sh

Everything else (QAT algorithm, PTQ calibration, HAWQ traces, greedy allocation, candidate generation, additive
model, search loop, selection rules) is the original code. Argument parsers below are copied from the original
modules' __main__ blocks (same names and defaults).

  scripts/satx pipe quant --dataset eurosat_rgb --runs runs/resnet8_f16_s0 --configs w8a8 --export <dir>
  scripts/satx pipe qat   --dataset eurosat_rgb --run runs/resnet8_f16_s0 --config w4a6 --epochs 30 [--export <dir>]
  scripts/satx pipe hawq  --dataset eurosat_rgb --runs runs/resnet8_f16_s0
  scripts/satx pipe mixed --dataset eurosat_rgb --run runs/resnet8_f16_s0 --budgets 0.8 --sens_kind hawq
"""
import argparse
import importlib.util
import json
import math
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from dataloaders.eurosat import info, load
from models.resnet8_geo import ResNet8Geo, count_mults

SATX = Path(os.environ["SATX_ROOT"])
INSTALLED = {}


# SATX_EXP_ROOT / SATX_CKPT_ROOT / SATX_EXPORT_ROOT: the co-design campaign's own roots; unset = Stage 1-2 layout
def pipeline_root(dataset):
    return Path(os.environ.get("SATX_EXP_ROOT") or SATX / "04_Experiments") / info(dataset)["dir"] / "pipeline"


def ckpt_root(dataset):
    return Path(os.environ.get("SATX_CKPT_ROOT") or SATX / "05_Checkpoints") / info(dataset)["dir"] / "pipeline"


def export_root(dataset):
    return Path(os.environ.get("SATX_EXPORT_ROOT") or SATX / "02_Software" / "integer_reference" / "exports") \
        / info(dataset)["dir"]


def make_load_run(dataset):
    def load_run(run_dir, device="cpu"):
        p = Path(run_dir)
        rel = p.relative_to(pipeline_root(dataset)) if p.is_absolute() else p  # "runs/<name>"
        res = json.loads((pipeline_root(dataset) / rel / "result.json").read_text())
        if res.get("dataset") != dataset:
            raise SystemExit(f"{rel}: trained on {res.get('dataset')}, requested {dataset}")
        c, h, _ = info(dataset)["shape"]
        model = ResNet8Geo(res["filters"], c, h, info(dataset)["classes"], kind=res.get("kind", "dense"),
                           mults_ratio=res.get("mults_ratio", 1.0), rank_multiple=res.get("rank_multiple", 1),
                           layers=res.get("layers"), stem=res.get("stem", "dense"))
        model.load_state_dict(torch.load(ckpt_root(dataset) / rel / "final.pt", map_location="cpu"))
        res["mults_per_image"] = count_mults(model)
        return model.to(device).eval(), res
    return load_run


def make_layer_info(c_in, h):
    def layer_info(slots):  # flow.mixed.layer_info with the probe shape generalized (body unchanged)
        info_ = {}

        def run(slot, x, src):
            for L in slots[slot]:
                x = F.conv2d(x, L.w.double(), None, L.stride, L.pad)
                info_[L.name] = (x[0].numel() * L.w[0].numel(), src)
                src = f"{slot}.t"
            return x

        a, src = run("conv0", torch.zeros(1, c_in, h, h, dtype=torch.float64), "image"), "conv0"
        for i in (1, 2, 3):
            p = f"stack{i}"
            y = run(f"{p}.conv2", run(f"{p}.conv1", a, src), f"{p}.conv1")
            if f"{p}.shortcut" in slots:
                run(f"{p}.shortcut", a, src)
            a, src = y, p
        info_["fc"] = (slots["fc"][0].w.numel(), src)
        return info_
    return layer_info


def conv0_groups(c_in, par=8):
    """conv0 lane groups per pixel: 8-bit pixels split into two halves, ceil(2 C / PAR) groups (CIFAR-10: 1). For
    C_in > PAR/2 this is the isolated multi-group split extension (03_Hardware/rtl), same formula."""
    return math.ceil(2 * c_in / par)


def patch_select(c_in, h):
    """flow.select's cost model with H x H inputs and C_in channels; formulas otherwise identical"""
    import flow.search as Q
    import flow.select as S
    from flow.models import SLOTS, parse_layers

    def slot_shapes(f):
        return {"stack1.conv1": (f, f, h, 1), "stack1.conv2": (f, f, h, 1),
                "stack2.conv1": (f, 2 * f, h, 2), "stack2.conv2": (2 * f, 2 * f, h // 2, 1),
                "stack3.conv1": (2 * f, 4 * f, h // 2, 2), "stack3.conv2": (4 * f, 4 * f, h // 4, 1)}

    def fixed_cycles(f, par=S.PAR):
        conv0 = h * h * math.ceil(f / par) * 9 * conv0_groups(c_in, par) + S.OVERHEAD
        sc = sum(S.layer_cycles(c, 2 * c, 1, 1, hh // 2, hh // 2, par) for c, hh in ((f, h), (2 * f, h // 2)))
        return conv0 + sc

    def cost(f, layers, par=S.PAR):
        if isinstance(layers, str):
            layers = parse_layers(layers)
        per = {s: S.slot_cycles(f, s, *layers[s], par=par) for s in SLOTS}
        h2, h4 = h // 2, h // 4
        mults = h * h * c_in * f * 9 + h2 * h2 * f * 2 * f + h4 * h4 * 2 * f * 4 * f
        w_words = math.ceil(f / par) * 9
        w_words += math.ceil(2 * f / par) * math.ceil(f / par) + math.ceil(4 * f / par) * math.ceil(2 * f / par)
        act = [h * h * math.ceil(f / par), h2 * h2 * math.ceil(2 * f / par), h4 * h4 * math.ceil(4 * f / par)]
        out_words = act[0] + act[1] + act[2]
        for s in SLOTS:
            for ci, co, kh, kw, ho, wo in S.slot_layers(*slot_shapes(f)[s], *layers[s]):
                mults += ho * wo * co * ci * kh * kw
                w_words += math.ceil(co / par) * kh * kw * math.ceil(ci / par)
                act.append(ho * wo * math.ceil(co / par))
                out_words += ho * wo * math.ceil(co / par)
        return {"cycles": fixed_cycles(f, par) + sum(per.values()), "mults": mults, "weight_words": w_words,
                "act_words": max(act), "out_words": out_words, "slots": per}

    S.slot_shapes, S.fixed_cycles, S.cost = slot_shapes, fixed_cycles, cost
    Q.cost = cost


def load_queue():
    spec = importlib.util.spec_from_file_location("satx_queue", SATX / "scripts" / "satx_queue.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def translate(line, dataset):
    """one tools/training.sh job line (flow.train or `-m flow.qat` args) -> (job name, satx command)"""
    toks = line.split()
    name, args = toks[0], toks[1:]
    if args[:2] == ["-m", "flow.qat"]:
        return name, ["pipe", "qat", "--dataset", dataset, *args[2:]]
    out, group, exp = [], "pipeline/runs", None
    i = 0
    while i < len(args):
        t = args[i]
        if t == "--run_name":
            exp = args[i + 1]
            i += 2
        elif t == "--out_dir":
            group = "pipeline/" + args[i + 1]
            i += 2
        elif t == "--no_test":  # train_geo never evaluates test
            i += 1
        else:
            out.append(t)
            i += 1
    if exp is None:  # flow.train default run name
        a = dict(zip(out[::2], out[1::2]))
        exp = f"resnet8_f{a['--filters']}_L{a['--layers']}_s{a['--seed']}"
    return name, ["train", "--dataset", dataset, "--group", group, "--exp_id", exp, *out]


def make_run_queue(dataset, prefix, priority):
    def run_queue(path, parallel=None):
        """flow.search.run_queue replacement: enqueue the job file, block until every job COMPLETED"""
        q = load_queue()
        ids = []
        jobs = []
        for line in Path(path).read_text().splitlines():
            if line.strip():
                name, cmd = translate(line, dataset)
                jid = f"{prefix}.{name}"
                ids.append(jid)
                jobs.append({"id": jid, "cmd": cmd, "priority": priority, "group": prefix,
                             "note": f"from {Path(path).name}"})
        with q.locked() as qq:
            for j in jobs:
                q.add_job(qq, j)
        print(q.start_scheduler(), flush=True)
        while True:
            st = q.read()["jobs"]
            states = [st[i]["state"] for i in ids]
            if all(s == "COMPLETED" for s in states):
                return
            bad = [i for i, s in zip(ids, states) if s in ("FAILED", "BLOCKED", "CANCELLED", "STOPPED")]
            if bad:
                raise SystemExit(f"jobs did not complete: {bad[:5]}")
            time.sleep(30)
    return run_queue


def install(dataset, queue_prefix="sel", queue_priority=30):
    """patch the original modules for this dataset (idempotent per process)"""
    if INSTALLED.get("dataset") == dataset:
        return
    assert not INSTALLED, "one dataset per process"
    import flow.data
    import flow.hawq
    import flow.mixed
    import flow.qat
    import flow.quant
    import flow.search
    import flow.select
    import flow.sensitivity
    root = pipeline_root(dataset)
    for sub in ("runs/analysis", "runs/qat", "runs/sel"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    loader = lambda device="cpu": load(dataset, device)  # noqa: E731
    lr = make_load_run(dataset)
    for m in (flow.data, flow.quant, flow.qat, flow.hawq, flow.sensitivity):
        if hasattr(m, "load_cifar10"):
            m.load_cifar10 = loader
    for m in (flow.quant, flow.qat, flow.hawq, flow.mixed, flow.sensitivity):
        if hasattr(m, "load_run"):
            m.load_run = lr
    for m in (flow.quant, flow.qat, flow.hawq, flow.mixed, flow.sensitivity, flow.select, flow.search):
        m.ROOT = root
    flow.select.SEL = flow.search.SEL = root / "runs" / "sel"
    c, h, _ = info(dataset)["shape"]
    flow.mixed.layer_info = make_layer_info(c, h)
    patch_select(c, h)
    flow.search.run_queue = make_run_queue(dataset, f"{dataset}.{queue_prefix}", queue_priority)
    flow.search.TS = None
    in_bits = info(dataset).get("input_bits", 8)
    if in_bits != 8:  # co-design: input pixels narrower than 8 bits (conv0 reads them unsplit when <= AW)
        orig_mq = flow.quant.make_qlayer

        def make_qlayer(fl, s_in, b, signed, *a, **k):
            if fl.name in ("conv0", "conv0.0") and b == 8 and not signed:
                b = in_bits
            return orig_mq(fl, s_in, b, signed, *a, **k)
        flow.quant.make_qlayer = make_qlayer
    for m in (flow.quant, flow.qat, flow.hawq, flow.mixed, flow.sensitivity, flow.select, flow.search):
        assert Path(m.ROOT).resolve().is_relative_to(SATX), m
    INSTALLED["dataset"] = dataset


def parsers():
    P = {}
    p = P["quant"] = argparse.ArgumentParser(prog="pipe quant")  # copied from flow/quant.py
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--configs", default="w8a8")
    p.add_argument("--split", default="val", choices=["val", "test"])
    p.add_argument("--export", default="")
    p.add_argument("--n_vectors", type=int, default=8)
    p = P["qat"] = argparse.ArgumentParser(prog="pipe qat")  # copied from flow/qat.py
    p.add_argument("--run", required=True)
    p.add_argument("--config", default="w4a4")
    p.add_argument("--keep8", default="")
    p.add_argument("--wbits", default="")
    p.add_argument("--abits", default="")
    p.add_argument("--tag", default="")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--eval_every", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--export", default="")
    p.add_argument("--export_only", action="store_true")
    p.add_argument("--n_vectors", type=int, default=8)
    p = P["hawq"] = argparse.ArgumentParser(prog="pipe hawq")  # copied from flow/hawq.py
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--bits", default="6,4")
    p.add_argument("--batches", type=int, default=8)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--samples", type=int, default=32)
    p.add_argument("--seed", type=int, default=0)
    p = P["mixed"] = argparse.ArgumentParser(prog="pipe mixed")  # copied from flow/mixed.py
    p.add_argument("--run", required=True)
    p.add_argument("--budgets", default="0.5,0.6,0.7")
    p.add_argument("--sens", default="")
    p.add_argument("--sens_kind", default="ptq", choices=["ptq", "hawq"])
    return P


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in ("quant", "qat", "hawq", "mixed"):
        raise SystemExit("usage: satx pipe {quant,qat,hawq,mixed} --dataset D [module args]")
    mod = sys.argv[1]
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--dataset", required=True)
    ds, rest = pre.parse_known_args(sys.argv[2:])
    install(ds.dataset)
    args = parsers()[mod].parse_args(rest)
    if getattr(args, "split", "val") == "test":
        raise SystemExit("the test split is only read by the final-test step")
    for k in ("export",):  # exports must stay inside the extension
        v = getattr(args, k, "")
        if v and not Path(v).resolve().is_relative_to(SATX):
            raise SystemExit(f"--{k} {v} is outside Satellite_Extension")
    import importlib
    m = importlib.import_module(f"flow.{mod}")
    t0 = time.time()
    m.main(args)
    print(f"pipe {mod} done in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
