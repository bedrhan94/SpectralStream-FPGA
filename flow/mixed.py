"""
Sensitivity-based mixed-precision bit allocation: the dense mixed-precision baseline of the decision point
(docs/PLAN.md), applied the same way to the factorized models.

Start from w6a6 (lossless after QAT, PLAN item 13) and lower single weight layers / activation tensors to 4 bits,
greedily, smallest val accuracy cost per BOP saved first, until the network's BOPs reach the budget. The cost of a
change is its single-change drop measured on the integer model by flow.sensitivity (base 8 bit), drop(4) - drop(6),
taken as additive. BOPs = sum over layers of multiplications x weight bits x input activation bits (the input image
stays 8 bit). Budgets are fractions of the w6a6 BOPs; uniform w4a4 is ~0.45.

  python -m flow.mixed --run runs/resnet8_f16_s0 --budgets 0.5,0.6,0.7
  python -m flow.mixed --run ... --sens_kind hawq    (Hessian-aware costs from flow.hawq instead of the measured
                                                      single-change drops; same greedy allocation)
Writes runs/analysis/mixed_<run>.json (mixed_<run>_hawq.json); each budget's --wbits/--abits strings go to flow.qat
as they are.
"""
import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from flow.quant import fold_resnet8, load_run

ROOT = Path(__file__).resolve().parent.parent
HI, LO = 6, 4


def layer_info(slots):
    """layer name -> (multiplications per image, name of the activation tensor it reads; 'image' = raw input)"""
    info = {}

    def run(slot, h, src):
        for L in slots[slot]:
            h = F.conv2d(h, L.w.double(), None, L.stride, L.pad)
            info[L.name] = (h[0].numel() * L.w[0].numel(), src)
            src = f"{slot}.t"
        return h

    a, src = run("conv0", torch.zeros(1, 3, 32, 32, dtype=torch.float64), "image"), "conv0"
    for i in (1, 2, 3):
        p = f"stack{i}"
        y = run(f"{p}.conv2", run(f"{p}.conv1", a, src), f"{p}.conv1")
        if f"{p}.shortcut" in slots:
            run(f"{p}.shortcut", a, src)
        a, src = y, p
    info["fc"] = (slots["fc"][0].w.numel(), src)
    return info


def bops(info, wb, ab):
    return sum(m * wb[n] * (8 if src == "image" else ab[src]) for n, (m, src) in info.items())


def allocate(info, drops, budget):
    """drops: (kind, name, bits) -> accuracy drop in points. Returns (wb, ab, bops) at the first point <= budget."""
    wb = dict.fromkeys(info, HI)
    ab = dict.fromkeys({src for _, src in info.values() if src != "image"}, HI)
    target = budget * bops(info, wb, ab)
    while (b := bops(info, wb, ab)) > target:
        best = None
        for kind, bits in (("w", wb), ("a", ab)):
            for n in bits:
                if bits[n] == LO:
                    continue
                cost = max(drops.get((kind, n, LO), 0.0) - drops.get((kind, n, HI), 0.0), 0.0)
                bits[n] = LO
                saved = b - bops(info, wb, ab)
                bits[n] = HI
                if saved > 0 and (best is None or cost / saved < best[0]):
                    best = (cost / saved, bits, n)
        if best is None:
            break
        best[1][best[2]] = LO
    return wb, ab, bops(info, wb, ab)


def spec(bits):
    """only the layers / tensors at LO, as flow.qat override strings"""
    return ",".join(f"{n}={b}" for n, b in bits.items() if b != HI)


def main(args):
    model, _ = load_run(args.run, torch.device("cpu"))
    slots = fold_resnet8(model)
    info = layer_info(slots)
    name = Path(args.run).name
    src = args.sens or name
    sens_file = f"hawq_{src}.json" if args.sens_kind == "hawq" else f"sensitivity_{src}_val.json"
    sens = json.loads((ROOT / "runs" / "analysis" / sens_file).read_text())
    drops = {(r["kind"], r["name"], r["bits"]): r["drop_pt"] for r in sens["rows"]}
    full = bops(info, dict.fromkeys(info, HI), {src: HI for _, src in info.values()})
    rows = []
    for budget in [float(x) for x in args.budgets.split(",")]:
        wb, ab, b = allocate(info, drops, budget)
        est = sum(max(drops.get(("w", n, LO), 0) - drops.get(("w", n, HI), 0), 0) for n in wb if wb[n] == LO) + \
            sum(max(drops.get(("a", n, LO), 0) - drops.get(("a", n, HI), 0), 0) for n in ab if ab[n] == LO)
        row = {"budget": budget, "bops": b, "bops_frac": b / full, "est_drop_pt": est,
               "config": f"w{HI}a{HI}", "wbits": spec(wb), "abits": spec(ab), "w_bits": wb, "a_bits": ab}
        rows.append(row)
        print(f"{name} budget {budget:.2f}: {b / 1e9:.3f} GBOPs ({b / full:.3f}), est. drop {est:.2f} pt\n"
              f"  --wbits {row['wbits']}\n  --abits {row['abits']}")
    dest = ROOT / "runs" / "analysis" / f"mixed_{name}{'_hawq' if args.sens_kind == 'hawq' else ''}.json"
    dest.write_text(json.dumps({"run": name, "sensitivity": sens_file, "w6a6_bops": full,
                                "w4a4_bops": bops(info, dict.fromkeys(info, LO), {src: LO for _, src in info.values()}),
                                "rows": rows}, indent=2))
    print("saved:", dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--budgets", default="0.5,0.6,0.7")
    p.add_argument("--sens", default="", help="run whose sensitivity file to use (default: --run itself)")
    p.add_argument("--sens_kind", default="ptq", choices=["ptq", "hawq"],
                   help="ptq: flow.sensitivity single-change drops; hawq: flow.hawq Hessian-aware costs")
    main(p.parse_args())
