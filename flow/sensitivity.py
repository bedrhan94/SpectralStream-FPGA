"""
Per-layer bit-width sensitivity on the val split, with the integer reference model: one layer's weights
(or one activation tensor) is dropped to fewer bits while everything else stays at the base width.

  python -m flow.sensitivity --runs runs/resnet8_f16_s0 runs/resnet8_f26_spatial0.333_s0 --bits 6,4
"""
import argparse
import json
from pathlib import Path

import torch

from flow.data import load_cifar10
from flow.quant import N_CAL, accuracy, float_forward, fold_resnet8, int_forward, load_run, quantize

ROOT = Path(__file__).resolve().parent.parent


@torch.no_grad()
def sensitivity(slots, x_cal, x_ev, y_ev, base, bits):
    layers = [fl.name for group in slots.values() for fl in group]
    _, acts = float_forward(slots, x_cal[:2])
    tensors = list(acts)

    def run(wb, ab):
        q = quantize(slots, x_cal, wb, ab)
        return accuracy(lambda xb: int_forward(q, xb), x_ev, y_ev)

    base_acc = run(base, base)
    rows = []
    for kind, names in (("w", layers), ("a", tensors)):
        for name in names:
            for b in bits:
                wb, ab = dict.fromkeys(layers, base), dict.fromkeys(tensors, base)
                (wb if kind == "w" else ab)[name] = b
                acc = run(wb, ab)
                # weights: parameter count; activations: elements per image
                n = next(fl for group in slots.values() for fl in group if fl.name == name).w.numel() if kind == "w" \
                    else acts[name][0].numel()
                rows.append({"kind": kind, "name": name, "bits": b, "val_acc": acc, "drop_pt": 100 * (base_acc - acc),
                             "elements": n})
                print(f"  {kind} {name:18s} {b}b: {acc:.4f} ({100 * (acc - base_acc):+.2f} pt)", flush=True)
    return base_acc, rows


def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = load_cifar10(device)
    x_cal = data["train"][0][:N_CAL]
    x_ev, y_ev = data["val"]
    bits = [int(b) for b in args.bits.split(",")]
    for run in args.runs:
        model, _ = load_run(run, device)
        slots = fold_resnet8(model)
        print(f"{Path(run).name}: base w{args.base}a{args.base}")
        base_acc, rows = sensitivity(slots, x_cal, x_ev, y_ev, args.base, bits)
        dest = ROOT / "runs" / "analysis" / f"sensitivity_{Path(run).name}_val.json"
        dest.write_text(json.dumps({"run": Path(run).name, "split": "val", "base_bits": args.base,
                                    "base_val_acc": base_acc, "rows": rows}, indent=2))
        print("saved:", dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--base", type=int, default=8)
    p.add_argument("--bits", default="6,4")
    main(p.parse_args())
