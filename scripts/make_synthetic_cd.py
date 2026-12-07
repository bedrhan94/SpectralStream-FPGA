"""
SYNTHETIC integer test models for the co-design conv0 variants (hardware verification only; no accuracy claim).

Same construction as the frozen 03_Hardware/test_vectors/make_synthetic.py (random weights with a fixed seed, BN
statistics from random inputs, the ORIGINAL flow.quant fold / quantize / export), plus:
  --stem    dense | pw<r> | fsvd<r>   conv0 structure (models.resnet8_geo.make_stem)
  --in_bits 8 | 6 | ...               input pixel width; < 8 means pixels in [0, 2^in_bits - 1], read unsplit by
                                      conv0 when in_bits <= AW (the export records conv0's in_bits)
Patterns: random, all-max, all-0, checkerboard per channel, per-channel ramp (all scaled to the input range).
--maxw: every weight of the image-reading layer (conv0 or conv0.0) is +-qmax (largest accumulator with all-max).
"""
import argparse
import json
from pathlib import Path

import torch
import torch.nn as nn

import flow.quant as FQ
from flow.quant import export, fold_resnet8, int_forward, parse_config, quantize
from models.resnet8_geo import ResNet8Geo


def patterns(c, h, top):
    g = torch.Generator().manual_seed(1)
    rnd = torch.randint(0, top + 1, (c, h, h), generator=g, dtype=torch.uint8)
    full = torch.full((c, h, h), top, dtype=torch.uint8)
    zero = torch.zeros((c, h, h), dtype=torch.uint8)
    yy, xx = torch.meshgrid(torch.arange(h), torch.arange(h), indexing="ij")
    chk = torch.stack([(((yy + xx + k) % 2) * top).to(torch.uint8) for k in range(c)])
    ramp = torch.stack([torch.full((h, h), (k * top) // max(c - 1, 1), dtype=torch.uint8) for k in range(c)])
    return torch.stack([rnd, full, zero, chk, ramp])


def make(c, h, f, layers, config, seed, maxw, stem, in_bits, out):
    top = (1 << in_bits) - 1
    if in_bits != 8:  # same hook as orig_pipeline.install for an input narrower than 8 bits
        orig = FQ.make_qlayer

        def mq(fl, s_in, b, signed, *a, **k):
            return orig(fl, s_in, in_bits if fl.name in ("conv0", "conv0.0") and b == 8 and not signed else b,
                        signed, *a, **k)
        FQ.make_qlayer = mq
    torch.manual_seed(seed)
    m = ResNet8Geo(f, c, h, 10, layers=layers or None, stem=stem)
    for mod in m.modules():
        if isinstance(mod, nn.BatchNorm2d):
            mod.reset_running_stats()
            mod.momentum = None
    g = torch.Generator().manual_seed(seed + 100)
    x = torch.randint(0, top + 1, (64, c, h, h), generator=g).float()
    m.train()
    with torch.no_grad():
        m(x)
        if maxw:
            w = (m.conv0[0] if isinstance(m.conv0, nn.Sequential) else m.conv0).weight
            w.copy_(torch.sign(w) * w.abs().mean((1, 2, 3), keepdim=True))
    m.eval()
    slots = fold_resnet8(m)
    x_cal = torch.randint(0, top + 1, (200, c, h, h), generator=g, dtype=torch.uint8)
    q = quantize(slots, x_cal, *parse_config(config))
    vec = patterns(c, h, top)
    meta = {"synthetic": True, "c": c, "h": h, "filters": f, "layers": layers or "dense", "config": config, "seed": seed,
            "maxw": maxw, "stem": stem, "in_bits": in_bits, "patterns": ["random", "allmax", "all0", "checker", "ramp"]}
    export(q, vec, out, meta)
    logits = int_forward(q, vec)
    first = q["layers"]["conv0.0" if "conv0.0" in q["layers"] else "conv0"]
    info = {**meta, "first_layer_in_bits": first.in_bits, "first_acc_bits": first.acc_bits,
            "first_w_absmax": int(first.w.abs().max()), "max_acc_bits": max(L.acc_bits for L in q["layers"].values()),
            "logits_distinct": int(len(torch.unique(logits)))}
    (Path(out) / "synthetic.json").write_text(json.dumps(info, indent=1))
    return info


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--c", type=int, required=True)
    p.add_argument("--h", type=int, default=16)
    p.add_argument("--filters", type=int, default=16)
    p.add_argument("--layers", default="")
    p.add_argument("--config", default="w4a6")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--maxw", action="store_true")
    p.add_argument("--stem", default="dense")
    p.add_argument("--in_bits", type=int, default=8)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    print(json.dumps(make(a.c, a.h, a.filters, a.layers, a.config, a.seed, a.maxw, a.stem, a.in_bits, a.out)))


if __name__ == "__main__":
    main()
