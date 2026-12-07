"""
Layer analysis for hardware-aware rank selection.

For every Conv2d / Linear layer:
  - dense multiplications per image
  - two low-rank factorizations and their break-even rank (rank above which the
    factorized form needs MORE multiplications than the dense layer):
      filter  SVD: W[C_out, C_in*k*k]  -> r filters of C_in x k x k, then 1x1 conv r -> C_out
      spatial SVD: W[C_in*k, C_out*k]  -> r filters of C_in x k x 1, then C_out filters of r x 1 x k
  - with --weights: BN-folded singular value spectra, energy ranks and the
    multiplication ratio those ranks would give
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from flow.models import ResNet8

ROOT = Path(__file__).resolve().parent.parent
ENERGIES = (0.90, 0.95, 0.99)


def trace_shapes(model, input_shape=(1, 3, 32, 32)):
    shapes = {}
    hooks = []
    for name, m in model.named_modules():
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            hooks.append(m.register_forward_hook(
                lambda mod, inp, out, name=name: shapes.__setitem__(name, (tuple(inp[0].shape), tuple(out.shape)))))
    model.eval()
    with torch.no_grad():
        model(torch.zeros(input_shape))
    for h in hooks:
        h.remove()
    return shapes


def bn_for(name, modules):
    # conv0 -> bn0, stackN.convK -> stackN.bnK; shortcuts and fc have no BN
    head, _, leaf = name.rpartition(".")
    if not leaf.startswith("conv"):
        return None
    bn_name = (head + "." if head else "") + "bn" + leaf[len("conv"):]
    return modules.get(bn_name)


def fold_bn(weight, bias, bn):
    w = weight.detach().double()
    b = torch.zeros(w.shape[0], dtype=torch.float64) if bias is None else bias.detach().double()
    if bn is None:
        return w.numpy(), b.numpy()
    g = bn.weight.detach().double() / torch.sqrt(bn.running_var.detach().double() + bn.eps)
    w = w * g.view(-1, *([1] * (w.dim() - 1)))
    b = (b - bn.running_mean.detach().double()) * g + bn.bias.detach().double()
    return w.numpy(), b.numpy()


def energy_rank(s, e):
    c = np.cumsum(s ** 2) / np.sum(s ** 2)
    return int(np.searchsorted(c, e) + 1)


def analyze(model, weights_loaded):
    modules = dict(model.named_modules())
    shapes = trace_shapes(model)
    layers = []

    for name, m in model.named_modules():
        if not isinstance(m, (nn.Conv2d, nn.Linear)):
            continue
        (_, _, *in_hw), (_, _, *out_hw) = shapes[name] if isinstance(m, nn.Conv2d) else ((0, 0), (0, 0))
        row = {"name": name, "type": type(m).__name__}

        if isinstance(m, nn.Linear):
            c_out, c_in = m.weight.shape
            dense = c_out * c_in
            row.update(c_in=c_in, c_out=c_out, dense_mults=dense,
                       filter_svd={"max_rank": min(c_in, c_out), "mults_per_rank": c_in + c_out,
                                   "break_even_rank": dense / (c_in + c_out)})
        else:
            c_out, c_in, kh, kw = m.weight.shape
            h_in, w_in = in_hw
            h_out, w_out = out_hw
            hw = h_out * w_out
            dense = c_out * c_in * kh * kw * hw
            per_r_filter = (c_in * kh * kw + c_out) * hw
            row.update(c_in=c_in, c_out=c_out, k=kh, stride=m.stride[0], out_hw=[h_out, w_out], dense_mults=dense,
                       filter_svd={"max_rank": min(c_out, c_in * kh * kw), "mults_per_rank": per_r_filter,
                                   "break_even_rank": dense / per_r_filter})
            if kh > 1:
                # vertical conv keeps input width, horizontal conv produces the output width
                per_r_spatial = kh * h_out * (c_in * w_in + c_out * w_out)
                row["spatial_svd"] = {"max_rank": kh * min(c_in, c_out), "mults_per_rank": per_r_spatial,
                                      "break_even_rank": dense / per_r_spatial}

        if weights_loaded:
            w, _ = fold_bn(m.weight, m.bias, bn_for(name, modules))
            reshapes = {"filter_svd": w.reshape(w.shape[0], -1)}
            if w.ndim == 4 and w.shape[2] > 1:
                c_out, c_in, kh, kw = w.shape
                reshapes["spatial_svd"] = w.transpose(1, 2, 0, 3).reshape(c_in * kh, c_out * kw)
            for kind, mat in reshapes.items():
                s = np.linalg.svd(mat, compute_uv=False)
                info = row[kind]
                info["energy_ranks"] = {}
                for e in ENERGIES:
                    r = energy_rank(s, e)
                    info["energy_ranks"][str(e)] = {"rank": r, "mults_ratio": r * info["mults_per_rank"] / dense}
                info["singular_values"] = s.tolist()

        layers.append(row)

    total = sum(r["dense_mults"] for r in layers)
    for r in layers:
        r["mults_share"] = r["dense_mults"] / total
    return {"total_dense_mults": total, "layers": layers}


def print_table(res, weights_loaded):
    print(f"total dense multiplications per image: {res['total_dense_mults']:,}")
    hdr = f"{'layer':22s} {'mults':>10s} {'share':>6s} | {'filterSVD r*/max':>16s}"
    hdr += f" {'spatialSVD r*/max':>18s}"
    if weights_loaded:
        hdr += f" | {'r95 filt (ratio)':>17s} {'r95 spat (ratio)':>17s}"
    print(hdr)
    for r in res["layers"]:
        f = r["filter_svd"]
        s = r.get("spatial_svd")
        line = f"{r['name']:22s} {r['dense_mults']:>10,} {100 * r['mults_share']:5.1f}% | "
        line += f"{f['break_even_rank']:7.1f}/{f['max_rank']:<8d}"
        line += f" {s['break_even_rank']:8.1f}/{s['max_rank']:<9d}" if s else f" {'-':>18s}"
        if weights_loaded:
            def cell(x):
                if not x:
                    return f"{'-':>17s}"
                e = x["energy_ranks"]["0.95"]
                return f"{e['rank']:5d} ({e['mults_ratio']:.2f}x)".rjust(17)
            line += f" | {cell(f)} {cell(s)}"
        print(line)


def main(args):
    model = ResNet8(args.filters)
    weights_loaded = bool(args.weights)
    if weights_loaded:
        model.load_state_dict(torch.load(args.weights, map_location="cpu"))
    res = analyze(model, weights_loaded)
    res.update(filters=args.filters, weights=args.weights or None)
    print_table(res, weights_loaded)

    out = ROOT / "runs" / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    tag = Path(args.weights).parent.name if weights_loaded else f"resnet8_f{args.filters}_arch"
    path = out / f"{tag}_layers.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print("saved:", path)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--filters", type=int, default=16)
    p.add_argument("--weights", default="", help="state_dict path; omit for architecture-only analysis")
    main(p.parse_args())
