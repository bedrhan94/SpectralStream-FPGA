"""
Integer-only, bit-exact reference model of ResNet-8 (dense, spatial-SVD and filter-SVD variants).
This file is the arithmetic spec the RTL must match with ±0 LSB.

Arithmetic (all integers; float scales only exist offline to derive the integer constants):
  weights      per-output-channel symmetric, w_q in [-(2^(b-1)-1), 2^(b-1)-1], BN folded in
  activations  per-tensor scale, zero point 0: ReLU outputs uint b, low-rank intermediates int b,
               network input = raw uint8 pixels (scale 1)
  conv         acc = sum(x * w_q) + b_q                       (b_q at scale s_in * s_w[c])
  requant      y = (acc * M[c] + 2^(sh[c]-1)) >> sh[c]        (M unsigned MBITS bits, arithmetic shift)
               then clamp: ReLU -> [0, 2^b-1], signed -> [-2^(b-1), 2^(b-1)-1]
  residual     conv2 and shortcut are both requantized to the block-output scale as int16 (WIDE_BITS),
               z = clamp(y + s, 0, 2^b-1); an identity shortcut is a 1x1 conv with unit weights
  head         P = sum over the 8x8 map (the 1/64 is folded into the FC scale),
               logits = P @ W_q^T + b_q (FC weights per-tensor so all logits share one scale)

Activation scales are calibrated on the first N_CAL train images (MSE-optimal clipping of the
float activations); bit choices are evaluated on val.

  python -m flow.quant --runs runs/resnet8_f16_s0 --configs w8a8,w6a6,w4a8
  python -m flow.quant --runs runs/resnet8_f16_s0 --configs w8a8 --export runs/quant/f16_s0_w8a8
"""
import argparse
import copy
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from flow.analysis import analyze, fold_bn
from flow.data import load_cifar10
from flow.models import ResNet8

ROOT = Path(__file__).resolve().parent.parent
MBITS = 16       # requant multiplier width
WIDE_BITS = 16   # pre-residual-add values
N_CAL = 1000


@dataclass
class FLayer:
    """BN-folded float64 layer."""
    name: str
    w: torch.Tensor
    b: torch.Tensor
    stride: tuple = (1, 1)
    pad: tuple = (0, 0)


@dataclass
class QLayer:
    name: str
    w: torch.Tensor        # int64 [C_out, C_in, kh, kw]
    b: torch.Tensor        # int64 [C_out]
    M: torch.Tensor        # int64 [C_out]
    sh: torch.Tensor       # int64 [C_out]
    stride: tuple
    pad: tuple
    in_bits: int
    in_signed: bool
    out_bits: int
    out_signed: bool
    w_bits: int
    acc_bits: int          # worst-case signed width of acc (incl. bias) over all valid inputs
    s_in: float
    s_out: float

    def meta(self):
        return {"name": self.name, "c_out": self.w.shape[0], "c_in": self.w.shape[1],
                "kh": self.w.shape[2], "kw": self.w.shape[3], "stride": list(self.stride), "pad": list(self.pad),
                "in_bits": self.in_bits, "in_signed": self.in_signed, "out_bits": self.out_bits,
                "out_signed": self.out_signed, "w_bits": self.w_bits, "acc_bits": self.acc_bits,
                "mbits": MBITS, "s_in": self.s_in, "s_out": self.s_out}


def qrange(bits, signed):
    return (-(1 << (bits - 1)), (1 << (bits - 1)) - 1) if signed else (0, (1 << bits) - 1)


def signed_bits(v):
    """Signed width needed to hold every integer in [-v, v]."""
    return int(v).bit_length() + 1


# ---------------------------------------------------------------- float graph

def load_run(run_dir, device="cpu"):
    run_dir = Path(run_dir)
    res = json.loads((run_dir / "result.json").read_text())
    # runs trained before factorized variants existed have no kind/mults_ratio
    model = ResNet8(res["filters"], kind=res.get("kind", "dense"), mults_ratio=res.get("mults_ratio", 1.0),
                    rank_multiple=res.get("rank_multiple", 1), layers=res.get("layers"))
    model.load_state_dict(torch.load(run_dir / "final.pt", map_location="cpu"))
    res["mults_per_image"] = analyze(model, weights_loaded=False)["total_dense_mults"]
    return model.to(device).eval(), res


def fold_resnet8(model):
    """Conv slot name -> list of BN-folded layers (two for a factorized slot, inner BN folded into the first)."""
    def t(a):
        return torch.from_numpy(a)

    def slot(name, mod, bn):
        if isinstance(mod, nn.Conv2d):
            w, b = fold_bn(mod.weight.cpu(), None if mod.bias is None else mod.bias.cpu(), bn)
            return [FLayer(name, t(w), t(b), mod.stride, mod.padding)]
        a, bn_in, c = mod
        wa, ba = fold_bn(a.weight.cpu(), None, bn_in)
        wc, bc = fold_bn(c.weight.cpu(), None, bn)
        return [FLayer(f"{name}.0", t(wa), t(ba), a.stride, a.padding),
                FLayer(f"{name}.2", t(wc), t(bc), c.stride, c.padding)]

    model = copy.deepcopy(model).cpu().eval()
    slots = {"conv0": slot("conv0", model.conv0, model.bn0)}
    for i in (1, 2, 3):
        blk = getattr(model, f"stack{i}")
        slots[f"stack{i}.conv1"] = slot(f"stack{i}.conv1", blk.conv1, blk.bn1)
        slots[f"stack{i}.conv2"] = slot(f"stack{i}.conv2", blk.conv2, blk.bn2)
        if blk.shortcut is not None:
            slots[f"stack{i}.shortcut"] = slot(f"stack{i}.shortcut", blk.shortcut, None)
    slots["fc"] = [FLayer("fc", model.fc.weight.detach().double().cpu(), model.fc.bias.detach().double().cpu())]
    return slots


def float_forward(slots, x):
    """float64 forward of the folded graph; returns logits and the activations at every quantization point."""
    acts = {}

    def run(name, h):
        layers = slots[name]
        for i, L in enumerate(layers):
            h = F.conv2d(h, L.w.to(h.device), L.b.to(h.device), L.stride, L.pad)
            if i < len(layers) - 1:
                acts[f"{name}.t"] = h
        return h

    a = F.relu(run("conv0", x.double()))
    acts["conv0"] = a
    for i in (1, 2, 3):
        p = f"stack{i}"
        h = F.relu(run(f"{p}.conv1", a))
        acts[f"{p}.conv1"] = h
        y = run(f"{p}.conv2", h)
        s = run(f"{p}.shortcut", a) if f"{p}.shortcut" in slots else a
        a = F.relu(y + s)
        acts[p] = a
    fc = slots["fc"][0]
    return a.mean((2, 3)) @ fc.w.T.to(a.device) + fc.b.to(a.device), acts


# ---------------------------------------------------------------- quantization

def mse_clip(v, bits, signed, steps=91):
    """Clip value minimizing the quantization MSE of v (subsampled to <= 4M values)."""
    v = v.flatten().float()
    v = v[::max(1, v.numel() // 4_000_000)]
    amax = v.abs().max().item()
    if amax == 0:
        return 1.0
    lo, hi = qrange(bits, signed)
    best, best_err = amax, float("inf")
    for r in np.linspace(0.1, 1.0, steps):
        s = amax * r / hi
        err = ((torch.clamp(torch.round(v / s), lo, hi) * s - v) ** 2).mean().item()
        if err < best_err:
            best, best_err = amax * r, err
    return best


def quant_weights(w, bits, per_channel=True):
    qmax = (1 << (bits - 1)) - 1
    amax = w.abs().amax(dim=(1, 2, 3) if w.dim() == 4 else 1) if per_channel else w.abs().max().expand(w.shape[0])
    s = torch.where(amax > 0, amax / qmax, torch.ones_like(amax))
    w_q = torch.round(w / s.view(-1, *([1] * (w.dim() - 1)))).clamp(-qmax, qmax).long()
    return w_q, s


def requant_params(m):
    """m (float64 [C]) -> (M, sh) with M in [2^(MBITS-1), 2^MBITS) and m ~= M / 2^sh."""
    e = torch.floor(torch.log2(m))
    sh = (MBITS - 1 - e).long()
    M = torch.round(m * torch.pow(2.0, sh.double())).long()
    top = M == (1 << MBITS)
    M, sh = torch.where(top, M // 2, M), torch.where(top, sh - 1, sh)
    assert (sh >= 1).all() and (sh <= 62).all(), f"shift out of range: {sh.tolist()}"
    return M, sh


def make_qlayer(fl, s_in, in_bits, in_signed, s_out, out_bits, out_signed, w_bits):
    x_max = max(abs(v) for v in qrange(in_bits, in_signed))
    # channels whose weights can move the output by less than half an LSB (e.g. BN gamma decayed to ~0)
    # are zeroed; their scale is set so the bias keeps output precision (M = 2^(MBITS-1), sh = MBITS-1)
    dead = fl.w.abs().flatten(1).sum(1) * x_max * s_in < s_out / 2
    w_q, s_w = quant_weights(torch.where(dead.view(-1, 1, 1, 1), 0.0, fl.w), w_bits)
    s_w = torch.where(dead, s_out / s_in, s_w)
    s_acc = s_in * s_w
    b_q = torch.round(fl.b / s_acc).long()
    M, sh = requant_params(s_acc / s_out)
    acc_max = (w_q.abs().sum(dim=(1, 2, 3)) * x_max + b_q.abs()).max().item()
    return QLayer(fl.name, w_q, b_q, M, sh, tuple(fl.stride), tuple(fl.pad), in_bits, in_signed,
                  out_bits, out_signed, w_bits, signed_bits(acc_max), s_in, s_out)


def identity_qlayer(name, c, s_in, in_bits, s_out):
    """Identity shortcut as a 1x1 conv with unit weights: y = requant(x) at the block-output scale."""
    w = torch.eye(c, dtype=torch.float64).view(c, c, 1, 1)
    fl = FLayer(name, w, torch.zeros(c, dtype=torch.float64))
    q = make_qlayer(fl, s_in, in_bits, False, s_out, WIDE_BITS, True, w_bits=2)
    return q


def parse_config(cfg):
    """'w8a8' -> (8, 8)"""
    w, a = cfg.lstrip("w").split("a")
    return int(w), int(a)


def quantize(slots, x_cal, w_bits, a_bits, act_scales=None):
    """
    Build the integer model. w_bits / a_bits: int (uniform) or dict name -> bits
    (weights keyed by layer name, activations by tensor name; see float_forward).
    act_scales: activation scales per tensor name (e.g. learned by flow.qat) instead of MSE calibration.
    """
    wb = (lambda n: w_bits) if isinstance(w_bits, int) else w_bits.__getitem__
    ab = (lambda n: a_bits) if isinstance(a_bits, int) else a_bits.__getitem__

    with torch.no_grad():
        _, acts = float_forward(slots, x_cal)
    scale = {"input": 1.0}
    for name, v in acts.items():
        signed = name.endswith(".t")
        scale[name] = act_scales[name] if act_scales else mse_clip(v, ab(name), signed) / qrange(ab(name), signed)[1]

    q = {"a_bits": {n: ab(n) for n in acts}, "scales": scale, "layers": {}}

    def slot(name, src, s_in_bits, dst, dst_bits, dst_signed):
        layers = slots[name]
        s_in, in_bits, in_signed = scale[src], s_in_bits, False
        for i, fl in enumerate(layers):
            if i < len(layers) - 1:
                t = f"{name}.t"
                q["layers"][fl.name] = make_qlayer(fl, s_in, in_bits, in_signed, scale[t], ab(t), True, wb(fl.name))
                s_in, in_bits, in_signed = scale[t], ab(t), True
            else:
                q["layers"][fl.name] = make_qlayer(fl, s_in, in_bits, in_signed, scale[dst], dst_bits, dst_signed,
                                                   wb(fl.name))

    slot("conv0", "input", 8, "conv0", ab("conv0"), False)
    prev = "conv0"
    for i in (1, 2, 3):
        p = f"stack{i}"
        slot(f"{p}.conv1", prev, ab(prev), f"{p}.conv1", ab(f"{p}.conv1"), False)
        slot(f"{p}.conv2", f"{p}.conv1", ab(f"{p}.conv1"), p, WIDE_BITS, True)
        if f"{p}.shortcut" in slots:
            slot(f"{p}.shortcut", prev, ab(prev), p, WIDE_BITS, True)
        else:
            c = acts[prev].shape[1]
            q["layers"][f"{p}.shortcut"] = identity_qlayer(f"{p}.shortcut", c, scale[prev], ab(prev), scale[p])
        prev = p

    fc = slots["fc"][0]
    hw = acts["stack3"].shape[2] * acts["stack3"].shape[3]
    w_q, s_w = quant_weights(fc.w, wb("fc"), per_channel=False)
    s_acc = scale["stack3"] / hw * s_w[0].item()
    b_q = torch.round(fc.b / s_acc).long()
    p_max = hw * qrange(ab("stack3"), False)[1]
    acc_max = (w_q.abs().sum(1) * p_max + b_q.abs()).max().item()
    q["fc"] = {"w": w_q, "b": b_q, "w_bits": wb("fc"), "acc_bits": signed_bits(acc_max), "s_acc": s_acc}
    return q


# ---------------------------------------------------------------- integer forward (the spec)

def requant(acc, M, sh):
    M, sh = M.view(1, -1, 1, 1), sh.view(1, -1, 1, 1)
    return (acc * M + torch.bitwise_left_shift(torch.ones_like(sh), sh - 1)) >> sh


def run_qlayer(L, x):
    """
    x: int64 NCHW. Convolution runs in float64: every product and partial sum is an integer < 2^53, so a
    direct/GEMM algorithm is exact; round() also absorbs the ~1e-9 error an FFT/Winograd algorithm could add.
    """
    assert L.acc_bits <= 50
    acc = F.conv2d(x.double(), L.w.double().to(x.device), None, L.stride, L.pad).round().long()
    acc = acc + L.b.to(x.device).view(1, -1, 1, 1)
    y = requant(acc, L.M.to(x.device), L.sh.to(x.device))
    return y.clamp(*qrange(L.out_bits, L.out_signed))


def int_forward(q, x, trace=None):
    """x: uint8 NCHW -> int64 logits. trace: dict filled with every layer's integer input/output."""
    def layer(name, h):
        y = run_qlayer(q["layers"][name], h)
        if trace is not None:
            trace[f"{name}.in"], trace[f"{name}.out"] = h, y
        return y

    def slot(name, h):
        if f"{name}.0" in q["layers"]:
            return layer(f"{name}.2", layer(f"{name}.0", h))
        return layer(name, h)

    a = slot("conv0", x.long())
    for i in (1, 2, 3):
        p = f"stack{i}"
        y = slot(f"{p}.conv2", slot(f"{p}.conv1", a))
        s = slot(f"{p}.shortcut", a)
        a = (y + s).clamp(*qrange(q["a_bits"][p], False))
        if trace is not None:
            trace[f"{p}.out"] = a
    pooled = a.sum((2, 3))
    assert q["fc"]["acc_bits"] <= 50  # float64 matmul is exact below 2^53 (CUDA has no int64 matmul)
    logits = (pooled.double() @ q["fc"]["w"].double().to(a.device).T).round().long() + q["fc"]["b"].to(a.device)
    if trace is not None:
        trace["pool.out"], trace["fc.out"] = pooled, logits
    return logits


@torch.no_grad()
def accuracy(fn, x, y, bs=500):
    correct = 0
    for i in range(0, len(x), bs):
        correct += (fn(x[i:i + bs]).argmax(1) == y[i:i + bs]).sum().item()
    return correct / len(x)


# ---------------------------------------------------------------- export

def export(q, x, out_dir, meta):
    """Integer model (npz + json) and per-layer integer input/output vectors for the given images."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    trace = {}
    with torch.no_grad():
        int_forward(q, x, trace)
    np.savez(out_dir / "vectors.npz", input=x.cpu().numpy(), **{k: v.cpu().numpy() for k, v in trace.items()})

    arrays, layers = {}, []
    for name, L in q["layers"].items():
        for k in ("w", "b", "M", "sh"):
            arrays[f"{name}.{k}"] = getattr(L, k).numpy()
        h_in, w_in = trace[f"{name}.in"].shape[2:]
        layers.append({**L.meta(), "h_in": h_in, "w_in": w_in})
    arrays["fc.w"], arrays["fc.b"] = q["fc"]["w"].numpy(), q["fc"]["b"].numpy()
    np.savez(out_dir / "model.npz", **arrays)
    info = {**meta, "mbits": MBITS, "wide_bits": WIDE_BITS, "a_bits": q["a_bits"], "scales": q["scales"],
            "layers": layers, "fc": {"w_bits": q["fc"]["w_bits"], "acc_bits": q["fc"]["acc_bits"]},
            "n_vectors": len(x)}
    (out_dir / "model.json").write_text(json.dumps(info, indent=2))
    return out_dir


def load_export(export_dir):
    """Integer model written by export() -> q for int_forward"""
    export_dir = Path(export_dir)
    info = json.loads((export_dir / "model.json").read_text())
    z = np.load(export_dir / "model.npz")

    def t(k):
        return torch.from_numpy(z[k]).long()
    layers = {L["name"]: QLayer(L["name"], t(f"{L['name']}.w"), t(f"{L['name']}.b"), t(f"{L['name']}.M"),
                                t(f"{L['name']}.sh"), tuple(L["stride"]), tuple(L["pad"]), L["in_bits"], L["in_signed"],
                                L["out_bits"], L["out_signed"], L["w_bits"], L["acc_bits"], L["s_in"], L["s_out"])
              for L in info["layers"]}
    return {"layers": layers, "a_bits": info["a_bits"], "scales": info["scales"],
            "fc": {"w": t("fc.w"), "b": t("fc.b"), "w_bits": info["fc"]["w_bits"], "acc_bits": info["fc"]["acc_bits"]}}


def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = load_cifar10(device)
    x_cal = data["train"][0][:N_CAL]
    x_ev, y_ev = data[args.split]
    results = []
    for run in args.runs:
        model, res = load_run(run, device)
        slots = fold_resnet8(model)
        acc_float = accuracy(lambda xb: model(xb.float()), x_ev, y_ev)
        acc_fold = accuracy(lambda xb: float_forward(slots, xb)[0], x_ev, y_ev)
        row = {"run": Path(run).name, "split": args.split, "mults": res["mults_per_image"],
               "float": acc_float, "folded": acc_fold, "int": {}}
        print(f"{row['run']}: float={acc_float:.4f} folded={acc_fold:.4f}", end="")
        for cfg in args.configs.split(","):
            q = quantize(slots, x_cal, *parse_config(cfg))
            acc = accuracy(lambda xb: int_forward(q, xb), x_ev, y_ev)
            acc_bits = max(L.acc_bits for L in q["layers"].values())
            row["int"][cfg] = {"acc": acc, "max_acc_bits": acc_bits}
            print(f"  {cfg}={acc:.4f} (acc<={acc_bits}b)", end="", flush=True)
            if args.export:
                export(q, x_ev[:args.n_vectors], args.export,
                       {"run": row["run"], "config": cfg, "split": args.split, "val_acc_int": acc})
        print()
        results.append(row)

    dest = ROOT / "runs" / "analysis" / f"quant_{args.split}.json"
    old = {r["run"]: r for r in json.loads(dest.read_text())} if dest.exists() else {}
    for r in results:  # keep configs evaluated earlier for the same run
        r["int"] = {**old.get(r["run"], {}).get("int", {}), **r["int"]}
        old[r["run"]] = r
    dest.write_text(json.dumps(list(old.values()), indent=2))
    print("saved:", dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True, help="run directories (with result.json and final.pt)")
    p.add_argument("--configs", default="w8a8", help="comma separated uniform configs, e.g. w8a8,w6a6,w4a8")
    p.add_argument("--split", default="val", choices=["val", "test"])
    p.add_argument("--export", default="", help="write the (last) config's integer model + vectors here")
    p.add_argument("--n_vectors", type=int, default=8)
    main(p.parse_args())
