"""
Exact-integer software references for V3 (golden models for the M2 / M3 RTL):

  grouped_qlayer(L, x, G)   one quantized conv with its input channels processed in groups of G (any G, non-divisible
                            C allowed): integer partial sums accumulated in int64, bias + requant + clamp applied ONCE
                            after the last group. Returns (y, max |partial sum| bits). Must equal flow.quant.run_qlayer.
  tiled_forward(q, x, T, G) the whole ResNet-8 integer network (flow.quant format, dense or factorized slots) computed
                            tile by tile: output tiles of the final map, the input / intermediate regions each tile
                            needs are derived backwards (kernel, stride, padding, residual branches = bounding hull);
                            every intermediate region is masked to zero outside the true feature map (= the zero
                            padding of the untiled network); the global pool sums the tile cores. Must equal
                            flow.quant.int_forward exactly (logits, pooled sums). Also counts the MACs actually
                            executed (halo recomputation) and the per-tile peak region words.

No approximation anywhere: independent tile classification is NOT used; group partial sums are never requantized.

Corrected after the first release (docs/RELEASE_CHANGES.md): the size of the final feature map is computed through
the layer chain (final_hw) instead of H // 4, W // 4, which dropped the last row / column of the final map when H
or W is not a multiple of 4 (k = 3, s = 2, p = 1 layers give ceil(H / 2)). All recorded experiments use H and W in
{16, 32, 64, 128}, where both agree.
"""
import math

import torch
import torch.nn.functional as F

from flow.quant import qrange, requant


def slot_layers(q, name):
    return [f"{name}.0", f"{name}.2"] if f"{name}.0" in q["layers"] else [name]


def grouped_qlayer(L, x, G=None, return_bits=False):
    """x: int64 NCHW (already padded region or full map with L.pad); G: channel group size (None = all)"""
    cin = x.shape[1]
    G = G or cin
    acc, peak = None, 0
    for c0 in range(0, cin, G):
        c1 = min(cin, c0 + G)
        part = F.conv2d(x[:, c0:c1].double(), L.w[:, c0:c1].double().to(x.device), None, L.stride, L.pad).round().long()
        acc = part if acc is None else acc + part
        peak = max(peak, int(acc.abs().max()))
    acc = acc + L.b.to(x.device).view(1, -1, 1, 1)
    y = requant(acc, L.M.to(x.device), L.sh.to(x.device)).clamp(*qrange(L.out_bits, L.out_signed))
    if return_bits:
        return y, (peak.bit_length() + 1)
    return y


def _need(o0, o1, k, s, p):
    """input index range [i0, i1) needed for outputs [o0, o1) of a conv (kernel k, stride s, padding p)"""
    return o0 * s - p, (o1 - 1) * s - p + k


def _hull(a, b):
    return (min(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), max(a[3], b[3]))


def _layer_geom(L):
    kh, kw = L.w.shape[2], L.w.shape[3]
    return kh, kw, L.stride[0], L.stride[1], L.pad[0], L.pad[1]


def _back(L, reg):
    kh, kw, sy, sx, py, px = _layer_geom(L)
    y0, y1 = _need(reg[0], reg[1], kh, sy, py)
    x0, x1 = _need(reg[2], reg[3], kw, sx, px)
    return (y0, y1, x0, x1)


def _run(L, t, treg, oreg, out_hw, G, stats):
    """t covers input region treg (y0,y1,x0,x1) of its map; compute outputs oreg of a map of size out_hw"""
    kh, kw, sy, sx, py, px = _layer_geom(L)
    # only outputs inside the true map are computed; positions of oreg outside it are the next layer's zero padding
    c = (max(oreg[0], 0), min(oreg[1], out_hw[0]), max(oreg[2], 0), min(oreg[3], out_hw[1]))
    y = torch.zeros((t.shape[0], L.w.shape[0], oreg[1] - oreg[0], oreg[3] - oreg[2]), dtype=torch.long, device=t.device)
    if c[1] <= c[0] or c[3] <= c[2]:
        return y
    ireg = _back(L, c)
    crop = t[:, :, ireg[0] - treg[0]:ireg[1] - treg[0], ireg[2] - treg[2]:ireg[3] - treg[2]]
    assert crop.shape[2] == ireg[1] - ireg[0] and crop.shape[3] == ireg[3] - ireg[2], (L.name, ireg, treg, crop.shape)
    zero_pad = type("Lp", (), {})()  # the same layer with padding 0 (the region already holds the halo / zeros)
    for k in ("w", "b", "M", "sh", "out_bits", "out_signed", "stride"):
        setattr(zero_pad, k, getattr(L, k))
    zero_pad.pad = (0, 0)
    yc, bits = grouped_qlayer(zero_pad, crop, G, return_bits=True)
    y[:, :, c[0] - oreg[0]:c[1] - oreg[0], c[2] - oreg[2]:c[3] - oreg[2]] = yc
    stats["macs"] += yc.shape[0] * yc.shape[2] * yc.shape[3] * L.w.shape[0] * L.w.shape[1] * kh * kw
    stats["acc_bits_max"] = max(stats["acc_bits_max"], bits)
    stats["peak_words"] = max(stats["peak_words"], crop.shape[2] * crop.shape[3] * math.ceil(crop.shape[1] / 8))
    return y


def _mask(y, reg, hw):
    """zero every position outside the true map [0,H)x[0,W) (= zero padding of the untiled network)"""
    ys = torch.arange(reg[0], reg[1], device=y.device).view(-1, 1)
    xs = torch.arange(reg[2], reg[3], device=y.device).view(1, -1)
    m = ((ys >= 0) & (ys < hw[0]) & (xs >= 0) & (xs < hw[1])).to(y.dtype)
    return y * m


def _out_hw(L, hw):
    kh, kw, sy, sx, py, px = _layer_geom(L)
    return ((hw[0] + 2 * py - kh) // sy + 1, (hw[1] + 2 * px - kw) // sx + 1)


def _slot_back(q, name, oreg):
    """regions (output region of each layer, from last to first) for a slot; returns input region and per-layer regs"""
    regs = []
    reg = oreg
    for ln in reversed(slot_layers(q, name)):
        regs.append(reg)
        reg = _back(q["layers"][ln], reg)
    return reg, list(reversed(regs))


def _slot_fwd(q, name, t, treg, oregs, in_hw, G, stats, group_first_only=True):
    hw = in_hw
    for i, ln in enumerate(slot_layers(q, name)):
        L = q["layers"][ln]
        hw = _out_hw(L, hw)
        g = G if (not group_first_only or (name == "conv0" and i == 0)) else None
        t = _run(L, t, treg, oregs[i], hw, g, stats)
        treg = oregs[i]
    return t, treg, hw


def final_hw(q, hw):
    """size of the final feature map, propagated through conv0 and the conv1 / conv2 chain of every stack; the shortcut
    chain must give the same size"""
    hw = tuple(hw)
    for ln in slot_layers(q, "conv0"):
        hw = _out_hw(q["layers"][ln], hw)
    for i in (1, 2, 3):
        main = hw
        for ln in slot_layers(q, f"stack{i}.conv1") + slot_layers(q, f"stack{i}.conv2"):
            main = _out_hw(q["layers"][ln], main)
        sc = hw
        for ln in slot_layers(q, f"stack{i}.shortcut"):
            sc = _out_hw(q["layers"][ln], sc)
        assert main == sc, (i, main, sc)
        hw = main
    return hw


def tiled_forward(q, x, T, G=None):
    """x: int NCHW full image (any H, W); T: input tile size, a multiple of 4 (the network stride); tiles are squares of
    T // 4 final-map positions; G: conv0 spectral group size. Returns logits, pooled sums, stats."""
    N, C, H, W = x.shape
    x = x.long()
    stats = {"macs": 0, "acc_bits_max": 0, "peak_words": 0, "tiles": 0}
    Hf, Wf = final_hw(q, (H, W))
    tf = max(T // 4, 1)
    pooled = None
    for fy0 in range(0, Hf, tf):
        for fx0 in range(0, Wf, tf):
            fr = (fy0, min(Hf, fy0 + tf), fx0, min(Wf, fx0 + tf))
            stats["tiles"] += 1
            # backward: stack3 -> stack2 -> stack1 -> conv0 -> image (bounding hulls over residual branches)
            plan, reg = {}, fr
            for i in (3, 2, 1):
                p = f"stack{i}"
                r2_in, r2 = _slot_back(q, f"{p}.conv2", reg)
                r1_in, r1 = _slot_back(q, f"{p}.conv1", r2_in)
                rs_in, rs = _slot_back(q, f"{p}.shortcut", reg)
                plan[p] = (reg, r1, r2, rs, r1_in, rs_in)
                reg = _hull(r1_in, rs_in)
            r0_in, r0 = _slot_back(q, "conv0", reg)
            # input region with zeros outside the image (true padding)
            img = torch.zeros((N, C, r0_in[1] - r0_in[0], r0_in[3] - r0_in[2]), dtype=torch.long, device=x.device)
            sy0, sy1, sx0, sx1 = max(0, r0_in[0]), min(H, r0_in[1]), max(0, r0_in[2]), min(W, r0_in[3])
            img[:, :, sy0 - r0_in[0]:sy1 - r0_in[0], sx0 - r0_in[2]:sx1 - r0_in[2]] = x[:, :, sy0:sy1, sx0:sx1]
            a, areg, hw = _slot_fwd(q, "conv0", img, r0_in, r0, (H, W), G, stats)
            for i in (1, 2, 3):
                p = f"stack{i}"
                oreg, r1, r2, rs, r1_in, rs_in = plan[p]
                # a covers areg (hull); conv1 chain then conv2 chain; shortcut
                h, hreg, hw1 = _slot_fwd(q, f"{p}.conv1", a, areg, r1, hw, None, stats)
                y, yreg, hw2 = _slot_fwd(q, f"{p}.conv2", h, hreg, r2, hw1, None, stats)
                s, sreg, hws = _slot_fwd(q, f"{p}.shortcut", a, areg, rs, hw, None, stats)
                assert yreg == sreg == oreg and hw2 == hws, (p, yreg, sreg, oreg)
                a = _mask((y + s).clamp(*qrange(q["a_bits"][p], False)), oreg, hw2)
                areg, hw = oreg, hw2
            part = a.sum((2, 3))
            pooled = part if pooled is None else pooled + part
    logits = (pooled.double() @ q["fc"]["w"].double().to(x.device).T).round().long() + q["fc"]["b"].to(x.device)
    return logits, pooled, stats


def untiled_macs(q, x):
    """MACs of the untiled integer network (for the halo-overhead ratio)"""
    from flow.quant import int_forward
    tr = {}
    int_forward(q, x[:1].long(), tr)
    m = 0
    for name, L in q["layers"].items():
        o = tr[f"{name}.out"]
        m += o.shape[2] * o.shape[3] * L.w.shape[0] * L.w.shape[1] * L.w.shape[2] * L.w.shape[3]
    return m
