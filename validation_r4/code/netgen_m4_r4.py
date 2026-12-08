"""
R4 COPY of 03_RTL/m4g_r1/netgen_m4.py (make_r4_tools.py): imports from m4g_r1; argument buffers (1 or 2).

M4 packer: an exported network as an integrated streaming-stem + tiled-body + on-FPGA-head program for m4_top.sv.

  netgen_m4.py --export <dir> --out <dir> --tf <final-map tile size> --stem_mode tile|full [--lb_rows 4]

1. Unchanged CF1 packing (netgen_cd.build, wide size fields as in netgen_tile): weights, constants, plan.
2. The stem layer (conv0, or conv0.0 of a factorized fsvd / pw stem) moves to the stream unit (stream_conv_v4.sv):
   its weights / constants are written as the stream ROMs and REMOVED from the core ROMs (no duplicate storage); the
   other layers' w_base / k_base are rebased. The core runs the body (plan[1:]).
3. Regions: the stem output lives in region S = 3, reserved (the core never writes it, so the stream can write the next
   tile's stem while the core runs). Body tensors are re-allocated to regions 0..2 by liveness (asserted).
4. Tiles: as netgen_tile (final map cut into tf x tf tiles, regions derived backwards, clipped).
   - "tile" stem mode: pass t streams tile t's crop = (stem region + halo) clipped to the image; the stream computes
     only the stem region (window), written to half (t mod 2) of S. Input re-reads and halo recomputation are counted.
   - "full" stem mode: one pass streams the whole image once and writes the whole stem map into S; the first body
     layer of each tile reads its window of that map via the in_stride descriptor field.
5. Head: fc weights / bias ROMs for m4_head.sv; pass / tile tables for the controller.
-> <out>/: base/ (CF1 packing, untouched), core ROMs (core_*.hex), stream ROMs (stem_*.hex), fc_*.hex, desc.hex,
   net_desc.svh, pass.hex, tile.hex, m4_pack.sv (wrapper with every parameter), m4.json
"""
import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(os.environ["SATX_V3_ROOT"]) / "03_RTL" / "m4g_r1"  # R4: resolve imports as the original
SATX = Path(os.environ["SATX_ROOT"])
ORIG = Path(os.environ["ORIG_ROOT"])
CF1_RTL = SATX / "10_Spectral_CoDesign" / "03_RTL"
sys.path[:0] = [str(HERE.parent / "m3"), str(ORIG), str(CF1_RTL)]

from netgen_cd import PAR, build  # noqa: E402
from netgen_tile import clip, decode, encode, fields_t, geom, hull, need, out_hw, words  # noqa: E402

S_REG = 3


def tw(v, bits):
    return int(v) & ((1 << bits) - 1)


def pack(vals, bits):
    w = 0
    for i, v in enumerate(vals):
        w |= tw(v, bits) << (i * bits)
    return w


def hexfile(path, words_, width):
    d = (width + 3) // 4
    Path(path).write_text("".join(f"{w:0{d}x}\n" for w in (words_ or [0])))


def qrange(bits, signed):
    return (-(1 << (bits - 1)), (1 << (bits - 1)) - 1) if signed else (0, (1 << bits) - 1)


def tile_regions(meta, plan, H, W, Hf, Wf, tf):
    """netgen_tile's backward region derivation (identical rules)"""
    def slot(name):
        return [f"{name}.0", f"{name}.2"] if f"{name}.0" in meta else [name]
    tiles = []
    for fy0 in range(0, Hf, tf):
        for fx0 in range(0, Wf, tf):
            fr = (fy0, min(Hf, fy0 + tf), fx0, min(Wf, fx0 + tf))
            oreg, blk = {}, {}
            reg = fr
            for i in (3, 2, 1):
                p = f"stack{i}"
                r = reg
                for ln in reversed(slot(f"{p}.conv2")):
                    oreg[ln] = r
                    r = need(meta[ln], r)
                for ln in reversed(slot(f"{p}.conv1")):
                    oreg[ln] = r
                    r = need(meta[ln], r)
                sc = f"{p}.shortcut"
                oreg[sc] = reg
                reg = hull(r, need(meta[sc], reg))
                blk[p] = reg
            for ln in reversed(slot("conv0")):
                oreg[ln] = reg
                reg = need(meta[ln], reg)
            creg = {n: clip(r, out_hw(meta[n])) for n, r in oreg.items()}
            bin_ = {"stack1": creg[slot("conv0")[-1]], "stack2": creg[slot("stack1.conv2")[-1]],
                    "stack3": creg[slot("stack2.conv2")[-1]]}
            tiles.append({"final_region": fr, "creg": creg, "block_in": bin_})
    return tiles, slot


def build_m4(export, out_dir, tf, stem_mode, lb_rows=4, buffers=2):
    assert buffers in (1, 2)
    export, out_dir = Path(export), Path(out_dir)
    base_dir = out_dir / "base"
    import netgen_cd
    orig_fields = netgen_cd.desc_fields

    def wide_fields(*a):
        return [(n, 8) if n in ("h_in", "w_in", "h_out", "w_out") else (n, w) for n, w in orig_fields(*a)]
    netgen_cd.desc_fields = wide_fields
    try:
        net = build(export, base_dir, region_depths=True)
    finally:
        netgen_cd.desc_fields = orig_fields
    info = json.loads((export / "model.json").read_text())
    z = np.load(export / "model.npz")
    meta = {L["name"]: L for L in info["layers"]}
    f0 = [tuple(x) for x in net["fields"]]
    d0 = [decode(int(x, 16), f0) for x in (base_dir / "desc.hex").read_text().split()]
    plan = net["plan"]
    P = dict(net["params"])
    AW = P["AW"]
    stem = plan[0]["name"]
    assert stem in ("conv0", "conv0.0"), stem
    Ls = meta[stem]
    KS = Ls["kh"]
    assert Ls["kh"] == Ls["kw"] and KS in (1, 3) and tuple(Ls["stride"]) == (1, 1) and tuple(Ls["pad"]) == ((KS - 1) // 2,) * 2
    assert Ls["out_bits"] <= AW
    H, W = Ls["h_in"], Ls["w_in"]
    Hs, Ws = out_hw(Ls)
    lastL = meta[plan[-1]["name"]]
    Hf, Wf = out_hw(lastL)
    body, dbody = plan[1:], d0[1:]
    Lb = len(body)

    # ---------------------------------------------------------------- core ROMs without the stem
    n_w0 = d0[0]["cog"] * d0[0]["kh"] * d0[0]["kw"] * d0[0]["cig"]
    n_k0 = d0[0]["cog"]
    assert d0[0]["w_base"] == 0 and d0[0]["k_base"] == 0
    assert all(d["w_base"] >= n_w0 and d["k_base"] >= n_k0 for d in dbody)
    rom = {}
    for k, f, drop in (("WEIGHT", "weights.hex", n_w0), ("BIAS", "bias.hex", n_k0), ("MULT", "mult.hex", n_k0),
                       ("SHIFT", "shift.hex", n_k0), ("MULT2", "mult2.hex", 0), ("SHIFT2", "shift2.hex", 0)):
        lines = (base_dir / f).read_text().split()
        (out_dir / f"core_{f}").write_text("".join(x + "\n" for x in (lines[drop:] or ["0"])))
        rom[k] = (out_dir / f"core_{f}").resolve()
    W_DEPTH, K_DEPTH = P["W_DEPTH"] - n_w0, P["K_DEPTH"] - n_k0

    # ---------------------------------------------------------------- region re-allocation (S reserved)
    reg2t, ins, ress, outs = {2: "img"}, [], [], []
    for i, st in enumerate(plan):
        ins.append(reg2t[st["in_reg"]])
        ress.append(reg2t[st["res_reg"]] if st["mode"] == "res_id" else None)
        outs.append(i if st["out_reg"] is not None else None)
        if st["out_reg"] is not None:
            reg2t[st["out_reg"]] = i
    last_use = {}
    for i in range(len(plan)):
        for t in (ins[i], ress[i]):
            if t is not None:
                last_use[t] = max(last_use.get(t, -1), i)
    t2r, holds = {"img": None, 0: S_REG}, {0: None, 1: None, 2: None}
    for i in range(1, len(plan)):
        if outs[i] is None:
            continue
        free = [r for r in (0, 1, 2) if holds[r] is None or last_use.get(holds[r], -1) < i]
        assert free, f"no free region for {plan[i]['name']} (body needs more than 3 live tensors)"
        t2r[i] = free[0]
        holds[free[0]] = i
    regs = [{"in": t2r[ins[i]], "out": t2r.get(outs[i]), "res": t2r.get(ress[i]) if ress[i] is not None else None}
            for i in range(len(plan))]
    for i in range(1, len(plan)):
        rr = [x for x in (regs[i]["in"], regs[i]["out"], regs[i]["res"]) if x is not None]
        assert len(set(rr)) == len(rr) and regs[i]["out"] != S_REG, (plan[i]["name"], regs[i])

    # ---------------------------------------------------------------- tiles, passes, descriptors
    tiles, slot = tile_regions(meta, plan, H, W, Hf, Wf, tf)
    cog_s = math.ceil(Ls["c_out"] / PAR)

    def source(t, n):
        if n == "conv0.2":
            return t["creg"]["conv0.0"]
        p, rest = n.split(".", 1)
        if rest.startswith("shortcut") or rest in ("conv1", "conv1.0"):
            return t["block_in"][p]
        if rest == "conv1.2":
            return t["creg"][f"{p}.conv1.0"]
        if rest in ("conv2", "conv2.0"):
            return t["creg"][slot(f"{p}.conv1")[-1]]
        if rest == "conv2.2":
            return t["creg"][f"{p}.conv2.0"]
        raise ValueError(n)

    half = max(words(t["creg"][stem], Ls["c_out"]) for t in tiles)
    passes, tile_tab = [], []
    if stem_mode == "tile":
        for ti, t in enumerate(tiles):
            R = t["creg"][stem]
            crop = clip(need(Ls, R), (H, W))
            passes.append({"crop": crop, "window": R, "oy0": R[0] - crop[0], "ox0": R[2] - crop[2],
                           "s_base": (ti % 2) * half if buffers == 2 else 0, "wait_core": max(0, ti - (buffers - 1))})
            tile_tab.append({"need_pass": ti + 1})
        s_words = 2 * half if (len(tiles) > 1 and buffers == 2) else half
    else:
        passes.append({"crop": (0, H, 0, W), "window": (0, Hs, 0, Ws), "oy0": 0, "ox0": 0, "s_base": 0, "wait_core": 0})
        tile_tab = [{"need_pass": 1} for _ in tiles]
        s_words = Hs * Ws * cog_s
    for p in passes:
        assert p["oy0"] < lb_rows and p["oy0"] in (0, (KS - 1) // 2) and p["ox0"] in (0, (KS - 1) // 2), p

    def stem_buf(ti):
        """(y0, x0, stride, base) of the stem tensor's buffer for tile ti"""
        if stem_mode == "tile":
            R = tiles[ti]["creg"][stem]
            return R[0], R[2], R[3] - R[2], passes[ti]["s_base"]
        return 0, 0, Ws, 0

    need_w = {0: 0, 1: 0, 2: 0, S_REG: s_words}
    s_need = 1
    for t in tiles:
        for i, st in enumerate(body, start=1):
            n = st["name"]
            src, c = source(t, n), t["creg"][n]
            if ins[i] != 0:
                need_w[regs[i]["in"]] = max(need_w[regs[i]["in"]], words(src, meta[n]["c_in"]))
            if st["mode"] == "conv_s":
                s_need = max(s_need, words(c, meta[n]["c_out"]))
            else:
                need_w[regs[i]["out"]] = max(need_w[regs[i]["out"]], words(c, meta[n]["c_out"]))
    reg_depth = max(max(need_w.values()), 2)
    fields = fields_t(reg_depth, s_need, W_DEPTH, K_DEPTH, P["K2_DEPTH"]) + [("in_stride", 8)]
    descs, tile_rows, layer_regions = [], [], []
    for ti, t in enumerate(tiles):
        cyc = 0
        layer_regions.append([list(t["creg"][st["name"]]) for st in body])
        for i, (st, d) in enumerate(zip(body, dbody), start=1):
            n, L = st["name"], meta[st["name"]]
            kh, kw, sy, sx, py, px = geom(L)
            src, c = source(t, n), t["creg"][n]
            e = dict(d)
            e.update(h_in=src[1] - src[0], w_in=src[3] - src[2], h_out=c[1] - c[0], w_out=c[3] - c[2],
                     py=py + src[0] - sy * c[0], px=px + src[2] - sx * c[2])
            e["n_out"] = e["h_out"] * e["w_out"] * d["cog"]
            e.update(in_base=0, out_base=0, res_base=0, s_base=0, res_roww=1, res_skip=0, in_stride=e["w_in"])
            e.update(in_reg=regs[i]["in"], out_reg=regs[i]["out"] if regs[i]["out"] is not None else 0,
                     res_reg=regs[i]["res"] if regs[i]["res"] is not None else 0,
                     w_base=d["w_base"] - n_w0, k_base=d["k_base"] - n_k0)
            if ins[i] == 0:  # reads the stem tensor in S
                y0, x0, stride, base = stem_buf(ti)
                e["in_base"] = base + ((src[0] - y0) * stride + (src[2] - x0)) * d["cig"]
                e["in_stride"] = stride
                assert e["h_in"] * stride < (1 << 14)
            if st["mode"] == "res_id":
                if ress[i] == 0:  # block input = stem tensor in S
                    y0, x0, stride, base = stem_buf(ti)
                    e["res_base"] = base + ((c[0] - y0) * stride + (c[2] - x0)) * d["cog"]
                    e["res_skip"] = (stride - e["w_out"]) * d["cog"]
                else:
                    a = t["block_in"][n.split(".")[0]]
                    aw_ = a[3] - a[2]
                    e["res_base"] = ((c[0] - a[0]) * aw_ + (c[2] - a[2])) * d["cog"]
                    e["res_skip"] = (aw_ - e["w_out"]) * d["cog"]
                e["res_roww"] = e["w_out"] * d["cog"]
            assert sy * (e["h_out"] - 1) + kh - 1 - e["py"] < 256 and sx * (e["w_out"] - 1) + kw - 1 - e["px"] < 256
            descs.append(encode(e, fields))
            cyc += e["n_out"] * d["kh"] * d["kw"] * d["cig"]
        fin = t["creg"][plan[-1]["name"]]
        tile_rows.append({"tile": ti, "desc_base": ti * Lb, "final_clipped": fin, "body_mac_cycles": cyc,
                          "stem_region": t["creg"][stem], "fin_words": words(fin, lastL["c_out"])})

    # ---------------------------------------------------------------- stream (stem) ROMs
    w = z[f"{stem}.w"]
    co, ci, _, _ = w.shape
    NG, NOG = math.ceil(ci / PAR), math.ceil(co / PAR)
    # M4c: the stream's bias / multiplier / shift registers are reloaded once per item (KS*KS*NG taps); the pipeline
    # reads them up to 4 cycles after the load (stream_conv_v4.sv), so an item needs >= 4 taps (also true for m4b,
    # where it was implicit: every verified case has >= 9). A 1x1 stem needs >= 25 input channels (NG >= 4).
    assert NG * KS * KS >= 4, f"stream item of {NG * KS * KS} taps < 4 (1x1 stem with <= 24 input channels)"
    WWs, ACCs = int(Ls["w_bits"]), int(Ls["acc_bits"]) + 2
    lo, hi = qrange(Ls["out_bits"], Ls["out_signed"])
    sw_ = []
    for og in range(NOG):
        for ky in range(KS):
            for kx in range(KS):
                for g in range(NG):
                    sw_.append(pack([w[og * PAR + o, g * PAR + l, ky, kx] if og * PAR + o < co and g * PAR + l < ci else 0
                                     for o in range(PAR) for l in range(PAR)], WWs))
    b, M, sh = z[f"{stem}.b"], z[f"{stem}.M"], z[f"{stem}.sh"]
    hexfile(out_dir / "stem_weights.hex", sw_, PAR * PAR * WWs)
    hexfile(out_dir / "stem_bias.hex", [pack([b[og * PAR + o] if og * PAR + o < co else 0 for o in range(PAR)], ACCs)
                                        for og in range(NOG)], PAR * ACCs)
    hexfile(out_dir / "stem_mult.hex", [pack([M[og * PAR + o] if og * PAR + o < co else 0 for o in range(PAR)], 16)
                                        for og in range(NOG)], PAR * 16)
    hexfile(out_dir / "stem_shift.hex", [pack([sh[og * PAR + o] if og * PAR + o < co else 1 for o in range(PAR)], 6)
                                         for og in range(NOG)], PAR * 6)
    # ---------------------------------------------------------------- head ROMs
    fw, fb = z["fc.w"], z["fc.b"]
    K, C = fw.shape
    COG = math.ceil(C / PAR)
    FCW = int(info["fc"]["w_bits"])
    assert np.abs(fw).max() < (1 << (FCW - 1)) + 1
    hexfile(out_dir / "fc_w.hex", [pack([fw[k, og * PAR + l] if og * PAR + l < C else 0 for l in range(PAR)], FCW)
                                   for k in range(K) for og in range(COG)], PAR * FCW)
    POOL_W = AW + math.ceil(math.log2(Hf * Wf)) + 1
    # logit width: |logit| <= C * (2^POOL_W - 1) * 2^(FCW-1) + max|b|, plus a sign bit and one bit of margin
    bound = C * ((1 << POOL_W) - 1) * (1 << (FCW - 1)) + int(np.abs(fb).max())
    LOGIT_W = bound.bit_length() + 2
    hexfile(out_dir / "fc_b.hex", [tw(x, LOGIT_W) for x in fb], LOGIT_W)
    # ---------------------------------------------------------------- schedule tables, descriptors
    hexfile(out_dir / "pass.hex", [((p["crop"][1] - p["crop"][0]) << 100) | ((p["crop"][3] - p["crop"][2]) << 88)
                                   | (p["oy0"] << 76) | (p["ox0"] << 64) | ((p["window"][1] - p["window"][0]) << 52)
                                   | ((p["window"][3] - p["window"][2]) << 40) | (p["s_base"] << 16) | p["wait_core"]
                                   for p in passes], 112)
    hexfile(out_dir / "tile.hex", [(r["desc_base"] << 16) | tt["need_pass"] for r, tt in zip(tile_rows, tile_tab)], 32)
    dbits = sum(wd for _, wd in fields)
    (out_dir / "desc.hex").write_text("".join(f"{x:0{(dbits + 3) // 4}x}\n" for x in descs))
    (out_dir / "net_desc.svh").write_text(
        "// generated by V3/03_RTL/m4/netgen_m4.py: body descriptor of net_core_m4.sv, MSB first\n"
        "typedef struct packed {\n" + "".join(f"  logic [{wd - 1}:0] {f};\n" for f, wd in fields) + "} desc_t;\n")
    H_MAX = max(p["crop"][1] - p["crop"][0] for p in passes)
    W_MAX = max(p["crop"][3] - p["crop"][2] for p in passes)
    prm = {"PAR": PAR, "IN_W": int(Ls["in_bits"]), "S_WW": WWs, "S_ACC_W": ACCs, "S_OUT_LO": lo, "S_OUT_HI": hi,
           "H_MAX": H_MAX, "W_MAX": W_MAX, "NG": NG, "S_NOG": NOG, "KS": KS, "LB_ROWS": lb_rows,
           "AW": AW, "WW": P["WW"], "ACC_W": P["ACC_W"], "M_W": 16, "SH_W": 6, "N_LAYERS": len(descs),
           "REG_DEPTH": reg_depth, **{f"REG_DEPTH{r}": max(need_w[r], 2) for r in range(4)}, "S_DEPTH": s_need,
           "W_DEPTH": W_DEPTH, "K_DEPTH": K_DEPTH, "K2_DEPTH": P["K2_DEPTH"], "DESC_W": dbits,
           "N_PASS": len(passes), "N_TILE": len(tiles), "L_BODY": Lb, "S_REG": S_REG,
           "COG_FIN": COG, "K_CLS": K, "FCW": FCW, "POOL_W": POOL_W, "LOGIT_W": LOGIT_W}
    files = {"S_WEIGHT_FILE": out_dir / "stem_weights.hex", "S_BIAS_FILE": out_dir / "stem_bias.hex",
             "S_MULT_FILE": out_dir / "stem_mult.hex", "S_SHIFT_FILE": out_dir / "stem_shift.hex",
             **{f"{k}_FILE": v for k, v in rom.items()}, "DESC_FILE": out_dir / "desc.hex",
             "PASS_FILE": out_dir / "pass.hex", "TILE_FILE": out_dir / "tile.hex",
             "FC_W_FILE": out_dir / "fc_w.hex", "FC_B_FILE": out_dir / "fc_b.hex"}
    ra = max(1, (reg_depth - 1).bit_length())
    plist = [f".{k}({v})" for k, v in prm.items()] + [f'.{k}("{Path(v).resolve()}")' for k, v in files.items()]
    (out_dir / "m4_pack.sv").write_text(f"""// generated by V3/03_RTL/m4/netgen_m4.py: {export.name}, stem {stem} ({stem_mode}), {len(tiles)} tiles (tf {tf})
module m4_pack (
    input  logic clk, input logic rst_n, input logic start_frame,
    input  logic in_valid, output logic in_ready, input logic [{PAR * int(Ls['in_bits'])}-1:0] in_data,
    input  logic dbg_stall, output logic busy, output logic done, output logic [7:0] cls,
    input  logic [7:0] logit_idx, output logic signed [{LOGIT_W}-1:0] logit_data,
    output logic [31:0] cyc_frame, output logic [31:0] cyc_stream, output logic [31:0] cyc_core,
    output logic [31:0] cyc_overlap, output logic [31:0] cyc_core_wait, output logic [31:0] cyc_stream_wait,
    output logic [31:0] cyc_fc, output logic [31:0] in_words, output logic [31:0] in_stall,
    output logic [31:0] stem_words, output logic ext_conflict,
    input  logic [1:0] host_rreg, input logic [{ra}-1:0] host_raddr, output logic [{PAR * AW}-1:0] host_rdata
);
  m4_top #(
      {(',' + chr(10) + '      ').join(plist)}
  ) u_m4 (.*);
endmodule
""")
    stream_macs_cycles = sum((p["window"][1] - p["window"][0]) * (p["window"][3] - p["window"][2]) * NOG * KS * KS * NG
                             for p in passes)
    mj = {"export": export.name, "tf": tf, "stem_mode": stem_mode, "buffers": buffers, "stem": stem, "KS": KS, "n_tiles": len(tiles),
          "n_passes": len(passes), "layers_body": Lb, "params": prm, "plan_body": [st["name"] for st in body],
          "regions": regs, "region_words": [need_w[r] for r in range(4)], "s_words": s_need,
          "body_checks": [st.get("check") for st in body], "tile_layer_regions": layer_regions, "body_modes": [st["mode"] for st in body],
          "input_shape": [Ls["c_in"], H, W], "stem_shape": [Ls["c_out"], Hs, Ws], "final_shape": [lastL["c_out"], Hf, Wf],
          "passes": [{k: (list(v) if isinstance(v, tuple) else v) for k, v in p.items()} for p in passes],
          "tiles": tile_rows, "stem_out_words_per_image": sum(words(p["window"], Ls["c_out"]) for p in passes),
          "stem_out_words_untiled": Hs * Ws * cog_s,
          "input_words_streamed": sum((p["crop"][1] - p["crop"][0]) * (p["crop"][3] - p["crop"][2]) * NG for p in passes),
          "input_words_image": H * W * NG, "stream_mac_cycles": stream_macs_cycles,
          "stream_mac_cycles_untiled": Hs * Ws * NOG * KS * KS * NG,
          "body_mac_cycles": sum(r["body_mac_cycles"] for r in tile_rows),
          "core_rom_words_removed": {"weights": n_w0, "k": n_k0}, "untiled_conv_cycles": net["conv_cycles"]}
    (out_dir / "m4.json").write_text(json.dumps(mj, indent=1))
    return mj


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tf", type=int, required=True)
    ap.add_argument("--stem_mode", choices=["tile", "full"], default="tile")
    ap.add_argument("--lb_rows", type=int, default=4)
    ap.add_argument("--buffers", type=int, default=2)
    a = ap.parse_args()
    m = build_m4(a.export, a.out, a.tf, a.stem_mode, a.lb_rows, a.buffers)
    print(json.dumps({k: m[k] for k in ("export", "stem_mode", "n_tiles", "n_passes", "region_words", "regions",
                                        "input_words_streamed", "input_words_image", "stream_mac_cycles",
                                        "stream_mac_cycles_untiled", "body_mac_cycles")}, default=str))
