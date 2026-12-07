"""
M3 packer: a whole exported network as a TILE PROGRAM for net_core_t.sv (fused spatial tiling, exact integers).

  netgen_tile.py --export <dir> --out <dir> --tf <tile size on the final map> [--region_depths]

Weights, constants, conv0 split / grouping and the execution plan are produced by the unchanged CF1 packer
netgen_cd.build (read in place); its untiled descriptors are decoded and re-encoded per tile with the tile's geometry:

- The final block-output map is cut into tf x tf tiles (the last row / column of tiles may be smaller: non-divisible
  sizes are allowed). For each tile the output region of every layer is derived backwards exactly as
  V3/02_Software/tiled_ref.py (kernel, stride, padding per axis; the block input of a residual block is the bounding
  hull of what conv1 and the shortcut need).
- Every region is CLIPPED to its true feature map: only in-map positions are stored and computed (no wasted outputs).
  A layer reading a clipped buffer that starts at map position (y0, x0) and writing outputs starting at (oy0, ox0)
  uses the signed offset py = pad + y0 - stride * oy0 (same for x); reads outside the buffer are outside the map and
  are the zero padding of the untiled network (the core's bounds check).
- Identity residual: the block input buffer is larger than the block output region; res_base points at the first
  output position inside it, res_roww = w_out * cog words per output row, res_skip = (w_in - w_out) * cog.
- Projection shortcut: computed for exactly the block output region (linear S-memory order = conv2 output order).
- Descriptors: tile-major (tile t uses desc_base = t * L, L layers). The host loads each tile's clipped input crop into
  the image region, runs the slice, and reads the tile's final region; the global pool sums the tiles (exact).

-> <out>/: weights / constants (from netgen_cd), desc.hex (all tiles), net_desc.svh, net_top.sv (net_core_t), tile.json
"""
import argparse
import json
import math
import os
import sys
from pathlib import Path

SATX = Path(os.environ["SATX_ROOT"])
ORIG = Path(os.environ["ORIG_ROOT"])
CF1_RTL = Path(__file__).resolve().parent  # release layout: netgen_cd.py is in this directory
sys.path[:0] = [str(ORIG), str(CF1_RTL)]

from netgen_cd import PAR, build, desc_fields  # noqa: E402


def fields_t(reg_depth, s_depth, w_depth, k_depth, k2_depth):
    f = []
    for name, wd in desc_fields(0, reg_depth, s_depth, w_depth, k_depth, k2_depth):
        f.append((name, 8) if name in ("py", "px") else (name, wd))  # signed offsets
    return f + [("res_roww", 14), ("res_skip", 14)]


def decode(word, fields):
    out, shift = {}, sum(w for _, w in fields)
    for name, wd in fields:
        shift -= wd
        out[name] = (word >> shift) & ((1 << wd) - 1)
    return out


def encode(d, fields):
    word = 0
    for f, wd in fields:
        v = int(d[f])
        assert -(1 << (wd - 1)) <= v < (1 << wd), (f, v, wd)
        word = (word << wd) | (v & ((1 << wd) - 1))
    return word


def geom(L):
    return L["kh"], L["kw"], L["stride"][0], L["stride"][1], L["pad"][0], L["pad"][1]


def out_hw(L):
    kh, kw, sy, sx, py, px = geom(L)
    return (L["h_in"] + 2 * py - kh) // sy + 1, (L["w_in"] + 2 * px - kw) // sx + 1


def need(L, r):
    kh, kw, sy, sx, py, px = geom(L)
    return (r[0] * sy - py, (r[1] - 1) * sy - py + kh, r[2] * sx - px, (r[3] - 1) * sx - px + kw)


def hull(a, b):
    return (min(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), max(a[3], b[3]))


def clip(r, hw):
    c = (max(r[0], 0), min(r[1], hw[0]), max(r[2], 0), min(r[3], hw[1]))
    assert c[1] > c[0] and c[3] > c[2], ("empty region", r, hw)
    return c


def words(r, c):
    return (r[1] - r[0]) * (r[3] - r[2]) * math.ceil(c / PAR)


def build_tiles(export, out_dir, tf, region_depths=True):
    export, out_dir = Path(export), Path(out_dir)
    base_dir = out_dir / "base"
    # unchanged CF1 packing (weights, constants, plan). Its UNTILED descriptors are only decoded here, never run, so
    # they are encoded with 8-bit size fields: a 128 x 128 map does not fit the core's 7-bit fields untiled (that is
    # what tiling is for); every tile descriptor below uses the core's 7-bit fields (tile buffers <= 127).
    import netgen_cd
    orig_fields = netgen_cd.desc_fields

    def wide_fields(*a):
        return [(n, 8) if n in ("h_in", "w_in", "h_out", "w_out") else (n, w) for n, w in orig_fields(*a)]

    netgen_cd.desc_fields = wide_fields
    try:
        net = build(export, base_dir, region_depths=region_depths)
    finally:
        netgen_cd.desc_fields = orig_fields
    assert len(descs_check := (base_dir / "desc.hex").read_text().split()) == len(net["plan"]), len(descs_check)
    info = json.loads((export / "model.json").read_text())
    meta = {L["name"]: L for L in info["layers"]}
    f0 = [tuple(x) for x in net["fields"]]
    d0 = [decode(int(x, 16), f0) for x in (base_dir / "desc.hex").read_text().split()]
    plan = net["plan"]
    assert len(d0) == len(plan)
    first = plan[0]["name"]
    H, W = meta[first]["h_in"], meta[first]["w_in"]
    lastL = meta[plan[-1]["name"]]
    Hf, Wf = out_hw(lastL)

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
            img = clip(reg, (H, W))
            bin_ = {"stack1": creg[slot("conv0")[-1]], "stack2": creg[slot("stack1.conv2")[-1]],
                    "stack3": creg[slot("stack2.conv2")[-1]]}
            tiles.append({"final_region": fr, "image_crop": img, "creg": creg, "block_in": bin_})

    # source tensor of every step
    def source(t, n):
        if n == first:
            return t["image_crop"]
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

    # region / S-memory depths over all tiles
    cig0 = net["conv0_groups"]
    need_w = [0, 0, 0, 0]
    s_need = 1
    for t in tiles:
        for st, d in zip(plan, d0):
            n = st["name"]
            src, c = source(t, n), t["creg"][n]
            if n == first:
                need_w[2] = max(need_w[2], (src[1] - src[0]) * (src[3] - src[2]) * cig0)
            else:
                need_w[st["in_reg"]] = max(need_w[st["in_reg"]], words(src, meta[n]["c_in"]))
            if st["mode"] == "conv_s":
                s_need = max(s_need, words(c, meta[n]["c_out"]))
            else:
                need_w[st["out_reg"]] = max(need_w[st["out_reg"]], words(c, meta[n]["c_out"]))
    reg_depth = max(max(need_w), 2)
    P = dict(net["params"])
    fields = fields_t(reg_depth, s_need, P["W_DEPTH"], P["K_DEPTH"], P["K2_DEPTH"])

    descs, tile_rows = [], []
    for ti, t in enumerate(tiles):
        cyc = 0
        for st, d in zip(plan, d0):
            n, L = st["name"], meta[st["name"]]
            kh, kw, sy, sx, py, px = geom(L)
            src, c = source(t, n), t["creg"][n]
            e = dict(d)
            e.update(h_in=src[1] - src[0], w_in=src[3] - src[2], h_out=c[1] - c[0], w_out=c[3] - c[2],
                     py=py + src[0] - sy * c[0], px=px + src[2] - sx * c[2])
            e["n_out"] = e["h_out"] * e["w_out"] * d["cog"]
            for k in ("in_base", "out_base", "res_base", "s_base"):
                e[k] = 0
            e["res_roww"], e["res_skip"] = 1, 0
            if st["mode"] == "res_id":
                a = t["block_in"][n.split(".")[0]]
                aw_ = a[3] - a[2]
                e["res_base"] = ((c[0] - a[0]) * aw_ + (c[2] - a[2])) * d["cog"]
                e["res_roww"] = e["w_out"] * d["cog"]
                e["res_skip"] = (aw_ - e["w_out"]) * d["cog"]
            # the address pipeline computes local rows with 9-bit signed arithmetic
            assert sy * (e["h_out"] - 1) + kh - 1 - e["py"] < 256 and sx * (e["w_out"] - 1) + kw - 1 - e["px"] < 256
            descs.append(encode(e, fields))
            cyc += e["n_out"] * d["kh"] * d["kw"] * d["cig"]
        fin = t["creg"][plan[-1]["name"]]
        tile_rows.append({"tile": ti, "desc_base": ti * len(plan), "final_region": t["final_region"],
                          "final_clipped": fin, "image_crop": t["image_crop"], "mac_cycles": cyc,
                          "image_words": (t["image_crop"][1] - t["image_crop"][0]) * (t["image_crop"][3] - t["image_crop"][2]) * cig0,
                          "fin_words": words(fin, lastL["c_out"])})

    out_dir.mkdir(parents=True, exist_ok=True)
    dbits = sum(w for _, w in fields)
    (out_dir / "desc.hex").write_text("".join(f"{x:0{(dbits + 3) // 4}x}\n" for x in descs))
    (out_dir / "net_desc.svh").write_text(
        "// generated by V3/03_RTL/m3/netgen_tile.py: tile descriptor of net_core_t.sv, MSB first\n"
        "typedef struct packed {\n" + "".join(f"  logic [{wd - 1}:0] {f};\n" for f, wd in fields) + "} desc_t;\n")
    params = {**P, "N_LAYERS": len(descs), "REG_DEPTH": reg_depth, "S_DEPTH": s_need, "DESC_W": dbits}
    for r in range(4):
        params.pop(f"REG_DEPTH{r}", None)
        if region_depths:
            params[f"REG_DEPTH{r}"] = max(need_w[r], 2)
    files = {f"{k}_FILE": str((base_dir / v).resolve()) for k, v in
             {"WEIGHT": "weights.hex", "BIAS": "bias.hex", "MULT": "mult.hex", "SHIFT": "shift.hex",
              "MULT2": "mult2.hex", "SHIFT2": "shift2.hex"}.items()}
    files["DESC_FILE"] = str((out_dir / "desc.hex").resolve())
    ra = max(1, (reg_depth - 1).bit_length())
    lw = max(1, (len(descs) - 1).bit_length())
    plist = [f".{k}({v})" for k, v in params.items()] + [f'.{k}("{v}")' for k, v in files.items()]
    (out_dir / "net_top.sv").write_text(f"""// generated by V3/03_RTL/m3/netgen_tile.py: {export.name}, {len(tiles)} tiles (tf {tf}), net_core_t
module net_top (
    input  logic clk,
    input  logic rst_n,
    input  logic start,
    input  logic [7:0] n_layers,
    input  logic [{lw}-1:0] desc_base,
    output logic busy,
    output logic done,
    output logic [31:0] cycles,
    input  logic host_we,
    input  logic [1:0] host_wreg,
    input  logic [{ra}-1:0] host_waddr,
    input  logic [{PAR * P['AW']}-1:0] host_wdata,
    input  logic [1:0] host_rreg,
    input  logic [{ra}-1:0] host_raddr,
    output logic [{PAR * P['AW']}-1:0] host_rdata
);
  net_core_t #(
      {(',' + chr(10) + '      ').join(plist)}
  ) u_core (.*);
endmodule
""")
    untiled_words = {"image": H * W * cig0}
    tj = {"export": export.name, "tf": tf, "n_tiles": len(tiles), "layers_per_tile": len(plan), "params": params,
          "split": net["split"], "final_reg": net["final_reg"], "image_reg": 2, "final_shape": net["final_shape"],
          "input_shape": net["input_shape"], "conv0_groups": cig0, "plan": plan, "fields": fields,
          "untiled_conv_cycles": net["conv_cycles"], "untiled_params": net["params"],
          "tiled_mac_cycles": sum(r["mac_cycles"] for r in tile_rows), "region_words": need_w, "s_words": s_need,
          "untiled_region_words": [net["params"].get(f"REG_DEPTH{r}", net["params"]["REG_DEPTH"]) for r in range(4)],
          "untiled_image_words": untiled_words["image"], "tiles": tile_rows}
    (out_dir / "tile.json").write_text(json.dumps(tj, indent=1))
    return tj


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--export", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--tf", type=int, required=True)
    a = p.parse_args()
    t = build_tiles(a.export, a.out, a.tf)
    print(json.dumps({k: t[k] for k in ("n_tiles", "tiled_mac_cycles", "untiled_conv_cycles", "region_words",
                                        "untiled_region_words")}))
