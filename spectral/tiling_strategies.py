"""
Comparison of spatial execution strategies for the ResNet-8 integer networks (V3 section 6), per input shape:

  S0 untiled layer-by-layer (frozen core): all maps on chip (M1b-sized regions incl. the image)
  S1 fused full-network tiles of size T (tiled_ref, measured MAC overhead / peak tile words from the 323-case run)
  S2 layer-wise tiling with off-chip intermediate maps: no recomputation; on-chip only tile buffers; every map is
     written and read once off chip
  S3 whole-network line-buffer streaming: each layer keeps k_h input rows (+1 for the incoming row) of its input map;
     residual branches buffer the shortcut operand for the main-branch row delay; no recomputation, input read once
  S4 hybrid: M2 streamed first layer (3-row line buffer, image never stored) + untiled on-chip body (M1b regions
     without the image)
Quantities in 8-lane words (PAR = 8 channels per word); MACs exact from the layer list; on-chip M20K via the bank
model (Quartus power-of-two depth per bank, 48-bit words). Labels: S0 / S4 memory = ANALYTICAL validated against
Quartus (M1b); S1 = SIMULATED (tiled_ref); S2 / S3 = ANALYTICAL (not implemented).
-> 06_Results/tiling_strategies.json, tables/tiling_strategies.md
"""
import json
import math
import os
from pathlib import Path

from flow.quant import load_export

V3 = Path(os.environ["SATX_V3_ROOT"])
CD = V3.parent
CASES = {"13x64 E (CF1 X)": CD / "06_Exports/EuroSAT_Multispectral/f24_Ls8.s16.s16.s16.f24.s16_stfsvd8_mse6b6_s5_w4a6_qat",
         "13x128 E fsvd8 (syn)": V3 / "06_Exports/synthetic/syn_13x128_fsvd8",
         "202x64 E fsvd16 (syn)": V3 / "06_Exports/synthetic/syn_202x64_fsvd16",
         "202x128 E pw16 (syn)": V3 / "06_Exports/synthetic/syn_202x128_pw16"}
TILED = {"13x64 E (CF1 X)": "cf1_E_13x64", "13x128 E fsvd8 (syn)": "syn_13x128_fsvd8",
         "202x64 E fsvd16 (syn)": "syn_202x64_fsvd16", "202x128 E pw16 (syn)": "syn_202x128_pw16"}


def words(h, w, c):
    return h * w * math.ceil(c / 8)


def m20k_bank(depth, width=48):
    if depth <= 0:
        return 0
    def m(d):
        return min(math.ceil(d / dd) * math.ceil(width / ww) for dd, ww in ((512, 40), (1024, 20), (2048, 10)))
    if depth & (depth - 1) == 0:
        return m(depth)
    b0 = 1 << (depth.bit_length() - 1)
    r = depth - b0
    return m(b0) + m(1 << max(r - 1, 1).bit_length())


def layers_of(q, h):
    """ordered (name, c_in, c_out, k, stride, h_in, h_out) with the block structure"""
    out, hh = [], h
    names = list(q["layers"])
    for n in names:
        L = q["layers"][n]
        co, ci, kh, kw = L.w.shape
        out.append((n, ci, co, kh, L.stride[0], L.pad[0]))
    return out


def main():
    tiled = json.loads((V3 / "06_Results/tiled_ref_tests.json").read_text())["cases"]
    res, L = {}, ["# Spatial execution strategies (V3 section 6)", "",
                  "Words = 8-lane words; M20K estimated with the Quartus bank model (power-of-two banks, 48-bit words). "
                  "S1 from the exact tiled reference (SIMULATED); S0 / S4 validated memory model; S2 / S3 ANALYTICAL.", ""]
    for name, d in CASES.items():
        q = load_export(d)
        meta = json.loads((d / "model.json").read_text())
        lay = {x["name"]: x for x in meta["layers"]}
        macs = sum(x["h_in"] // x["stride"][0] * (x["w_in"] // x["stride"][1]) * x["c_out"] * x["c_in"] * x["kh"] * x["kw"]
                   for x in meta["layers"])
        first = "conv0.0" if "conv0.0" in lay else "conv0"
        H, C = lay[first]["h_in"], lay[first]["c_in"]
        img = words(H, H, C)
        out_words = {n: words((x["h_in"] + 2 * x["pad"][0] - x["kh"]) // x["stride"][0] + 1,
                              (x["w_in"] + 2 * x["pad"][1] - x["kw"]) // x["stride"][1] + 1, x["c_out"])
                     for n, x in lay.items()}
        maps_total = sum(out_words.values())
        # S0: regions = image + largest maps (M1b plan: 4 regions); approximate as image + 3 largest distinct outputs
        largest = sorted(out_words.values(), reverse=True)
        s0_words = img + sum(largest[:3])
        s0_m20k = m20k_bank(img) + sum(m20k_bank(x) for x in largest[:3])
        # S3 line buffers: per layer (k_h + 1) rows of its input; residual skip delay 2 rows of the block input
        s3 = 0
        for n, x in lay.items():
            s3 += (x["kh"] + 1) * x["w_in"] * math.ceil(x["c_in"] / 8)
        for i in (1, 2, 3):
            sc = lay.get(f"stack{i}.shortcut")
            if sc:
                s3 += 2 * 2 * sc["w_in"] * math.ceil(sc["c_in"] / 8)
        # S4: 3-row line buffer for the first layer + body regions without the image
        lb = 3 * H * math.ceil(C / 8)
        s4_words = lb + sum(largest[:3])
        s4_m20k = m20k_bank(lb) + sum(m20k_bank(x) for x in largest[:3])
        rows = {"S0 untiled": {"mac_overhead_pct": 0.0, "onchip_words": s0_words, "m20k_est": s0_m20k,
                               "offchip_words": img, "control": "low (frozen)"},
                "S2 layer-wise, off-chip maps": {"mac_overhead_pct": 0.0, "onchip_words": None, "m20k_est": None,
                                                 "offchip_words": img + 2 * maps_total, "control": "medium (DMA per layer)"},
                "S3 network line buffers": {"mac_overhead_pct": 0.0, "onchip_words": s3, "m20k_est": None,
                                            "offchip_words": img, "control": "high (per-layer row scheduler, stride, residual delay)"},
                "S4 M2 stem + untiled body": {"mac_overhead_pct": 0.0, "onchip_words": s4_words, "m20k_est": s4_m20k,
                                              "offchip_words": img, "control": "low-medium (implemented front-end)"}}
        for r in tiled[TILED[name]]["rows"]:
            if r["group"] is None and r["tile"] < H:
                rows[f"S1 fused tiles T={r['tile']}"] = {"mac_overhead_pct": round(100 * r["mac_overhead"], 1),
                                                        "onchip_words": r["peak_region_words"], "m20k_est": None,
                                                        "offchip_words": None, "control": "medium (tile loop, halo crop)"}
        res[name] = {"input": [C, H, H], "macs": macs, "image_words": img, "rows": rows}
        L += [f"## {name}: input {C}×{H}×{H}, {macs / 1e6:.1f} M MACs, image {img:,} words", "",
              "| Strategy | Extra MACs | On-chip words (peak) | M20K est. (of 353) | Off-chip words / image | Control |",
              "|---|---|---|---|---|---|"]
        for k, v in rows.items():
            L.append(f"| {k} | {v['mac_overhead_pct']:+.1f} % | {v['onchip_words'] if v['onchip_words'] is None else format(v['onchip_words'], ',')} | "
                     f"{v['m20k_est'] if v['m20k_est'] is not None else '–'} | "
                     f"{'–' if v['offchip_words'] is None else format(v['offchip_words'], ',')} | {v['control']} |")
        L.append("")
    (V3 / "06_Results/tiling_strategies.json").write_text(json.dumps(res, indent=1))
    (V3 / "06_Results/tables/tiling_strategies.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
