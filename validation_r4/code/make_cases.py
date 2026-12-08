"""Writes the registered case lists protocol/cases_{e1,e3,e4v,e5,e2}.json (R4 protocol sections E1-E5)."""
import json
import os
from pathlib import Path

V3 = Path(os.environ["SATX_V3_ROOT"])
R4 = V3 / "18_R4_Final_Scientific_Validation"
S = V3 / "06_Exports/synthetic"
HY = V3 / "06_Exports/HyRANK"
REAL = R4 / "exports/real"
EUR = V3.parent / "06_Exports/EuroSAT_Multispectral/f24_Ls8.s16.s16.s16.f24.s16_stfsvd8_mse6b6_s5_w4a6_qat"
SO2 = V3 / "06_Exports/So2Sat_LCZ42/s1_F_f16_s0_w4a6_qat"
P = R4 / "protocol"


def w(name, cases):
    for c in cases:
        if "export" in c:
            assert (Path(c["export"]) / "model.json").exists(), c
    (P / f"cases_{name}.json").write_text(json.dumps(cases, indent=1))
    print(name, len(cases))


e1 = json.loads((R4 / "code/e1_configs.json").read_text())
w("e1", [{"id": c["id"], "syn": {k: c[k] for k in ("c", "h", "body", "stem", "config", "in_bits")}, "mode": c["mode"],
          "tf": c["tf"], "buffers": 2, "group": "E1", "why": c["why"]} for c in e1["configs"]])

e3 = []
for wid, ex, tf, ctf in (("syn202d", S / "syn_202x128_dense_b8", 8, 32), ("syn202pw", S / "syn_202x128_pw16", 8, None),
                         ("r128K2", REAL / "real176x128_K2", 8, 32), ("r64K6", REAL / "real176x64_K6", 8, 16),
                         ("eur", EUR, 8, 16), ("hyK2", HY / "hys_F_dense_f16_s10_e075_w4a6", 2, 4)):
    e3 += [{"id": f"e3_{wid}_E", "export": str(ex), "mode": "tile", "tf": tf, "buffers": 2, "group": "E3", "why": "arm E: streaming, tiling, double buffer"},
           {"id": f"e3_{wid}_D", "export": str(ex), "mode": "tile", "tf": tf, "buffers": 1, "group": "E3", "why": "arm D: streaming, tiling, single buffer"}]
    if ctf:
        e3.append({"id": f"e3_{wid}_C", "export": str(ex), "mode": "full", "tf": ctf, "buffers": 2, "group": "E3",
                   "why": "arm C: streaming, no tiling (one tile, whole stem map)"})
w("e3", e3)

w("e4v", [
    {"id": "e4_r128K2_memmin", "export": str(REAL / "real176x128_K2"), "mode": "tile", "tf": 3, "buffers": 1, "group": "E4", "why": "memory-minimising feasible point"},
    {"id": "e4_r128K2_latband", "export": str(REAL / "real176x128_K2"), "mode": "tile", "tf": 23, "buffers": 2, "group": "E4", "why": "latency-minimising point, row band allowed"},
    {"id": "e4_r128K2_latraster", "export": str(REAL / "real176x128_K2"), "mode": "full", "tf": 16, "buffers": 2, "group": "E4", "why": "latency-minimising point, raster source (no re-read)"},
    {"id": "e4_r128K6_memmin", "export": str(REAL / "real176x128_K6"), "mode": "tile", "tf": 5, "buffers": 1, "group": "E4", "why": "memory-minimising feasible point"},
    {"id": "e4_r128K6_latband", "export": str(REAL / "real176x128_K6"), "mode": "tile", "tf": 16, "buffers": 2, "group": "E4", "why": "latency-minimising point, row band allowed"},
    {"id": "e4_syn202d_memmin", "export": str(S / "syn_202x128_dense_b8"), "mode": "tile", "tf": 4, "buffers": 1, "group": "E4", "why": "memory-minimising feasible point"},
    {"id": "e4_syn202pw_memmin", "export": str(S / "syn_202x128_pw16"), "mode": "tile", "tf": 4, "buffers": 1, "group": "E4", "why": "memory-minimising feasible point"}])

w("e5", [
    {"id": "e5_r64K2_E", "export": str(REAL / "real176x64_K2"), "mode": "tile", "tf": 8, "buffers": 2, "group": "E5", "why": "real 176-band 64x64 windows, trained dense K2"},
    {"id": "e5_r128K6_E", "export": str(REAL / "real176x128_K6"), "mode": "tile", "tf": 8, "buffers": 2, "group": "E5", "why": "real 176-band 128x128 windows, trained PW16 K6"}])

w("e2", [
    {"id": "e2_hyK6", "export": str(HY / "hys_Xp_pw16_f16_s10_e075_w4a6"), "mode": "full", "tf": 4, "buffers": 2, "group": "E2", "why": "HyRANK PW16 (board geometry)"},
    {"id": "e2_so2sat", "export": str(SO2), "mode": "full", "tf": 8, "buffers": 2, "group": "E2", "why": "So2Sat (board geometry)"},
    {"id": "e2_syn202x64", "export": str(S / "syn_202x64_dense_b8"), "mode": "tile", "tf": 8, "buffers": 2, "group": "E2", "why": "synthetic 202-band 64x64, 4 tiles"}])
