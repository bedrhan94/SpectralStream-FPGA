"""
Exactness tests of tiled_ref (spectral grouping + full-network spatial tiling) against flow.quant.int_forward.

  v3x py 02_Software/test_tiled_ref.py [--quick]
Cases: frozen / CF1 integer exports (real trained models) and synthetic exports for the V3 scalability targets
(3x32x32 ... 202x128x128, incl. non-divisible channel counts). For each: tile sizes 8..64 (and the full image),
conv0 spectral group sizes 4..64 (and none). Every combination must give bit-identical logits and pooled sums.
-> V3/06_Results/tiled_ref_tests.json
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import torch

SATX = Path(os.environ["SATX_ROOT"])
V3 = Path(os.environ["SATX_V3_ROOT"])
CD = SATX / "10_Spectral_CoDesign"
sys.path.insert(0, str(Path(os.environ["SS_ROOT"]) / "spectral"))
from flow.quant import int_forward, load_export  # noqa: E402
from tiled_ref import tiled_forward, untiled_macs  # noqa: E402

REAL = {
    "cf1_E_13x64": CD / "06_Exports/EuroSAT_Multispectral/f24_Ls8.s16.s16.s16.f24.s16_stfsvd8_mse6b6_s5_w4a6_qat",
    "cf1_C_13x64": CD / "06_Exports/EuroSAT_Multispectral/f16_stfsvd8_mse6b6_s5_w6a6_hq0.80_qat",
    "cf1_A_13x64": CD / "06_Exports/EuroSAT_Multispectral/f16_stfsvd8_mse6b6_s5_w8a8",
    "frozen_E_13x64": SATX / "02_Software/integer_reference/exports/EuroSAT_Multispectral/f24_Ls8.s16.s16.s16.f24.s16_s0_w4a6_qat",
    "frozen_D_rgb_3x64": SATX / "02_Software/integer_reference/exports/EuroSAT_RGB/f24_spatial0.305_m8_s0_w4a6_qat",
}
SYN = {  # name: (C, H, filters, layers, stem, in_bits)
    "syn_3x32": (3, 32, 16, "", "dense", 8),
    "syn_13x128_fsvd8": (13, 128, 24, "s8.s16.s16.s16.f24.s16", "fsvd8", 6),
    "syn_202x32_pw8": (202, 32, 24, "s8.s16.s16.s16.f24.s16", "pw8", 8),
    "syn_202x64_fsvd16": (202, 64, 24, "s8.s16.s16.s16.f24.s16", "fsvd16", 8),
    "syn_37x64_dense": (37, 64, 16, "", "dense", 8),       # non-divisible channel count
    "syn_202x128_pw16": (202, 128, 24, "s8.s16.s16.s16.f24.s16", "pw16", 6),
}
TILES = [8, 16, 24, 32, 48, 64, None]
GROUPS = [None, 4, 8, 16, 24, 32, 48, 64]


def make_syn(name, c, h, f, layers, stem, bits):
    out = V3 / "06_Exports/synthetic" / name
    if not (out / "model.json").exists():
        cmd = [os.environ["SATX_PY"], str(Path(os.environ["SS_ROOT"]) / "scripts/make_synthetic_cd.py"), "--c", str(c), "--h", str(h),
               "--filters", str(f), "--stem", stem, "--in_bits", str(bits), "--out", str(out)] + \
              (["--layers", layers] if layers else [])
        subprocess.check_call(cmd, stdout=subprocess.DEVNULL)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--quick", action="store_true")
    a = p.parse_args()
    cases = dict(REAL)
    if not a.quick:
        for n, spec in SYN.items():
            cases[n] = make_syn(n, *spec)
    res, ok_all = {}, True
    for name, d in cases.items():
        q = load_export(d)
        z = torch.from_numpy(__import__("numpy").load(d / "vectors.npz")["input"])
        x = z[:2] if a.quick else z[:3]
        ref_tr = {}
        ref = int_forward(q, x, ref_tr)
        pooled_ref = ref_tr["pool.out"]
        H = x.shape[2]
        m0 = untiled_macs(q, x)
        rows = []
        for T in (TILES[:2] if a.quick else TILES):
            Tt = T or H
            if Tt > H:
                continue
            for G in (GROUPS[:3] if a.quick else GROUPS):
                if G and G > x.shape[1] and G != GROUPS[1]:
                    continue
                t0 = time.time()
                lg, pooled, st = tiled_forward(q, x, Tt, G)
                eq = bool(torch.equal(lg, ref) and torch.equal(pooled, pooled_ref))
                ok_all &= eq
                rows.append({"tile": Tt, "group": G, "exact": eq, "tiles": st["tiles"],
                             "mac_overhead": round(st["macs"] / (m0 * x.shape[0]) - 1, 4),
                             "acc_bits_max": st["acc_bits_max"], "peak_region_words": st["peak_words"],
                             "sec": round(time.time() - t0, 2)})
        res[name] = {"shape": list(x.shape[1:]), "images": x.shape[0], "untiled_macs": m0, "rows": rows,
                     "all_exact": all(r["exact"] for r in rows)}
        print(name, list(x.shape[1:]), "exact", res[name]["all_exact"], "combos", len(rows),
              "overhead@T8", next((r["mac_overhead"] for r in rows if r["tile"] == 8 and r["group"] is None), None),
              flush=True)
    out = {"status": "PASS" if ok_all else "FAIL", "cases": res}
    (V3 / "06_Results" / ("tiled_ref_tests_quick.json" if a.quick else "tiled_ref_tests.json")).write_text(
        json.dumps(out, indent=1))
    print("STATUS", out["status"])
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
