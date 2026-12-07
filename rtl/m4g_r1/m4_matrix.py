"""
M4 verification matrix: integrated streaming stem + tiled body + on-FPGA head (run_m4.py per case, exact against
flow.quant.int_forward: stem words, every body layer of every tile, final map, logits, class; restart; random input
gaps 0.2 and stem-writer stalls 0.2 unless noted).

Cases: real So2Sat S1 exports (every stem type of S1: dense 8-bit F / P8, dense 6-bit X', fsvd8 X; arms A (w8a8),
B, C (mixed precision), D, Et, E), CF1 E and frozen E (13 x 64 x 64), synthetic 3 / 37 / 202-band models at 32, 64 and
128 (dense, fsvd16, pw8 / pw16 = 1x1 stem), untiled (1 tile) and 4 / 9 / 16 tiles incl. non-divisible tiles, both stem
modes (tile-aware stream vs whole stem map), extreme (all-max) and random inputs, and a no-gap / no-stall run (clean
cycle counts).
  m4_matrix.py [-j 8] [--tag m4] [--only <substr>]
-> V3/03_RTL/m4/m4_matrix_<tag>.json, cases in V3/03_RTL/sim/m4/<tag>/
"""
import argparse
import hashlib
import json
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
V3 = Path(os.environ["SATX_V3_ROOT"])  # release layout: work tree
SATX = V3.parents[1]
PY = os.environ["SATX_PY"]
S1 = V3 / "06_Exports/So2Sat_LCZ42"
SY = V3 / "06_Exports/synthetic"
CF = SATX / "10_Spectral_CoDesign/06_Exports/EuroSAT_Multispectral"
FZ = SATX / "02_Software/integer_reference/exports/EuroSAT_Multispectral"
T, F = "tile", "full"
# (export, tf, mode, pattern, gap/stall)
CASES = [
    (S1 / "s1_F_f16_s0_w4a6_qat", 8, F, "export", 0.2), (S1 / "s1_F_f16_s0_w4a6_qat", 4, T, "export", 0.2),
    (S1 / "s1_F_f16_s0_w4a6_qat", 4, F, "export", 0.2), (S1 / "s1_F_f16_s0_w4a6_qat", 3, T, "export", 0.2),
    (S1 / "s1_F_f16_s0_w4a6_qat", 8, F, "export", 0.0), (S1 / "s1_F_f16_s0_w4a6_qat", 4, T, "export", 0.0),
    (S1 / "s1_F_f16_s0_w4a6_qat", 4, T, "allmax", 0.2),
    (S1 / "s1_F_f16_s0_w8a8", 8, F, "export", 0.2), (S1 / "s1_F_f16_s0_w6a6_hq0.80_qat", 3, T, "export", 0.2),
    (S1 / "s1_F_f24u_s0_w4a6_qat", 8, F, "export", 0.2), (S1 / "s1_F_f24t_s0_w4a6_qat", 4, T, "export", 0.2),
    (S1 / "s1_P8_f16_s0_w4a6_qat", 8, F, "export", 0.2), (S1 / "s1_P8_f24e_s0_w4a6_qat", 4, T, "export", 0.2),
    (S1 / "s1_Xp_f24u_s0_w4a6_qat", 3, T, "export", 0.2), (S1 / "s1_Xp_f16_s0_w4a6_qat", 8, F, "export", 0.0),
    (S1 / "s1_X_f24e_s0_w4a6_qat", 8, F, "export", 0.2), (S1 / "s1_X_f24e_s0_w4a6_qat", 4, T, "export", 0.2),
    (S1 / "s1_X_f24e_s0_w4a6_qat", 4, F, "export", 0.2), (S1 / "s1_X_f24e_s0_w4a6_qat", 3, T, "export", 0.2),
    (S1 / "s1_X_f24e_s0_w4a6_qat", 4, T, "random", 0.2), (S1 / "s1_X_f16_s0_w6a6_hq0.80_qat", 8, F, "export", 0.2),
    (CF / "f24_Ls8.s16.s16.s16.f24.s16_stfsvd8_mse6b6_s5_w4a6_qat", 16, F, "export", 0.2),
    (CF / "f24_Ls8.s16.s16.s16.f24.s16_stfsvd8_mse6b6_s5_w4a6_qat", 8, T, "export", 0.2),
    (CF / "f24_Ls8.s16.s16.s16.f24.s16_stfsvd8_mse6b6_s5_w4a6_qat", 8, F, "export", 0.0),
    (CF / "f24_Ls8.s16.s16.s16.f24.s16_stfsvd8_mse6b6_s5_w4a6_qat", 5, T, "export", 0.2),
    (FZ / "f24_Ls8.s16.s16.s16.f24.s16_s0_w4a6_qat", 16, F, "export", 0.2),
    (FZ / "f24_Ls8.s16.s16.s16.f24.s16_s0_w4a6_qat", 8, T, "export", 0.2),
    (SY / "syn_3x32", 8, F, "export", 0.2), (SY / "syn_3x32", 3, T, "allmax", 0.2),
    (SY / "syn_37x64_dense", 8, T, "export", 0.2), (SY / "syn_37x64_dense", 5, T, "export", 0.2),
    (SY / "syn_37x64_dense", 16, F, "allmax", 0.2),
    (SY / "syn_202x32_pw8", 8, F, "export", 0.2), (SY / "syn_202x32_pw8", 4, T, "export", 0.2),
    (SY / "syn_202x64_fsvd16", 16, F, "export", 0.2), (SY / "syn_202x64_fsvd16", 8, T, "export", 0.2),
    (SY / "syn_202x64_fsvd16", 8, F, "export", 0.2), (SY / "syn_202x64_fsvd16", 6, T, "export", 0.2),
    (SY / "syn_202x64_fsvd16", 8, T, "allmax", 0.2),
    (SY / "syn_13x128_fsvd8", 16, T, "export", 0.2), (SY / "syn_13x128_fsvd8", 16, F, "export", 0.2),
    (SY / "syn_13x128_fsvd8", 12, T, "export", 0.2),
    (SY / "syn_202x128_pw16", 16, T, "export", 0.2), (SY / "syn_202x128_pw16", 16, F, "export", 0.2),
    (SY / "syn_202x128_pw16", 8, T, "export", 0.2),
]


def run(args):
    exp, tf, mode, pattern, gs, tag = args
    t0 = time.time()
    name = f"{exp.name}_{mode}_tf{tf}" + (f"_{pattern}" if pattern != "export" else "") + ("_clean" if gs == 0 else "")
    log = V3 / "03_RTL/sim/m4" / tag / f"{name}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    stag = tag + ("_clean" if gs == 0 else "")
    with open(log, "w") as fh:
        rc = subprocess.call([PY, str(HERE / "run_m4.py"), "--export", str(exp), "--tf", str(tf), "--stem_mode", mode,
                              "--n", "2", "--gap", str(gs), "--stall", str(gs), "--tag", stag, "--pattern", pattern],
                             stdout=fh, stderr=subprocess.STDOUT, cwd=HERE)
    d = V3 / "03_RTL/sim/m4" / stag / (f"{exp.name}_{mode}_tf{tf}" + (f"_{pattern}" if pattern != "export" else ""))
    s = json.loads((d / "summary.json").read_text()) if (d / "summary.json").exists() else {"pass": False}
    return {"case": name, "rc": rc, "seconds": round(time.time() - t0), **s}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-j", type=int, default=8)
    ap.add_argument("--tag", default="m4")
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    jobs = [(e, tf, m, p, g, a.tag) for e, tf, m, p, g in CASES if a.only in e.name]
    rows = []
    with ThreadPoolExecutor(a.j) as ex:
        for r in ex.map(run, jobs):
            rows.append(r)
            print(json.dumps({k: r.get(k) for k in ("case", "pass", "cycles", "n_tiles", "seconds")}), flush=True)
    rtl = {f: hashlib.sha256((HERE / f).read_bytes()).hexdigest() for f in
           ("stream_conv_v4.sv", "net_core_m4.sv", "m4_head.sv", "m4_top.sv", "m4_tb.sv")}
    out = HERE / f"m4_matrix_{a.tag}.json"
    out.write_text(json.dumps({"status": f"{sum(r.get('pass', False) for r in rows)} / {len(rows)} pass",
                               "rtl_sha256": rtl, "cases": rows}, indent=1))
    print(out, sum(r.get("pass", False) for r in rows), "/", len(rows))


if __name__ == "__main__":
    main()
