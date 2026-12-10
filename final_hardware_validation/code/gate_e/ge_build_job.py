"""
Gate E board build of one arm through the copied bv_build.py (harness v2, m4g_r1, IOPLL clock, strict sign-off,
NUM_PARALLEL_PROCESSORS 16 as every earlier board build). A completed compile is a result even when timing does not sign
off at the requested clock (exit 0, recorded in build.json); only a tool failure exits non-zero. An existing build
directory is never overwritten: it is renamed to <tag>.attempt<k> first (evidence of every attempt is kept).

  v3x py 20_Final_Hardware_Validation/gate_e/scripts/ge_build_job.py --case eurosat_cf1_E --core_mhz 250
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bv_build  # noqa: E402
from bv_common import BV  # noqa: E402


def keep_previous(case, core_mhz, seed):
    d = BV / "quartus" / case / f"r1_{core_mhz:g}MHz_s{seed}"
    if d.exists():
        k = 1
        while d.with_name(d.name + f".attempt{k}").exists():
            k += 1
        d.rename(d.with_name(d.name + f".attempt{k}"))
        print(f"previous build kept as {d.name}.attempt{k}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", required=True)
    ap.add_argument("--core_mhz", type=float, default=250.0)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    keep_previous(a.case, a.core_mhz, a.seed)
    r = bv_build.build(a.case, a.core_mhz, a.seed, threads=16, rev="m4g_r1")
    print(json.dumps({k: r.get(k) for k in ("case", "tag", "compile_ok", "compile_sec", "fit", "restricted_fmax_mhz",
                                            "reportable_fmax_mhz", "timing_limit", "signoff_ok", "sof_sha256",
                                            "quartus_version", "core_timing_error", "fit_error")}, default=str))
    sys.exit(0 if r.get("compile_ok") else 1)


if __name__ == "__main__":
    main()
