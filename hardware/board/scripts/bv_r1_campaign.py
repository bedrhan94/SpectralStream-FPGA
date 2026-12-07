"""
Board revalidation of m4g_r1 (harness v2), plus the m4g "before" reference on the same harness (HyRANK K2).
For each configuration, once its board build has signed off: program (volatile JTAG), then the experiments below,
each one System Console session through bv_board.py. The targeted offsets for rs_known are the harness offsets that
corrupt frames with the ORIGINAL m4g in simulation (sim/rsw_<case>_m4g/report.json).

  v3x py 11_Board_Validation/scripts/bv_r1_campaign.py [--cases ...]
-> results_r1/board/<case>/*.json (m4g_r1), results_r1/board_m4gv2/hyrank_K2/*.json (m4g, harness v2),
   results_r1/logs/campaign.log
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from bv_common import BV, CASES  # noqa: E402

LOG = BV / "results_r1/logs/campaign.log"
PLAN = [("hyrank_K2", "m4g_r1", "r1_250MHz_s1"), ("hyrank_K2", "m4g", "m4gv2_250MHz_s1"),
        ("hyrank_K5", "m4g_r1", "r1_250MHz_s1"), ("hyrank_K6", "m4g_r1", "r1_250MHz_s1"),
        ("hyrank_K1", "m4g_r1", "r1_250MHz_s1"), ("so2sat_F", "m4g_r1", "r1_250MHz_s1"),
        ("eurosat_cf1", "m4g_r1", "r1_250MHz_s1"), ("syn202", "m4g_r1", "r1_225MHz_s1")]
SWEEP_N = {"hyrank_K2": 4562, "hyrank_K5": 4562, "hyrank_K6": 4562, "hyrank_K1": 4562, "so2sat_F": 5000,
           "eurosat_cf1": 5000, "syn202": 2}


def log(msg):
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG, "a") as f:
        f.write(f"{time.strftime('%H:%M:%S')} {msg}\n")


def failing_offsets(case, k=6, wait_s=3600):
    d = BV / "sim" / f"rsw_{case}_m4g"
    if CASES[case]["dataset"] is None:
        return []  # no simulation window for the 202 x 128^2 case (24 M cycles per frame)
    t0 = time.time()
    while not (d / "summary.json").exists() and time.time() - t0 < wait_s:  # the regression may still be running
        time.sleep(20)
    rep = d / "report.json"
    if not rep.exists():
        log(f"{case}: no simulation window report, rs_known skipped")
        return []
    r = json.loads(rep.read_text())
    offs = sorted({b["offset"] for c in r["checks"] if c["name"].startswith("rs_set") for b in c.get("bad", [])})
    return offs[:k]


def wait_build(case, tag, timeout_s=4 * 3600):
    t0 = time.time()
    bj = BV / "quartus" / case / tag / "build.json"
    while time.time() - t0 < timeout_s:
        if bj.exists():
            b = json.loads(bj.read_text())
            if b.get("compile_ok") is not None and ("sof_sha256" in b or not b.get("compile_ok") or "signoff_ok" in b):
                return b
        time.sleep(20)
    return None


def run(case, rev, tag, args):
    cmd = [os.environ["SATX_PY"],  # release layout
           str(HERE / "bv_board.py"), *args, "--case", case, "--tag", tag, "--rev", rev]
    t0 = time.time()
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=36000)
    log(f"{case} {rev} {args[0]} rc={r.returncode} {time.time() - t0:.0f}s {r.stdout.strip()[-300:]}")
    return r.returncode


def suite(case, rev, tag):
    b = wait_build(case, tag)
    if not b or not b.get("signoff_ok"):
        log(f"{case} {rev} {tag}: build missing or NOT signed off ({b and b.get('restricted_fmax_mhz')}); skipped")
        return
    if run(case, rev, tag, ["program"]):
        log(f"{case} {rev}: programming failed, stop this case")
        return
    syn = CASES[case]["dataset"] is None
    offs = failing_offsets(case)
    if rev == "m4g":  # the before-reference on harness v2: targeted failing offsets and a uniform sweep only
        run(case, rev, tag, ["link"])
        if offs:
            run(case, rev, tag, ["rs_known", "--offsets", ",".join(map(str, offs)), "--reps", "50"])
        run(case, rev, tag, ["rs_sweep", "--n", "10000"])
        return
    run(case, rev, tag, ["link"])
    if not syn:
        run(case, rev, tag, ["replay"])
    run(case, rev, tag, ["e2e", "--n", "2" if syn else "100"])
    run(case, rev, tag, ["sweep", "--n", str(SWEEP_N[case])])
    run(case, rev, tag, ["sustain", "--seconds", "30"])
    if offs:
        run(case, rev, tag, ["rs_known", "--offsets", ",".join(map(str, offs)), "--reps", "50"])
    run(case, rev, tag, ["rs_sweep", "--n", "1000" if syn else "10000"])
    if syn:
        run(case, rev, tag, ["rdiag", "--kind", "start", "--n", "100", "--batch", "10", "--delay_ms", "115"])
        run(case, rev, tag, ["rdiag", "--kind", "reset", "--n", "30", "--batch", "10", "--delay_ms", "115"])
    else:
        run(case, rev, tag, ["restart", "--n", "200"])
        run(case, rev, tag, ["rdiag", "--kind", "start", "--n", "1000", "--batch", "50"])
        run(case, rev, tag, ["rdiag", "--kind", "reset", "--n", "200"])
    run(case, rev, tag, ["faults"])
    run(case, rev, tag, ["pattern"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", nargs="*", default=None)
    a = ap.parse_args()
    log("campaign start")
    for case, rev, tag in PLAN:
        if a.cases and case not in a.cases:
            continue
        suite(case, rev, tag)
    log("campaign done")


if __name__ == "__main__":
    main()
