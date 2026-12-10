"""
Verilator + cocotb check of the board harness with one frozen m4g pack (rtl/bv_sim_top.sv; test: scripts/test_bv.py).
Sources are compiled from packs/<case>/ (frozen m4g RTL, sha256-checked again here) and rtl/ (harness).

  v3x py 11_Board_Validation/scripts/bv_sim.py --case hyrank_K2 [--tests ...]
-> sim/<case>/report.json, summary.json, dump.npz (RTL region contents: the expectation for the board read-back)
"""
import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from bv_common import BV, CASES, FROZEN_RTL, M4G_RTL, REVS, m4_rtl_files, pack_dir, sha  # noqa: E402
from cocotb_tools.runner import get_results, get_runner  # noqa: E402

ALL = ["stream", "auto_stream", "replay", "inject", "pattern", "restart", "reset", "loop_restart", "malformed", "rs"]
SYN = ["pattern", "restart", "reset", "loop_restart", "malformed"]


def run(case, tests, n_stream=2, n_keys=None, dump_regions=True, tag=None, extra=None, rev="m4g"):
    p = pack_dir(case)
    out = BV / "sim" / (tag or (case if rev == "m4g" else f"{case}_{rev}"))
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    t0 = time.time()
    for f in M4G_RTL:
        assert sha(p / "src" / f) == sha(REVS[rev] / f), f"{f} differs from {rev}"  # Gate E: packs hold m4g_r1
    srcs = m4_rtl_files(case, rev) + [p / "m4_pack.sv", BV / "rtl/bv_harness.sv", BV / "rtl/bv_sim_top.sv"]
    hashes = {os.path.relpath(s, BV.parent): sha(s) for s in srcs + [BV / "rtl/bv_wiring.svh", p / "bv_cfg.svh"]}
    cfg = {"case": case, "rev": rev, "tests": tests, "n_stream": n_stream, "report": str(out / "report.json"),
           "dump": str(out / "dump.npz"), "dump_regions": dump_regions}
    if n_keys:
        cfg["n_keys"] = n_keys
    cfg.update(extra or {})
    (out / "cfg.json").write_text(json.dumps(cfg, indent=1))
    runner = get_runner("verilator")
    runner.build(sources=srcs, includes=[p, BV / "rtl"], hdl_toplevel="bv_sim_top", build_dir=out / "build",
                 build_args=["-Wno-fatal", "-O3", "--x-assign", "unique", "--x-initial", "unique"]
                 + ["+define+BV_MON"] + (["+define+BV_TRACE"] if os.environ.get("BV_TRACE") else []), always=True,
                 log_file=out / "build.log")
    xml = runner.test(hdl_toplevel="bv_sim_top", test_module="test_bv", test_dir=out / "build",
                      extra_env={"BV_CFG": str(out / "cfg.json"), "PYTHONPATH": os.pathsep.join(sys.path)},
                      plusargs=["+verilator+rand+reset+2", "+verilator+seed+7"], log_file=out / "sim.log")
    _, failed = get_results(xml)
    rep = json.loads((out / "report.json").read_text()) if (out / "report.json").exists() else {}
    log = (out / "sim.log").read_text(errors="replace") if (out / "sim.log").exists() else ""
    mon = {"s_start_with_pending_word": log.count("MON pending"),
           "stale_word_accepted": log.count("MON pending handshake=1")}
    res = {"case": case, "rev": rev, "monitor": mon, "pass": failed == 0 and bool(rep.get("pass")), "n_checks": rep.get("n_checks"),
           "failed_checks": [c["name"] for c in rep.get("checks", []) if not c["ok"]], "tests": tests,
           "source_sha256": hashes, "seconds": round(time.time() - t0, 1),
           "x_init": "Verilator --x-initial unique, +verilator+rand+reset+2 (uninitialized state randomized)"}
    (out / "summary.json").write_text(json.dumps(res, indent=1))
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", required=True, choices=list(CASES))
    ap.add_argument("--tests", nargs="+", default=None)
    ap.add_argument("--n_stream", type=int, default=2)
    ap.add_argument("--tag", default=None, help="output directory sim/<tag> (default: the case)")
    ap.add_argument("--scan", default=None, help="restart_scan offsets: a:b:step[,a:b:step...]")
    ap.add_argument("--scan_source", default="PATTERN")
    ap.add_argument("--rev", default="m4g", choices=["m4g", "m4g_r1"])
    ap.add_argument("--rs", default=None, help="rs test: base:step:range:events[,...]")
    a = ap.parse_args()
    syn = CASES[a.case]["dataset"] is None
    tests = a.tests or (SYN if syn else ALL)
    extra = None
    if a.scan:
        offs = [o for part in a.scan.split(",") for o in range(*map(int, part.split(":")))]
        extra = {"scan_offsets": offs, "scan_source": a.scan_source, "scan_dump": True}
    if a.rs:
        extra = dict(extra or {}, rs_sets=[list(map(int, x.split(":"))) for x in a.rs.split(",")])
    r = run(a.case, tests, a.n_stream, n_keys=2 if syn else None, dump_regions=not syn, tag=a.tag, extra=extra, rev=a.rev)
    print(json.dumps({k: r[k] for k in ("case", "rev", "pass", "n_checks", "failed_checks", "monitor", "seconds")}))
    sys.exit(0 if r["pass"] else 1)
