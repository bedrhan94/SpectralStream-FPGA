"""
R4 COPY of 03_RTL/m4g_r1/quartus_m4.py (make_r4_tools.py): outputs under 18_; flow unchanged.

Quartus Prime Pro 26.3 core-only compile of an M4 pack (m4_pack -> m4_top: stream_conv_v4 + net_core_m4 + m4_head) on
the board's device A3CZ135BB18AE7S: 2.5 ns constraint, every port but clk a virtual pin, fitter seeds, strict timing
parser (03_RTL/quartus_timing.py: reportable clock = min(Restricted Fmax, setup-slack Fmax, recovery-slack Fmax), with
hold / removal / clock checks), quartus_pow at the SDC clock (12.5 % toggle) scaled to the reportable clock.
Immutable sources: the pack's RTL snapshot (src/*.sv, as simulated) and generated files are copied into the project and
m4_pack.sv's ROM paths are rewritten to that copy; every file's sha256 is recorded. A pack must have passed its RTL
check (summary.json) before it is compiled. A failed fit is recorded as a row with the error (and the fitter's resource
message when it reports one).

  quartus_m4.py --pack <V3/03_RTL/sim/m4/<tag>/<case>> --qtag <name> [--seeds 1 2 3] [--jobs 3] [--threads 4]
-> V3/06_Results/raw/quartus_m4.json, projects V3/03_RTL/quartus/m4/<qtag>/<case>/seed<k>/
"""
import argparse
import fcntl
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(os.environ["SATX_V3_ROOT"]) / "03_RTL" / "m4g_r1"
V3 = HERE.parents[1]
BIN = V3 / "18_R4_Final_Scientific_Validation/code/qbin/quartus/bin"  # Amendment 1: R4 wrapper copy (allowed directory 18_/quartus)
sys.path.insert(0, str(HERE.parent))
from quartus_timing import TimingParseError, fit_summary, parse_sta  # noqa: E402

DEVICE = "A3CZ135BB18AE7S"
R4 = V3 / "18_R4_Final_Scientific_Validation"
DEST = R4 / "results/quartus_r4.json"
RTL = ["stream_conv_v4.sv", "net_core_m4.sv", "m4_head.sv", "m4_top.sv"]
PORTS = ["rst_n", "start_frame", "in_valid", "in_ready", "in_data[*]", "dbg_stall", "busy", "done", "cls[*]",
         "logit_idx[*]", "logit_data[*]", "cyc_*", "in_words[*]", "in_stall[*]", "stem_words[*]", "ext_conflict",
         "host_rreg[*]", "host_raddr[*]", "host_rdata[*]"]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def snapshot(pack, d):
    src = d / "src"
    if src.exists():
        shutil.rmtree(src)
    src.mkdir(parents=True)
    files = [pack / "src" / f for f in RTL] + [pack / "m4_pack.sv", pack / "net_desc.svh"] + sorted(pack.glob("*.hex"))
    for f in files:
        shutil.copy(f, src / f.name)
    top = (src / "m4_pack.sv").read_text()
    top = top.replace(str(pack) + "/", str(src) + "/")
    assert str(pack) + "/" not in top, "unrewritten path"
    (src / "m4_pack.sv").write_text(top)
    return src, {f.name: sha(src / f.name) for f in files}


def power(d):
    r = subprocess.run([str(BIN / "quartus_pow"), "layer", "--default_toggle_rate=12.50%",
                        "--default_input_io_toggle_rate=12.5%"], cwd=d, capture_output=True, text=True)
    s = d / "layer.pow.summary"
    if r.returncode or not s.exists():
        return {}
    t = s.read_text()
    get = lambda k: (m := re.search(rf"^{re.escape(k)}\s*:\s*(-?[\d.]+)\s*W", t, re.M)) and float(m.group(1))  # noqa: E731
    return {"dynamic_w": get("Total Dynamic Power Dissipation"), "total_w": get("Total On-Chip Power Dissipation")}


def compile_one(pack, qtag, seed, period, threads):
    d = R4 / "quartus" / qtag / pack.name / f"seed{seed}"
    d.mkdir(parents=True, exist_ok=True)
    src, hashes = snapshot(pack, d)
    summ = json.loads((pack / "summary.json").read_text())
    (d / "layer.qpf").write_text('PROJECT_REVISION = "layer"\n')
    (d / "layer.sdc").write_text(f"create_clock -name clk -period {period} [get_ports clk]\n")
    (d / "layer.qsf").write_text("\n".join([
        'set_global_assignment -name FAMILY "Agilex 3"', f"set_global_assignment -name DEVICE {DEVICE}",
        "set_global_assignment -name TOP_LEVEL_ENTITY m4_pack",
        *[f"set_global_assignment -name SYSTEMVERILOG_FILE {src / f}" for f in RTL + ["m4_pack.sv"]],
        f"set_global_assignment -name SEARCH_PATH {src}", "set_global_assignment -name SDC_FILE layer.sdc",
        f"set_global_assignment -name NUM_PARALLEL_PROCESSORS {threads}", f"set_global_assignment -name SEED {seed}",
        *[f"set_instance_assignment -name VIRTUAL_PIN ON -to {p}" for p in PORTS]]) + "\n")
    t0 = time.time()
    base = {"case": pack.name, "qtag": qtag, "seed": seed, "src_sha256": hashes, "qsf_sha256": sha(d / "layer.qsf"),
            "export": summ["export"], "stem_mode": summ["stem_mode"], "tf": summ["tf"], "n_tiles": summ["n_tiles"],
            "stem": summ["stem"], "KS": summ["KS"], "input_shape": summ["input_shape"], "sim_pass": summ["pass"],
            "cycles": min(summ["cycles"]) if summ.get("cycles") else None}
    with open(d / "compile.log", "w") as log:
        for tool in ("quartus_syn", "quartus_fit", "quartus_sta"):
            r = subprocess.run([str(BIN / tool), "layer"], cwd=d, stdout=log, stderr=subprocess.STDOUT)
            if r.returncode:
                msg = ""
                fr = d / "layer.fit.rpt"
                if tool == "quartus_fit" and fr.exists():
                    m = re.findall(r"Error \(\d+\): ([^\n]*(?:RAM|M20K|resources|fit)[^\n]*)", fr.read_text(errors="replace"))
                    msg = "; ".join(m[:3])
                return {**base, "error": f"{tool} failed", "error_detail": msg, "compile_sec": round(time.time() - t0)}
    try:
        t = parse_sta(d / "layer.sta.rpt", "clk")
        res = fit_summary(d / "layer.fit.summary")
    except TimingParseError as e:
        return {**base, "error": f"timing/fit report rejected: {e}"}
    pw = power(d)
    f_rep, f_sdc = t["reportable_fmax_mhz"], 1000.0 / period
    out = {**base, **{k: res[k] for k in ("alms", "registers", "dsps", "m20ks", "block_mem_bits")}, "period_ns": period,
           "fmax_setup_mhz": t["setup_only_fmax_mhz"], "restricted_fmax_mhz": t["restricted_fmax_mhz"],
           "reportable_fmax_mhz": f_rep, "timing_limit": t["limit"], "signoff_ok": t["signoff_at_reportable"]["ok"],
           "timing": t, "dynamic_w_at_sdc_clock": pw.get("dynamic_w"), "total_w_at_sdc_clock": pw.get("total_w"),
           "compile_sec": round(time.time() - t0)}
    if out["cycles"]:
        out["latency_us_at_reportable"] = out["cycles"] / f_rep
        out["latency_us_at_250"] = out["cycles"] / 250.0
    if pw.get("dynamic_w") is not None and out["cycles"]:
        stat = pw["total_w"] - pw["dynamic_w"]
        out |= {"static_w": stat, "energy_dyn_uj": pw["dynamic_w"] * out["cycles"] / f_sdc,
                "energy_total_uj_at_reportable": pw["dynamic_w"] * out["cycles"] / f_sdc + stat * out["cycles"] / f_rep}
    return out


def drop_qdb(d):
    """C: space (2026-11-30, C: below the 60 GB threshold): remove the compiled database of a finished compile from the
    C: mirror the Windows Quartus wrapper compiles in. The reports stay in the WSL project directory."""
    q = Path("/mnt/c" + str(d)) / "qdb"
    if q.exists():
        shutil.rmtree(q, ignore_errors=True)
        return True
    return False


def merge(r):
    DEST.parent.mkdir(parents=True, exist_ok=True)
    with open(str(DEST) + ".lock", "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        rows = json.loads(DEST.read_text()) if DEST.exists() else []
        rows = [x for x in rows if (x["qtag"], x["case"], x["seed"]) != (r["qtag"], r["case"], r["seed"])] + [r]
        tmp = DEST.with_suffix(".tmp")
        tmp.write_text(json.dumps(rows, indent=1))
        tmp.replace(DEST)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pack", required=True)
    p.add_argument("--qtag", required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    p.add_argument("--jobs", type=int, default=3)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--period", type=float, default=2.5)
    p.add_argument("--keep_qdb", type=int, nargs="*", default=[1], help="seeds whose C: database is kept (probes)")
    a = p.parse_args()
    pack = Path(a.pack).resolve()
    assert json.loads((pack / "summary.json").read_text())["pass"], "pack did not pass its RTL check"
    with ThreadPoolExecutor(a.jobs) as ex:
        for r in ex.map(lambda s: compile_one(pack, a.qtag, s, a.period, a.threads), a.seeds):
            if r["seed"] not in a.keep_qdb:
                r["qdb_dropped"] = drop_qdb(R4 / "quartus" / a.qtag / pack.name / f"seed{r['seed']}")
            merge(r)
            print(json.dumps({k: r.get(k) for k in ("case", "seed", "alms", "registers", "dsps", "m20ks",
                                                    "restricted_fmax_mhz", "reportable_fmax_mhz", "timing_limit",
                                                    "signoff_ok", "error", "error_detail", "compile_sec")}), flush=True)


if __name__ == "__main__":
    main()
