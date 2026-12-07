"""
Complete DE23-Lite board build of one frozen m4g pack: rtl/bv_board_top.sv (IOPLL, Reset Release, JTAG-to-Avalon
master, bv_harness) + the pack (m4_pack.sv -> frozen m4g RTL), Quartus Prime Pro 26.3, device A3CZ135BB18AE7S.

Every source is copied into quartus/<case>/<tag>/src/ (ROM / table paths rewritten to that copy) and hashed; the m4g
files must equal 00_Freeze_M4G/rtl/m4g. Pins: the original project's rtl/harness/de23_lite_pins.qsf (read-only;
CLOCK_50 = PIN_A8, 3.3-V LVCMOS; LEDs PIN_B39 / PIN_B42, 1.2 V). Timing: strict method (03_RTL/quartus_timing.py)
for the core (PLL) clock, plus every clock's setup / hold / recovery / removal / minimum-pulse-width rows and the
unconstrained-path summary; sign-off = every slack >= 0 at the clocks the board actually runs. Resources: totals and
per top-level instance (accelerator m4_pack, harness, JTAG master, PLL, reset release).

  v3x py 11_Board_Validation/scripts/bv_build.py --case hyrank_K2 [--core_mhz 250] [--seed 1]
-> quartus/<case>/<core_mhz>MHz_s<seed>/{board.sof, build.json, reports}
"""
import argparse
import hashlib
import os
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from bv_common import BV, BV_SRC, CASES, FROZEN_RTL, M4G_RTL, V3, m4_rtl_files, pack_dir, sha  # noqa: E402

sys.path.insert(0, str(BV_SRC.parents[1] / "rtl"))  # release layout
from quartus_timing import TimingParseError, _table, fit_summary, parse_sta  # noqa: E402

DEVICE = "A3CZ135BB18AE7S"
QBIN = Path(os.environ["SS_QBIN"])  # release layout
ORIG_PINS = BV_SRC / "de23_lite_pins.qsf"  # release layout
IPS = {
    "jtag_master": ["--component-name=altera_jtag_avalon_master"],
    "rst_release": ["--component-name=altera_s10_user_rst_clkgate", "--component-parameter=outputType=Reset Interface"],
}


def ip_pll(core_mhz):
    return ["--component-name=altera_iopll", "--component-parameter=gui_reference_clock_frequency=50.0",
            "--component-parameter=gui_number_of_clocks=1",
            f"--component-parameter=gui_output_clock_frequency0={core_mhz}",
            "--component-parameter=gui_use_locked=true"]


def entity_table(fit_rpt):
    """Fitter 'Resource Utilization by Entity': the top row and its direct children"""
    lines = Path(fit_rpt).read_text(errors="replace").splitlines()
    title = next((t for t in ("Fitter Resource Utilization by Entity",) if any(t in ln for ln in lines)), None)
    if not title:
        return {}
    i = next(k for k, ln in enumerate(lines) if title in ln)
    while not lines[i].startswith("; Compilation Hierarchy Node"):
        i += 1
    header = [c.strip() for c in lines[i].strip().strip(";").split(";")]
    out = {}
    j = i + 2
    while j < len(lines) and lines[j].startswith(";"):
        cells = [c for c in lines[j].strip().strip(";").split(";")]
        name = cells[0]
        depth = (len(name) - len(name.lstrip(" "))) // 4
        node = name.strip()
        if depth <= 1:
            out[node] = {h: c.strip() for h, c in zip(header[1:], cells[1:])}
        j += 1
    return out


def all_clock_summaries(sta_rpt):
    lines = Path(sta_rpt).read_text(errors="replace").splitlines()
    res = {}
    for title, key in (("Setup Summary", "setup"), ("Hold Summary", "hold"), ("Recovery Summary", "recovery"),
                       ("Removal Summary", "removal"), ("Minimum Pulse Width Summary", "mpw")):
        rows, models = _table(lines, title)
        res[key] = [{"clock": r["Clock"], "slack_ns": float(r["Slack"]), "tns_ns": float(r["End Point TNS"]),
                     "failing": int(r["Failing End Points"]), "corner": r["Worst-Case Operating Conditions"]}
                    for r in rows]
        res[key + "_models"] = models
    clocks, _ = _table(lines, "Clocks")
    res["clocks"] = [{"name": r["Clock Name"], "period_ns": float(r["Period"]), "type": r.get("Type"),
                      "targets": r.get("Targets")} for r in clocks]
    fm, _ = _table(lines, "Fmax Summary")
    res["fmax"] = [{"clock": r["Clock Name"], "fmax": r["Fmax"], "restricted": r["Restricted Fmax"], "note": r["Note"]}
                   for r in fm]
    un, _ = _table(lines, "Unconstrained Paths Summary")
    res["unconstrained"] = {r["Property"]: [r["Setup"], r["Hold"]] for r in un}
    worst = [r["slack_ns"] for k in ("setup", "hold", "recovery", "removal", "mpw") for r in res[k]]
    res["all_slacks_nonnegative"] = all(s >= 0 for s in worst)
    res["worst_slack_ns"] = min(worst) if worst else None
    res["clocks_constrained"] = (res["unconstrained"].get("Illegal Clocks") == ["0", "0"]
                                 and res["unconstrained"].get("Unconstrained Clocks") == ["0", "0"])
    return res


def run(cmd, cwd, log):
    log.write(f"\n$ {' '.join(map(str, cmd))}\n")
    log.flush()
    return subprocess.run([str(c) for c in cmd], cwd=cwd, stdout=log, stderr=subprocess.STDOUT).returncode


REV_PREFIX = {"m4g": "m4gv2_", "m4g_r1": "r1_"}  # harness v2 builds; the original v1 builds are <mhz>MHz_s<seed>


def build(case, core_mhz=250.0, seed=1, threads=16, rev="m4g"):
    p = pack_dir(case)
    info = json.loads((p / "pack.json").read_text())
    tag = f"{REV_PREFIX[rev]}{core_mhz:g}MHz_s{seed}"
    d = BV / "quartus" / case / tag
    if d.exists():
        shutil.rmtree(d)
    src = d / "src"
    (src / "rom").mkdir(parents=True)
    (src / "pattern").mkdir()
    for f in M4G_RTL:
        assert sha(p / "src" / f) == sha(FROZEN_RTL / f), f"{f} differs from the m4g freeze"
    for f in m4_rtl_files(case, rev):
        shutil.copy(f, src / f.name)
    for f in (p / "rom").glob("*"):
        shutil.copy(f, src / "rom" / f.name)
    for f in (p / "pattern").glob("*"):
        shutil.copy(f, src / "pattern" / f.name)
    shutil.copy(p / "net_desc.svh", src / "net_desc.svh")
    (src / "m4_pack.sv").write_text((p / "m4_pack.sv").read_text().replace(str(p / "rom") + "/", str(src / "rom") + "/"))
    (src / "bv_cfg.svh").write_text((p / "bv_cfg.svh").read_text().replace(str(p / "pattern") + "/",
                                                                           str(src / "pattern") + "/"))
    for f in ("bv_harness.sv", "bv_wiring.svh", "bv_board_top.sv"):
        shutil.copy(BV_SRC / "rtl" / f, src / f)
    for f in ("m4_pack.sv", "bv_cfg.svh"):
        assert str(p) not in (src / f).read_text(), f"unrewritten path in {f}"
    pins = ORIG_PINS.read_text()
    sv = M4G_RTL + ["m4_pack.sv", "bv_harness.sv", "bv_board_top.sv"]
    log = open(d / "build.log", "w")
    t0 = time.time()
    ips = dict(IPS, core_pll=ip_pll(core_mhz))
    for ip, args in ips.items():
        rc = run([QBIN / "ip-deploy", *args, f"--output-name={ip}", "--family=Agilex 3", f"--part={DEVICE}"], d, log)
        assert rc == 0, f"ip-deploy {ip} failed (see {d / 'build.log'})"
    (d / "board.qpf").write_text('PROJECT_REVISION = "board"\n')
    (d / "board.sdc").write_text("\n".join([
        "create_clock -name CLOCK_50 -period 20.000 [get_ports CLOCK_50]",
        "if {[get_collection_size [get_clocks -nowarn altera_reserved_tck]] == 0} {",
        "  create_clock -name altera_reserved_tck -period 40.0 [get_ports -nowarn altera_reserved_tck]",
        "}",
        "# the JTAG TCK domain is crossed inside the JTAG-to-Avalon master IP (its own constraints)",
        "set_clock_groups -asynchronous -group [get_clocks -nowarn altera_reserved_tck] "
        "-group [remove_from_collection [all_clocks] [get_clocks -nowarn altera_reserved_tck]]",
        "# reset synchronizer: asynchronous assertion from ninit_done / !pll_locked, synchronous release",
        "set_false_path -to [get_registers {rst_sync[*]}]",
        "# LEDs are constant (held off)",
        "set_false_path -to [get_ports {LED[*]}]",
        "derive_clock_uncertainty",
    ]) + "\n")
    (d / "board.qsf").write_text("\n".join([
        'set_global_assignment -name FAMILY "Agilex 3"', f"set_global_assignment -name DEVICE {DEVICE}",
        "set_global_assignment -name TOP_LEVEL_ENTITY board_top",
        *[f"set_global_assignment -name SYSTEMVERILOG_FILE {src / f}" for f in sv],
        f"set_global_assignment -name SEARCH_PATH {src}",
        *[f"set_global_assignment -name IP_FILE {ip}.ip" for ip in ips],
        "set_global_assignment -name SDC_FILE board.sdc",
        f"set_global_assignment -name NUM_PARALLEL_PROCESSORS {threads}",
        f"set_global_assignment -name SEED {seed}",
        "", f"# ---- pins: original project rtl/harness/de23_lite_pins.qsf (sha256 {sha(ORIG_PINS)})", pins]) + "\n")
    shutil.copy(ORIG_PINS, src / "de23_lite_pins.qsf")  # provenance copy (the assignments are inlined above)
    hashes = {str(f.relative_to(d)): sha(f) for f in sorted(src.rglob("*")) if f.is_file()}
    hashes.update({f: sha(d / f) for f in ("board.qsf", "board.sdc")})
    rc = run([QBIN / "quartus_sh", "--flow", "compile", "board"], d, log)
    res = {"case": case, "tag": tag, "rev": rev, "harness": "v2", "core_mhz_target": core_mhz, "seed": seed, "device": DEVICE,
           "compile_ok": rc == 0, "compile_sec": round(time.time() - t0), "sources_sha256": hashes,
           "frozen_m4g_equal": all(hashes[f"src/{f}"] == sha(FROZEN_RTL / f) for f in M4G_RTL),
           "rev_rtl_equal": all(hashes[f"src/{f.name}"] == sha(f) for f in m4_rtl_files(case, rev)),
           "pins_file": str(ORIG_PINS), "pins_sha256": sha(ORIG_PINS), "build_id": info["build_id"],
           "words_per_frame": info["words_per_frame"], "ibuf_words": info["ibuf_words"]}
    flow = d / "board.flow.rpt"
    if flow.exists():
        m = re.search(r"Quartus Prime Version\s*;\s*([^;]+);", flow.read_text(errors="replace"))
        res["quartus_version"] = m.group(1).strip() if m else None
    if rc == 0:
        try:
            res["fit"] = fit_summary(d / "board.fit.summary")
        except TimingParseError as e:
            res["fit_error"] = str(e)
        res["entities"] = entity_table(d / "board.fit.rpt")
        summ = all_clock_summaries(d / "board.sta.rpt")
        res["timing_all_clocks"] = summ
        core = [c["name"] for c in summ["clocks"] if abs(c["period_ns"] - 1000.0 / core_mhz) < 0.01]
        res["core_clock"] = core[0] if len(core) == 1 else core
        try:
            t = parse_sta(d / "board.sta.rpt", res["core_clock"])
            res["core_timing"] = t
            res["restricted_fmax_mhz"] = t["restricted_fmax_mhz"]
            res["reportable_fmax_mhz"] = t["reportable_fmax_mhz"]
            res["timing_limit"] = t["limit"]
            res["core_signoff_at_target"] = t["signoff_at_constraint"]
        except (TimingParseError, KeyError) as e:
            res["core_timing_error"] = str(e)
        res["signoff_ok"] = bool(summ["all_slacks_nonnegative"] and summ["clocks_constrained"]
                                 and res.get("core_signoff_at_target", {}).get("ok")
                                 and res.get("restricted_fmax_mhz", 0) >= core_mhz)
        sof = d / "board.sof"
        if sof.exists():
            res["sof"] = str(sof)
            res["sof_sha256"] = sha(sof)
            res["sof_bytes"] = sof.stat().st_size
    (d / "build.json").write_text(json.dumps(res, indent=1, default=str))
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", required=True, choices=list(CASES))
    ap.add_argument("--core_mhz", type=float, default=250.0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--rev", default="m4g", choices=["m4g", "m4g_r1"])
    a = ap.parse_args()
    r = build(a.case, a.core_mhz, a.seed, a.threads, a.rev)
    print(json.dumps({k: r.get(k) for k in ("case", "tag", "compile_ok", "compile_sec", "fit", "restricted_fmax_mhz",
                                            "reportable_fmax_mhz", "timing_limit", "signoff_ok", "sof_sha256",
                                            "core_timing_error", "fit_error")}, default=str))
    sys.exit(0 if r.get("signoff_ok") else 1)
