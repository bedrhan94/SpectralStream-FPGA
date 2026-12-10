"""
Gate E analysis: GATE_E_PHYSICAL_RESULTS.csv, GATE_E_CORRECTNESS_REPORT.json, GATE_E_TIMING_AND_RESOURCES.csv
(top level of 20_Final_Hardware_Validation) and gate_e/results_r1/GATE_E_ANALYSIS.json, from the raw board result files
(results_r1/board/<case>/*.json), the builds (quartus/<case>/<tag>/build.json), the clock decision, the frozen
expectations and the raw-report frequency check. Measured values are reported as measured; predictions are labelled.

  v3x py 20_Final_Hardware_Validation/gate_e/scripts/ge_analyze.py
"""
import csv
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bv_common import BV, ORDER  # noqa: E402

H = BV.parent
RB = BV / "results_r1/board"
E, D = ORDER
EXP = json.loads((BV / "GATE_E_EXPECTATIONS.json").read_text())
DEC = json.loads((BV / "results_r1/CLOCK_DECISION.json").read_text())
FMX = json.loads((BV / "results_r1/FMAX_VERIFICATION.json").read_text())
TAG = DEC.get("tag")
F = DEC.get("common_clock_mhz")


def rj(case, exp):
    p = RB / case / f"{exp}.json"
    return json.loads(p.read_text()) if p.exists() else None


def num(s):
    m = re.match(r"\s*([\d.]+)", str(s))
    return float(m.group(1)) if m else None


def build(case, tag):
    p = BV / "quartus" / case / tag / "build.json"
    return json.loads(p.read_text()) if p.exists() else None


def single(vals):
    return vals[0] if vals and len(set(vals)) == 1 else (vals or None)


def arm_metrics(case):
    m = {}
    link, full8, rep = rj(case, "link"), rj(case, "full8"), rj(case, "replay")
    sus, sus8, rs8, rss = rj(case, "sustain"), rj(case, "sustain8"), rj(case, "rs8"), rj(case, "rs_sweep")
    e2e, inj, pat, flt, rst = rj(case, "e2e8"), rj(case, "inject8"), rj(case, "pattern"), rj(case, "faults"), rj(case, "restart")
    if link and link.get("clock"):
        m["clock_measured_mhz"] = link["clock"]["f_mhz"]
        m["clock_measured_uncertainty_mhz"] = link["clock"]["uncertainty_mhz"]
    m["idle_start_cycles_full8"] = single(full8["cyc_frame_values"]) if full8 else None
    m["idle_start_cycles_replay"] = single(rep["cyc_frame"]) if rep else None
    m["idle_start_cycles_pattern"] = single(sorted({f["cyc_frame"] for f in pat["frames"]})) if pat else None
    cyc = m["idle_start_cycles_full8"] if isinstance(m["idle_start_cycles_full8"], int) else None
    m["idle_start_cycles"] = cyc
    if cyc and F:
        m["compute_latency_ms_at_common_clock"] = cyc / (F * 1e3)
    if cyc and m.get("clock_measured_mhz"):
        m["compute_latency_ms_at_measured_clock"] = cyc / (m["clock_measured_mhz"] * 1e3)
    if full8:
        st = full8.get("counters_first_frame") or {}
        m.update({f"first_frame_{k}": v for k, v in st.items()})
    if sus:
        for lp in sus["loops"]:
            k = lp["source"].lower()
            m[f"sustained_{k}_frames_per_s"] = lp["frames_per_s"]
            m[f"sustained_{k}_cycles_per_frame_incl_capture"] = lp["cycles_per_frame_incl_capture"]
            m[f"sustained_{k}_frames"] = lp["frames_done"]
            m[f"sustained_{k}_clock_mhz"] = lp["clock_mhz_measured"]
    if sus8:
        s = sus8["sustained_fpga_cycles_per_frame"]
        m["sustain8_cycles_per_frame_mean_incl_start_capture"] = s["mean"] if s else None
        m["sustain8_cycles_per_frame_max_incl_start_capture"] = s["max"] if s else None
        m["sustain8_per_frame_cyc_frame_values"] = list(sus8["per_frame_cyc_frame_hist"].keys())
        m["sustain8_frames"] = sus8["frames_checked"]
    if rs8:
        m["post_restart_cyc_frame_mean_rs8"] = rs8["post_restart_cyc_frame"]["mean"]
        m["post_restart_cyc_frame_max_rs8"] = rs8["post_restart_cyc_frame_max"]
        m["post_restart_cyc_frame_min_rs8"] = rs8["post_restart_cyc_frame"]["min"]
    if rss:
        m["rs_sweep_distinct_post_restart_cycles"] = rss.get("n_distinct_cyc")
        m["rs_sweep_clean_cyc_frame"] = rss.get("clean_cyc_frame")
    if e2e:
        for k in ("end_to_end_us", "input_write_us", "wait_done_us", "result_read_us", "input_write_MBps"):
            if e2e.get(k):
                m[f"host_{k}_median"] = e2e[k]["median"]
                m[f"host_{k}_p95"] = e2e[k]["p95"]
    if inj:
        for k, v in inj["per_setting"].items():
            m[f"inject_{k}_cyc_frame_mean"] = v["cyc_frame"]["mean"] if v["cyc_frame"] else None
    return m


def correctness(case):
    out, tot = {}, {"full_logit_frames": 0, "crc_class_frames": 0, "sustained_frames": 0, "controlled_restarts": 0,
                    "host_timed_restart_events": 0, "injected_frames": 0, "mismatches": 0}
    for exp in ("link", "replay", "full8", "e2e8", "sustain8", "sustain", "rs8", "rs_sweep", "restart", "inject8",
                "faults", "pattern"):
        r = rj(case, exp)
        if r is None:
            out[exp] = {"present": False}
            continue
        e = {"present": True, "pass": r.get("pass_region3_masked", r.get("pass")) if exp == "replay" else r.get("pass")}
        if exp == "link":
            e.update(pass_=r.get("id_ok") and r.get("build_id_ok") and r.get("scratch_ok"), id=r.get("id"),
                     build_id_ok=r.get("build_id_ok"))
            e["pass"] = e.pop("pass_")
        elif exp == "replay":
            n_full = len(r.get("full_logits_checked", [])) + len(r.get("patches", []))
            e.update(frames=r.get("frames"), full_logit_frames=n_full, region3_mask=r.get("region3_mask_check"),
                     errors_end=r.get("errors_end"))
            tot["full_logit_frames"] += n_full
            tot["crc_class_frames"] += r.get("frames", 0)
        elif exp == "full8":
            e.update(frames=r["frames"], mismatches=r["full_logit_mismatches"], distinct_inputs=r["distinct_inputs"])
            tot["full_logit_frames"] += r["frames"]
            tot["mismatches"] += r["full_logit_mismatches"]
        elif exp == "e2e8":
            e.update(frames=r["frames"], mismatches=len(r["mismatching"]))
            tot["full_logit_frames"] += r["frames"]
            tot["mismatches"] += len(r["mismatching"])
        elif exp == "sustain8":
            e.update(frames=r["frames_checked"], mismatches=r["frame_mismatches"], conflict_bits=r["conflict_bits"])
            tot["sustained_frames"] += r["frames_checked"]
            tot["crc_class_frames"] += r["frames_checked"]
            tot["mismatches"] += r["frame_mismatches"]
        elif exp == "sustain":
            n = sum(lp["frames_done"] for lp in r["loops"])
            e.update(frames=n, loop_mismatch=[lp["loop_mismatch"] for lp in r["loops"]],
                     note="free-running CONT loops (PATTERN key 1, REPLAY input 0): first frame checked against the "
                          "host reference, every later frame on chip against the first (LOOP_MISMATCH)")
            tot["sustained_frames"] += n
        elif exp == "rs8":
            e.update(events=r["events"], interrupted=r["interrupted"], mismatches=r["full_logit_mismatches"])
            tot["controlled_restarts"] += r["events"]
            tot["full_logit_frames"] += r["events"]
            tot["mismatches"] += r["full_logit_mismatches"]
        elif exp == "rs_sweep":
            e.update(events=r.get("events_recorded"), mismatches=r.get("mismatching_events"),
                     interrupted=r.get("interrupted_m4_frames"), missed=r.get("restarts_missed"))
            tot["controlled_restarts"] += r.get("events_recorded") or 0
            tot["crc_class_frames"] += r.get("events_recorded") or 0
            tot["mismatches"] += r.get("mismatching_events") or 0
        elif exp == "restart":
            e.update(loops=[{k: lp[k] for k in ("source", "host_starts", "host_resets", "frames_done", "restarts_counted",
                                                 "loop_mismatch")} for lp in r["loops"]])
            tot["host_timed_restart_events"] += sum(lp["host_starts"] + lp["host_resets"] for lp in r["loops"])
        elif exp == "inject8":
            e.update(frames=r["frames"], mismatches=r["full_logit_mismatches"])
            tot["injected_frames"] += r["frames"]
            tot["full_logit_frames"] += r["frames"]
            tot["mismatches"] += r["full_logit_mismatches"]
        elif exp == "faults":
            e.update(checks={k: (v if isinstance(v, bool) else v.get("ok")) for k, v in r["checks"].items()},
                     gap_stall_frames=r["checks"].get("gap_stall_injection", {}).get("frames"))
            g = r["checks"].get("gap_stall_injection", {}).get("frames") or 0
            tot["injected_frames"] += g
            tot["full_logit_frames"] += g
        elif exp == "pattern":
            e.update(frames=len(r["frames"]), stem_region=r.get("stem_region_vs_int_forward"))
            tot["full_logit_frames"] += len(r["frames"])
        out[exp] = e
    s = rj(case, "suite_summary") or json.loads((RB / case / "suite_summary.json").read_text()) \
        if (RB / case / "suite_summary.json").exists() else None
    return out, tot, s


def resources_rows(case):
    rows = []
    for mhz in ("250", "225"):
        b = build(case, f"r1_{mhz}MHz_s1")
        if not b:
            continue
        t = b.get("timing_all_clocks", {})
        core = b.get("core_clock")

        def slack(kind):
            v = [r["slack_ns"] for r in t.get(kind, []) if r["clock"] == core]
            return min(v) if v else None
        base = {"arm": case, "build_tag": b["tag"], "requested_clock_mhz": b["core_mhz_target"], "seed": b["seed"],
                "restricted_fmax_mhz": b.get("restricted_fmax_mhz"), "reportable_fmax_mhz": b.get("reportable_fmax_mhz"),
                "timing_limit": b.get("timing_limit"), "setup_slack_ns": slack("setup"), "hold_slack_ns": slack("hold"),
                "recovery_slack_ns": slack("recovery"), "removal_slack_ns": slack("removal"), "mpw_slack_ns": slack("mpw"),
                "worst_slack_all_clocks_ns": t.get("worst_slack_ns"), "signoff_ok": b.get("signoff_ok"),
                "used_for_board": b["tag"] == TAG, "sof_sha256": b.get("sof_sha256"), "compile_sec": b.get("compile_sec"),
                "quartus_version": b.get("quartus_version")}
        fit = b.get("fit", {})
        rows.append({**base, "scope": "board total", "m20k": fit.get("m20ks"), "alm": fit.get("alms"),
                     "dsp": fit.get("dsps"), "registers": fit.get("registers")})
        ent = b.get("entities", {})
        for key, label in (("|u_m4|", "accelerator (u_m4)"), ("|u_harness|", "harness (u_harness)"),
                           ("|u_jtag|", "JTAG master (u_jtag)")):
            v = ent.get(key)
            if v:
                rows.append({**base, "scope": label, "m20k": num(v.get("M20Ks")), "alm": num(v.get("ALMs needed [=A-B+C]")),
                             "dsp": num(v.get("DSP Blocks needed [=A-B]")), "registers": num(v.get("Dedicated Logic Registers"))})
    return rows


def main():
    me, md = arm_metrics(E), arm_metrics(D)
    phys = []
    keys = list(dict.fromkeys(list(me) + list(md)))
    ex = {"idle_start_cycles": (EXP["rtl_cycles_idle_start"][E], EXP["rtl_cycles_idle_start"][D])}
    if F:
        ex["compute_latency_ms_at_common_clock"] = (EXP["rtl_cycles_idle_start"][E] / (F * 1e3),
                                                    EXP["rtl_cycles_idle_start"][D] / (F * 1e3))
    for k in keys:
        a, b = me.get(k), md.get(k)
        row = {"metric": k, "E": a, "D": b}
        if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
            row["D_minus_E"] = b - a
            row["D_over_E"] = b / a if a else None
        if k in ex:
            row["expected_E_RTL"], row["expected_D_RTL"] = ex[k]
        phys.append(row)
    cmp = {}
    ce, cd = me.get("idle_start_cycles"), md.get("idle_start_cycles")
    if ce and cd:
        cmp = {"measured_cycles_E": ce, "measured_cycles_D": cd, "measured_D_over_E": cd / ce,
               "measured_cycle_reduction": 1 - ce / cd, "measured_speedup": cd / ce,
               "expected_D_over_E": EXP["expected_D_over_E"], "cycles_equal_RTL_E": ce == EXP["rtl_cycles_idle_start"][E],
               "cycles_equal_RTL_D": cd == EXP["rtl_cycles_idle_start"][D], "common_clock_mhz": F}
        if F:
            cmp.update(latency_ms_E=ce / (F * 1e3), latency_ms_D=cd / (F * 1e3),
                       latency_saving_ms=(cd - ce) / (F * 1e3))
    with open(H / "GATE_E_PHYSICAL_RESULTS.csv", "w", newline="") as f:
        w = csv.DictWriter(f, ["metric", "E", "D", "D_minus_E", "D_over_E", "expected_E_RTL", "expected_D_RTL"])
        w.writeheader()
        for r in phys:
            w.writerow({k: (json.dumps(v) if isinstance(v, list) else v) for k, v in r.items()})
    corr = {}
    for case in ORDER:
        per, tot, s = correctness(case)
        corr[case] = {"experiments": per, "totals": tot, "suite": s,
                      "all_present_experiments_pass": all(v.get("pass") for v in per.values() if v.get("present")),
                      "suite_completed": bool(s and s.get("completed")),
                      "distinct_reference_inputs": 8, "pattern_diagnostic_images": 4}
    corr["overall_pass"] = all(corr[c]["all_present_experiments_pass"] and corr[c]["suite_completed"] for c in ORDER)
    corr["note"] = ("Repeated executions of the same 8 validation inputs are hardware executions, not independent "
                    "classification samples; no test data and no labels were used.")
    (H / "GATE_E_CORRECTNESS_REPORT.json").write_text(json.dumps(corr, indent=1, default=str))
    rr = []
    for case in ORDER:
        rr += resources_rows(case)
    for arm, key in ((E, "E (two stem buffers, e3_eur_E)"), (D, "D (one stem buffer, e3_eur_D)")):
        r4 = next(a for a in FMX["all_12_arms"] if a["case"] == ("e3_eur_E" if arm == E else "e3_eur_D"))
        rr.append({"arm": arm, "build_tag": "R4 core-only e3 seed1", "scope": "core-only (R4, 2.5 ns constraint)",
                   "requested_clock_mhz": 400.0, "seed": 1, "m20k": r4["m20k"], "alm": r4["alm"],
                   "restricted_fmax_mhz": FMX["core_only_restricted_fmax_mhz_raw"][key], "used_for_board": False})
    cols = ["arm", "build_tag", "scope", "requested_clock_mhz", "seed", "m20k", "alm", "dsp", "registers",
            "restricted_fmax_mhz", "reportable_fmax_mhz", "timing_limit", "setup_slack_ns", "hold_slack_ns",
            "recovery_slack_ns", "removal_slack_ns", "mpw_slack_ns", "worst_slack_all_clocks_ns", "signoff_ok",
            "used_for_board", "sof_sha256", "compile_sec", "quartus_version"]
    with open(H / "GATE_E_TIMING_AND_RESOURCES.csv", "w", newline="") as f:
        w = csv.DictWriter(f, cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rr)
    cost = {}
    acc = {r["arm"]: r for r in rr if r["scope"] == "accelerator (u_m4)" and r.get("used_for_board")}
    tot = {r["arm"]: r for r in rr if r["scope"] == "board total" and r.get("used_for_board")}
    if E in acc and D in acc:
        cost["accelerator_E_minus_D"] = {k: acc[E][k] - acc[D][k] for k in ("m20k", "alm", "dsp", "registers")
                                         if acc[E].get(k) is not None and acc[D].get(k) is not None}
        cost["board_total_E_minus_D"] = {k: tot[E][k] - tot[D][k] for k in ("m20k", "alm", "dsp", "registers")}
    out = {"clock_decision": DEC, "frequency_verification": {k: FMX[k] for k in (
        "core_only_restricted_fmax_mhz_raw", "board_integrated_restricted_fmax_mhz_raw", "requested_board_clock_mhz",
        "plan_values_checked", "plan_values_matching_another_workload")},
           "metrics": {E: me, D: md}, "comparison": cmp, "double_buffer_resource_cost": cost,
           "correctness_overall_pass": corr["overall_pass"], "expectations": EXP}
    (BV / "results_r1/GATE_E_ANALYSIS.json").write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps({"comparison": cmp, "cost": cost, "overall_pass": corr["overall_pass"],
                      "totals": {c: corr[c]["totals"] for c in ORDER}}, indent=1, default=str))


if __name__ == "__main__":
    main()
