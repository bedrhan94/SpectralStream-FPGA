#!/usr/bin/env python3
"""Re-derive the reported values of the final hardware experiments from the compact records in this folder.

Two experiments (see ../README.md):
  1. physical comparison of the single-buffered (D) and double-buffered (E) stem schedules for EuroSAT-MS on the
     DE23-Lite board at a common 250 MHz clock;
  2. prospective near-capacity test of the frozen block-memory model (NC1-NC8, 353 M20K blocks).

Inputs (relative to the folder final_hardware_validation/):
  records/gate_e/board/<arm>/*.json          per-experiment board results as written by the board scripts
  records/gate_e/quartus/<arm>/board.fit.summary, board_timing_extract.txt, board_entity_extract.txt
  records/near_capacity/quartus/<NC>/layer.fit.summary, layer_timing_extract.txt (fits) or fit_error_extract.txt
  records/near_capacity/NEAR_CAPACITY_PER_ARRAY_CHECK.csv
  protocol/NEAR_CAPACITY_PREREGISTRATION.json (frozen predictions)

Every value is recomputed from these files; nothing is read from the summary CSV/JSON files of the campaign. The
result is compared with tools/expected_final_hw.json: integers and identifiers exactly, floats within an absolute
1e-9 plus a relative 1e-12 (the expected floats are the values printed in the records, so this is a check of the
arithmetic, not a tolerance on measurements).

  python3 tools/rederive_final_hw.py [--root <final_hardware_validation dir>] [--out derived.json]
Exit code 0 if every value equals its expectation (floats: unrounded record values), 1 otherwise.
"""
import argparse
import csv
import json
import re
import sys
from pathlib import Path

ARMS = {"E": "eurosat_cf1_E", "D": "eurosat_cf1_D"}
CLOCK = "u_pll|core_pll_outclk0"
F_COMMON_MHZ = 250.0
DEVICE_M20K = 353


def jl(p):
    return json.loads(Path(p).read_text())


def _num(s):
    return float(s.replace(",", "").strip())


def fit_summary(p):
    t = Path(p).read_text()

    def g(k):
        m = re.search(rf"^{re.escape(k)} : ([\d,]+)", t, re.M)
        return int(_num(m.group(1))) if m else None
    return {"status": re.search(r"^Fitter Status : (\w+)", t, re.M).group(1),
            "alm": g("Logic utilization (in ALMs)"), "registers": g("Total dedicated logic registers"),
            "m20k": g("Total RAM Blocks"), "dsp": g("Total DSP Blocks")}


def timing(p, clock):
    """restricted Fmax and worst slacks of one clock from the verbatim report tables of the timing extract"""
    lines = Path(p).read_text().splitlines()
    out = {}
    for l in lines:
        m = re.match(r"^; ([\d.]+) MHz\s*; ([\d.]+) MHz\s*; (\S+)", l)
        if m and m.group(3) == clock:
            out["restricted_fmax_mhz"] = float(m.group(2))
    for summ in ("Setup", "Hold", "Recovery", "Removal", "Minimum Pulse Width"):
        idx = [i for i, l in enumerate(lines) if re.match(rf"^; {summ} Summary\s*;\s*$", l)]
        if not idx:
            continue
        rows, i = [], idx[0] + 1
        while i < len(lines) and lines[i][:1] in (";", "+"):
            if lines[i].startswith(";"):
                rows.append([c.strip() for c in lines[i].strip().strip(";").split(";")])
            i += 1
        if not rows or "Clock" not in rows[0] or "Slack" not in rows[0]:
            continue
        ci, si = rows[0].index("Clock"), rows[0].index("Slack")
        for r in rows[1:]:
            if len(r) > max(ci, si) and r[ci] == clock:
                out[summ.lower().replace(" ", "_") + "_slack_ns"] = float(r[si])
    return out


def entity_row(p, full_name):
    t = Path(p).read_text()
    head = re.search(r"^; Compilation Hierarchy Node\s*;(.*)$", t, re.M)
    cols = [c.strip() for c in head.group(1).strip(";").split(";")]
    for line in t[head.end():].splitlines():
        if not line.startswith(";"):
            continue
        cells = [c.strip() for c in line.strip().strip(";").split(";")]
        rec = dict(zip(["node"] + cols, cells))
        if rec.get("Full Hierarchy Name") == full_name:
            f = lambda k: _num(rec[k].split("(")[0])  # noqa: E731
            return {"m20k": int(f("M20Ks")), "alm": f("ALMs needed [=A-B+C]"),
                    "registers": int(f("Dedicated Logic Registers")), "dsp": int(f("DSP Blocks needed [=A-B]"))}
    raise KeyError(full_name)


def gate_e(root):
    out = {}
    for arm, case in ARMS.items():
        B = root / "records/gate_e/board" / case
        Q = root / "records/gate_e/quartus" / case
        r = {k: jl(B / f"{k}.json") for k in ("replay", "full8", "e2e8", "sustain8", "sustain", "rs8", "rs_sweep",
                                               "restart", "inject8", "faults", "pattern")}
        cyc = (set(r["replay"]["cyc_frame"]) | set(r["full8"]["cyc_frame_values"])
               | {int(k) for k in r["sustain8"]["per_frame_cyc_frame_hist"]} | {f["cyc_frame"] for f in r["pattern"]["frames"]}
               | {l["cyc_frame"] for l in r["sustain"]["loops"]} | {r["rs_sweep"]["clean_cyc_frame"]})
        if len(cyc) != 1:
            raise SystemExit(f"{arm}: frames started from idle took different cycle counts: {sorted(cyc)}")
        n = cyc.pop()
        rep = next(l for l in r["sustain"]["loops"] if l["source"] == "REPLAY")
        loops_done = sum(l["frames_done"] for l in r["sustain"]["loops"])
        restart_done = sum(l["frames_done"] for l in r["restart"]["loops"])
        a = {
            "idle_start_cycles": n,
            "compute_latency_ms_at_250MHz": n / (F_COMMON_MHZ * 1e3),
            "sustained_replay_frames_per_s": rep["frames_per_s"],
            "host_end_to_end_ms_median": r["e2e8"]["end_to_end_us"]["median"] / 1e3,
            "host_input_write_ms_median": r["e2e8"]["input_write_us"]["median"] / 1e3,
            "post_restart_cycles_max_of_128": int(r["rs8"]["post_restart_cyc_frame"]["max"]),
            "overlap_counter_first_frame": r["full8"]["counters_first_frame"]["cyc_overlap"],
            "distinct_validation_inputs": r["full8"]["distinct_inputs"],
            "pattern_images": len(r["pattern"]["frames"]),
            "full_logit_readbacks": (len(r["replay"]["full_logits_checked"]) + len(r["replay"]["patches"]) + r["full8"]["frames"]
                                     + r["e2e8"]["frames"] + r["rs8"]["interrupted"] + r["inject8"]["frames"]
                                     + len(r["pattern"]["frames"]) + r["faults"]["checks"]["gap_stall_injection"]["frames"]),
            "crc_class_frames": r["replay"]["frames"] + r["sustain8"]["frames_checked"] + r["rs_sweep"]["events_recorded"],
            "sustained_frames": r["sustain8"]["frames_checked"] + loops_done,
            "hardware_timed_restarts": r["rs8"]["interrupted"] + r["rs_sweep"]["interrupted_m4_frames"],
            "host_timed_restart_and_reset_events": sum(l["host_starts"] + l["host_resets"] for l in r["restart"]["loops"]),
            "gap_stall_injected_frames": r["inject8"]["frames"] + r["faults"]["checks"]["gap_stall_injection"]["frames"],
            "completed_frame_executions": (r["replay"]["frames"] + len(r["replay"]["patches"]) + r["full8"]["frames"]
                                           + r["e2e8"]["frames"] + r["sustain8"]["frames_checked"] + loops_done
                                           + r["rs8"]["interrupted"] + len(r["rs8"]["cfg"]) + r["rs_sweep"]["events_recorded"] + 1
                                           + restart_done + r["inject8"]["frames"]
                                           + r["faults"]["checks"]["gap_stall_injection"]["frames"] + len(r["pattern"]["frames"])),
            "mismatches": (r["full8"]["full_logit_mismatches"] + len(r["e2e8"]["mismatching"]) + r["sustain8"]["frame_mismatches"]
                           + sum(l["loop_mismatch"] for l in r["sustain"]["loops"]) + r["rs8"]["full_logit_mismatches"]
                           + r["rs_sweep"]["mismatching_events"] + sum(l["loop_mismatch"] for l in r["restart"]["loops"])
                           + r["inject8"]["full_logit_mismatches"]
                           + sum(0 if (f["logits_equal"] and f["cls_equal"] and f["crc_equal"]) else 1 for f in r["pattern"]["frames"])),
            "board_total": fit_summary(Q / "board.fit.summary"),
            "accelerator_core": entity_row(Q / "board_entity_extract.txt", "u_m4"),
            "timing": timing(Q / "board_timing_extract.txt", CLOCK),
        }
        a["board_total"].pop("status")
        a["signoff_all_slacks_nonnegative"] = all(v >= 0 for k, v in a["timing"].items() if k.endswith("_slack_ns"))
        out[arm] = a
    E, D = out["E"], out["D"]
    out["comparison"] = {
        "D_over_E": D["idle_start_cycles"] / E["idle_start_cycles"],
        "cycle_reduction_pct": 100 * (1 - E["idle_start_cycles"] / D["idle_start_cycles"]),
        "cycle_difference": D["idle_start_cycles"] - E["idle_start_cycles"],
        "difference_equals_overlap_plus_one": D["idle_start_cycles"] - E["idle_start_cycles"] == E["overlap_counter_first_frame"] + 1,
        "throughput_gain_pct": 100 * (E["sustained_replay_frames_per_s"] / D["sustained_replay_frames_per_s"] - 1),
        "extra_m20k_accelerator": E["accelerator_core"]["m20k"] - D["accelerator_core"]["m20k"],
        "extra_m20k_board": E["board_total"]["m20k"] - D["board_total"]["m20k"],
        "extra_dsp": E["board_total"]["dsp"] - D["board_total"]["dsp"],
    }
    return out


def near_capacity(root):
    reg = jl(root / "protocol/NEAR_CAPACITY_PREREGISTRATION.json")
    rows = []
    for c in reg["configurations"]:
        Q = root / "records/near_capacity/quartus" / c["id"]
        fs = fit_summary(Q / "layer.fit.summary")
        rec = {"id": c["id"], "pred_point": c["m20k_point"], "pred_feasible": c["predicted_feasible"]}
        if fs["status"] == "Successful":
            t = timing(Q / "layer_timing_extract.txt", "clk")
            rec.update(outcome="fit", m20k=fs["m20k"], alm=fs["alm"], restricted_fmax_mhz=t["restricted_fmax_mhz"])
        else:
            m = re.search(r"Error \(170019\): Project requires (\d+) M20K RAM blocks, but the selected device can contain only (\d+)",
                          (Q / "fit_error_extract.txt").read_text())
            if not m:
                raise SystemExit(f"{c['id']}: no fit and no explicit memory-capacity error")
            rec.update(outcome="memory_infeasible", m20k=int(m.group(1)))
        rec["error"] = rec["pred_point"] - rec["m20k"]          # predicted minus fitter (or required) count
        rows.append(rec)
    fits = [r for r in rows if r["outcome"] == "fit"]
    pa = list(csv.DictReader(open(root / "records/near_capacity/NEAR_CAPACITY_PER_ARRAY_CHECK.csv")))
    errs = [r["error"] for r in rows]
    return {
        "configurations": rows,
        "n_fit": len(fits), "n_memory_infeasible": len(rows) - len(fits),
        "exact_all": sum(e == 0 for e in errs), "exact_fits": sum(r["error"] == 0 for r in fits),
        "mae_all": sum(map(abs, errs)) / len(errs),
        "mae_fits": sum(abs(r["error"]) for r in fits) / len(fits),
        "max_over": max(errs), "max_under": max(0, -min(errs)),
        "feasibility_correct": sum(r["pred_feasible"] == (r["outcome"] == "fit") for r in rows),
        "unsafe_misclassifications": sum(r["pred_feasible"] and r["outcome"] != "fit" for r in rows),
        "conservative_misclassifications": [r["id"] for r in rows if not r["pred_feasible"] and r["outcome"] == "fit"],
        "per_array_rows": len(pa),
        "per_array_upper_violations": sum(x["upper_violation"].strip() in ("True", "true", "1") for x in pa),
        "fits_above_250_mhz": [r["id"] for r in fits if r["restricted_fmax_mhz"] > 250],
        "registered_rule": "SUPPORTED" if (all(r["outcome"] in ("fit", "memory_infeasible") for r in rows)
                                           and not any(r["pred_feasible"] and r["outcome"] != "fit" for r in rows)
                                           and min(errs) >= 0
                                           and not any(x["upper_violation"].strip() in ("True", "true", "1") for x in pa))
        else "NOT SUPPORTED or INCONCLUSIVE",
    }


def compare(got, exp, path=""):
    bad = []
    if isinstance(exp, dict):
        for k, v in exp.items():
            if k not in got:
                bad.append(f"{path}/{k}: missing")
            else:
                bad += compare(got[k], v, f"{path}/{k}")
    elif isinstance(exp, list):
        if not isinstance(got, list) or len(got) != len(exp):
            bad.append(f"{path}: list differs: {got!r} vs {exp!r}")
        else:
            for i, (g, e) in enumerate(zip(got, exp)):
                bad += compare(g, e, f"{path}[{i}]")
    elif isinstance(exp, float) and not isinstance(exp, bool):
        if not isinstance(got, (int, float)) or abs(got - exp) > 1e-9 + 1e-12 * abs(exp):
            bad.append(f"{path}: {got!r} != {exp!r}")
    elif got != exp or type(got) is not type(exp):
        bad.append(f"{path}: {got!r} != {exp!r}")
    return bad


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(Path(__file__).resolve().parents[1]))
    ap.add_argument("--expected", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    root = Path(a.root)
    got = {"gate_e": gate_e(root), "near_capacity": near_capacity(root)}
    exp = jl(a.expected or Path(__file__).resolve().parent / "expected_final_hw.json")
    bad = compare(got, exp)
    if a.out:
        Path(a.out).write_text(json.dumps(got, indent=1))
    print(json.dumps({"values_checked": sum(1 for _ in _leaves(exp)), "mismatches": bad}, indent=1))
    return 0 if not bad else 1


def _leaves(d):
    if isinstance(d, dict):
        for v in d.values():
            yield from _leaves(v)
    elif isinstance(d, list):
        for v in d:
            yield from _leaves(v)
    else:
        yield d


if __name__ == "__main__":
    sys.exit(main())
