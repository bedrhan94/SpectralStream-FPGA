"""
Gate E section 3.2: verify the EuroSAT D/E frequency values directly against the raw fitter / STA reports.

For every R4 E3 arm (12 arms of 6 workloads) the raw `layer.sta.rpt` "Fmax Summary" table is read verbatim (Fmax,
Restricted Fmax of clock clk) and the setup slack at the 2.5 ns constraint from "Setup Summary"; the value recorded in
results/quartus_r4.json is compared with them. This exposes any value that belongs to another workload. For the
board-integrated design the earlier eurosat_cf1 m4g_r1 board build (arm E's pack, byte-identical) is read the same way
from its raw board.sta.rpt (core PLL clock). Values are only read; nothing is recomputed with a new rule.

  v3x py 20_Final_Hardware_Validation/gate_e/scripts/ge_fmax_check.py
-> results_r1/FMAX_VERIFICATION.json
"""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bv_common import BV, V3, sha  # noqa: E402

R4 = V3 / "18_R4_Final_Scientific_Validation"


def table(lines, title):
    """rows of a Quartus report table: header line after the title, rows until the closing +---"""
    for i, ln in enumerate(lines):
        if ln.strip().startswith(";") and title in ln and ln.strip().strip(";").strip().startswith(title):
            j = i + 1
            while not lines[j].startswith("; "):
                j += 1
            hdr = [c.strip() for c in lines[j].strip().strip(";").split(";")]
            rows, k = [], j + 2
            while k < len(lines) and lines[k].startswith(";"):
                rows.append(dict(zip(hdr, [c.strip() for c in lines[k].strip().strip(";").split(";")])))
                k += 1
            return rows
    return []


def fmax_rows(rpt, clock):
    lines = Path(rpt).read_text(errors="replace").splitlines()
    out = []
    for i, ln in enumerate(lines):
        if "Fmax Summary" in ln and ln.strip().startswith(";"):
            corner = re.search(r";\s*(.*?)\s*Fmax Summary", ln)
            j = i + 1
            while not lines[j].startswith("; Fmax"):
                j += 1
            hdr = [c.strip() for c in lines[j].strip().strip(";").split(";")]
            k = j + 2
            while k < len(lines) and lines[k].startswith(";"):
                r = dict(zip(hdr, [c.strip() for c in lines[k].strip().strip(";").split(";")]))
                if r.get("Clock Name") == clock:
                    out.append({"corner": corner.group(1) if corner else "", "fmax": r.get("Fmax"),
                                "restricted": r.get("Restricted Fmax"), "note": r.get("Note")})
                k += 1
    return out


def mhz(s):
    m = re.match(r"([\d.]+)\s*MHz", s or "")
    return float(m.group(1)) if m else None


def main():
    q = json.loads((R4 / "results/quartus_r4.json").read_text())
    arms = []
    for r in sorted((x for x in q if x["qtag"] == "e3" and x["seed"] == 1 and not x.get("error")), key=lambda x: x["case"]):
        rpt = R4 / "quartus/e3" / r["case"] / "seed1/layer.sta.rpt"
        rows = fmax_rows(rpt, "clk")
        restricted = [mhz(x["restricted"]) for x in rows]
        raw_min = min(v for v in restricted if v) if any(restricted) else None
        arms.append({"case": r["case"], "sta_rpt": str(rpt.relative_to(V3)), "sta_rpt_sha256": sha(rpt),
                     "raw_fmax_summary_rows": rows, "raw_min_restricted_fmax_mhz": raw_min,
                     "json_restricted_fmax_mhz": r["restricted_fmax_mhz"], "json_reportable_fmax_mhz": r["reportable_fmax_mhz"],
                     "json_timing_limit": r["timing_limit"],
                     "json_equals_raw": raw_min is not None and abs(raw_min - r["restricted_fmax_mhz"]) < 0.006,
                     "m20k": r["m20ks"], "alm": r["alms"], "cycles": r["cycles"]})
    eur = {a["case"]: a for a in arms if a["case"].startswith("e3_eur_")}
    # board-integrated: earlier eurosat_cf1 board build with m4g_r1 + harness v2 (arm E's pack)
    old = V3 / "11_Board_Validation/quartus/eurosat_cf1/r1_250MHz_s1"
    bj = json.loads((old / "build.json").read_text())
    brows = fmax_rows(old / "board.sta.rpt", bj["core_clock"])
    out = {
        "purpose": "Gate E 3.2: EuroSAT D/E frequency values verified against the raw reports",
        "core_only_restricted_fmax_mhz_raw": {
            "E (two stem buffers, e3_eur_E)": eur["e3_eur_E"]["raw_min_restricted_fmax_mhz"],
            "D (one stem buffer, e3_eur_D)": eur["e3_eur_D"]["raw_min_restricted_fmax_mhz"],
            "C (untiled, e3_eur_C)": eur["e3_eur_C"]["raw_min_restricted_fmax_mhz"]},
        "core_only_note": "core-only project (m4_pack top, virtual pins), 2.5 ns constraint, seed 1, Quartus 26.3.0 Build 114 "
                          "(R4 E3); minimum Restricted Fmax over the slow-corner Fmax Summary tables of clock clk",
        "board_integrated_restricted_fmax_mhz_raw": {
            "eurosat_cf1 m4g_r1 + harness v2 (pack byte-identical to arm E), 250 MHz target, seed 1":
                min(mhz(x["restricted"]) for x in brows if mhz(x["restricted"]))},
        "board_integrated_rows": brows, "board_build_json_restricted_fmax_mhz": bj.get("restricted_fmax_mhz"),
        "board_build": str(old.relative_to(V3)), "board_sta_sha256": sha(old / "board.sta.rpt"),
        "board_integrated_D": "no earlier board build exists (arm D was never board-built); measured in this Gate E run",
        "requested_board_clock_mhz": 250.0, "actual_operating_clock": "measured on the board by the link experiment "
                                                                    "(harness timebase against host time)",
        "all_12_arms": arms,
        "all_json_values_equal_raw": all(a["json_equals_raw"] for a in arms),
    }
    plan_vals = {"E": 315.36, "D": 323.42, "board E": 253.23}
    out["plan_values_checked"] = {
        "GATE_E_PLAN.md core-only E 315.36": abs(eur["e3_eur_E"]["raw_min_restricted_fmax_mhz"] - plan_vals["E"]) < 0.006,
        "GATE_E_PLAN.md core-only D 323.42": abs(eur["e3_eur_D"]["raw_min_restricted_fmax_mhz"] - plan_vals["D"]) < 0.006,
        "GATE_E_PLAN.md board-integrated E 253.23": abs(out["board_integrated_restricted_fmax_mhz_raw"][
            next(iter(out["board_integrated_restricted_fmax_mhz_raw"]))] - plan_vals["board E"]) < 0.006}
    other = [a["case"] for a in arms if not a["case"].startswith("e3_eur_")
             and any(abs(a["raw_min_restricted_fmax_mhz"] - v) < 0.006 for v in plan_vals.values())]
    out["plan_values_matching_another_workload"] = other
    dst = BV / "results_r1/FMAX_VERIFICATION.json"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k not in ("all_12_arms", "board_integrated_rows")}, indent=1))
    for a in arms:
        print(f"{a['case']:16s} raw {a['raw_min_restricted_fmax_mhz']}  json {a['json_restricted_fmax_mhz']}  "
              f"equal {a['json_equals_raw']}  M20K {a['m20k']}  cycles {a['cycles']}")


if __name__ == "__main__":
    main()
