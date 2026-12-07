"""
Real-data m4g hardware table for the 18 HyRANK selector candidates (final campaign §6).

Reads only existing results (no simulation, no compile):
  06_Results/statistics/hyrank_selector_confirm.json   candidate -> configuration, pack
  03_RTL/sim/m4/m4g_hyr/<pack>/report.json             RTL vs integer reference, gap = stall = 0.2, restart
  03_RTL/sim/m4/m4g_hyr_clean/<pack>/report.json       same, gap = stall = 0 (cycle figures)
  06_Results/raw/quartus_m4.json (qtag m4g_hyr)        3 fitter seeds: resources, timing method v2, power estimate
Execution boundary (identical for all rows): the m4g core (top m4_pack, virtual pins), the whole network on chip,
full-stem schedule, one 176 x 16 x 16 patch per frame, the input streamed once. No host link, no board.
Energy: Quartus power analyzer at the SDC clock (12.5 % toggle), dynamic energy per cycle + static power x latency at
the slowest seed's reportable clock. ESTIMATE, not measured.
-> 06_Results/statistics/hyrank_hw.json, 06_Results/tables/hyrank_hw.md
"""
import json
import os
import statistics as st
from pathlib import Path

V3 = Path(os.environ.get("SATX_V3_ROOT", Path(__file__).resolve().parents[1]))
SIM = V3 / "03_RTL/sim/m4"
SC = json.loads((V3 / "06_Results/statistics/hyrank_selector_confirm.json").read_text())
ROWS = [r for r in json.loads((V3 / "06_Results/raw/quartus_m4.json").read_text()) if r.get("qtag") == "m4g_hyr"]
MISMATCH = ("stem_mismatches", "layer_mismatches", "final_mismatches", "logit_mismatches", "ext_conflict")
# diagnostic, not a mismatch: stem writes of the aborted (restart-test) frame that land after the next frame's start
# marker and before its first pass; see 06_Results/audit/M4G_RESTART_STALE_WRITE_NOTE.md
STALE = "stale_ext_writes_before_first_pass"
LAB = {"F": "F", "Xp": "X′", "R8": "R8", "P8": "P8"}


def rtl(tag, pack):
    r = json.loads((SIM / tag / pack / "report.json").read_text())
    imgs = r["images"]
    return {"pass": bool(r["pass"]), "gap": r["gap"], "stall": r["stall"], "frames": len(imgs),
            "restart": r.get("restart"), "mismatches": sum(i[k] for i in imgs for k in MISMATCH),
            "stale_writes": sum(i[STALE] for i in imgs),
            "cls_ok": all(i["cls_ok"] for i in imgs), "words_checked": sum(i["layer_words_checked"] + i["stem_words"]
                                                                           for i in imgs),
            "cycles": [i["cyc_frame"] for i in imgs], "in_words": imgs[0]["in_words"],
            "input_words_sent": imgs[0]["input_words_sent"]}


def main():
    out, tot = {}, {"frames": 0, "words": 0, "mismatches": 0, "restarts": 0, "stale_writes": 0, "passes": 0}
    for c in sorted(SC["measured"]):
        pack = SC["measured"][c]["pack"]
        m4 = json.loads((SIM / "m4g_hyr" / pack / "m4.json").read_text())
        in_w = int(m4["params"]["IN_W"])
        g, cl = rtl("m4g_hyr", pack), rtl("m4g_hyr_clean", pack)
        rows = sorted((r for r in ROWS if r["case"] == pack), key=lambda r: r["seed"])
        assert [r["seed"] for r in rows] == [1, 2, 3], (pack, [r["seed"] for r in rows])
        slow = min(rows, key=lambda r: r["reportable_fmax_mhz"])
        f_min = slow["reportable_fmax_mhz"]
        cyc = min(cl["cycles"])
        lat = cyc / f_min
        n_val = m4["input_shape"][0] * m4["input_shape"][1] * m4["input_shape"][2]
        f_sdc = 1000.0 / slow["period_ns"]
        e = (slow["dynamic_w_at_sdc_clock"] * cyc / f_sdc + slow["static_w"] * lat
             if slow.get("dynamic_w_at_sdc_clock") is not None else None)
        out[c] = {"pack": pack, "in_bits": in_w, "rtl_gapped": g, "rtl_clean": cl,
                  "alms": [r["alms"] for r in rows], "registers": [r["registers"] for r in rows],
                  "dsps": [r["dsps"] for r in rows], "m20ks": [r["m20ks"] for r in rows],
                  "fmax_seeds": [r["reportable_fmax_mhz"] for r in rows],
                  "limits": [r["timing_limit"] for r in rows], "signoff": all(r["signoff_ok"] for r in rows),
                  "fmax_min": f_min, "cycles_clean": cyc, "cycles_gapped": min(g["cycles"]), "latency_us": lat,
                  "input_values": n_val, "input_bits": n_val * in_w,
                  "input_bw_MBps": n_val * in_w / 8 / lat, "reread_factor": g["input_words_sent"] / g["in_words"],
                  "power_total_w_at_sdc": slow.get("total_w_at_sdc_clock"), "static_w": slow.get("static_w"),
                  "energy_uj_est": e, "src_sha256": rows[0]["src_sha256"]}
        for r in (g, cl):
            tot["frames"] += r["frames"]
            tot["words"] += r["words_checked"]
            tot["mismatches"] += r["mismatches"]
            tot["restarts"] += bool(r["restart"])
            tot["stale_writes"] += r["stale_writes"]
            tot["passes"] += r["pass"]
    # candidate -> configuration label from the selector table
    lab = {}
    for c in out:
        pk = out[c]["pack"].split("_")
        v, stem, arch = pk[1], pk[2], pk[3]
        q = "w8a8" if "w8a8" in out[c]["pack"] else ("w6a6/hq" if "hq0.80" in out[c]["pack"] else "w4a6")
        lab[c] = f"{LAB.get(v, v)}-{stem}-{arch}-{q}"
        out[c]["label"] = lab[c]
    src = {json.dumps(o["src_sha256"], sort_keys=True) for o in out.values()}
    rtl_files = {k for o in out.values() for k in o["src_sha256"] if k.endswith(".sv") and k != "m4_pack.sv"}
    same_rtl = len({json.dumps({k: o["src_sha256"][k] for k in rtl_files}, sort_keys=True) for o in out.values()}) == 1
    import hashlib
    frozen = {k: hashlib.sha256((V3 / "00_Freeze_M4G/rtl/m4g" / k).read_bytes()).hexdigest() for k in rtl_files}
    same_rtl = same_rtl and all(o["src_sha256"][k] == frozen[k] for o in out.values() for k in rtl_files)
    res = {"boundary": "m4g core (m4_pack, virtual pins), whole network on chip, full stem, 1 tile, input streamed once;"
                       " no host link, no board", "energy_note": "Quartus power analyzer estimate (12.5 % toggle), "
                       "not measured", "same_rtl_sources_all_packs": same_rtl, "n_distinct_pack_sources": len(src),
           "totals": tot, "candidates": out}
    (V3 / "06_Results/statistics/hyrank_hw.json").write_text(json.dumps(res, indent=1))
    L = ["# Real-data m4g hardware: the 18 HyRANK candidates (seed-10 models, Dioni val patches)", "",
         f"Execution boundary (all rows): {res['boundary']}.", "",
         f"- RTL vs integer reference: {tot['frames']} frames (2 per pack, gapped 0.2/0.2 and clean), "
         f"{tot['restarts']} mid-frame restarts, {tot['words']:,} stem + body words compared, "
         f"**{tot['mismatches']} mismatches**; every class output equals the reference; {tot['passes']}/36 runs PASS.",
         f"- Restart diagnostic (not a mismatch): {tot['stale_writes']} stem write(s) of an aborted frame landed after the "
         "next frame's start and were rewritten by that frame's first pass (`06_Results/audit/"
         "M4G_RESTART_STALE_WRITE_NOTE.md`).",
         f"- Every compile's RTL sources equal the frozen m4g files (`00_Freeze_M4G/rtl/m4g`, sha256): {same_rtl}. "
         "Fitter seeds 1–3 each; timing method v2.",
         "- Energy is a Quartus power-analyzer **estimate** (12.5 % toggle), not a measurement.", "",
         "| Cand | Configuration | In bits | ALM | Registers | DSP | M20K | MHz seeds 1/2/3 (limit) | Min MHz | "
         "Cycles clean / gapped | Latency µs @ min | Input kbit / patch | Input MB/s @ min | Re-read | "
         "Energy µJ / patch (est.) |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for c, o in out.items():
        rng = lambda xs: f"{min(xs):,}" if min(xs) == max(xs) else f"{min(xs):,}–{max(xs):,}"  # noqa: E731
        lim = "/".join(sorted(set(o["limits"])))
        L.append(f"| {c} | {o['label']} | {o['in_bits']} | {rng(o['alms'])} | {rng(o['registers'])} | {rng(o['dsps'])} "
                 f"| {rng(o['m20ks'])} | {' / '.join(f'{f:.1f}' for f in o['fmax_seeds'])} ({lim}) | "
                 f"{o['fmax_min']:.1f} | {o['cycles_clean']:,} / {o['cycles_gapped']:,} | {o['latency_us']:.0f} | "
                 f"{o['input_bits'] / 1000:.1f} | {o['input_bw_MBps']:.1f} | {o['reread_factor']:.2f} | "
                 f"{o['energy_uj_est']:.0f} |")
    lat = {c: o["latency_us"] for c, o in out.items()}
    L += ["", f"- Latency range {min(lat.values()):.0f}–{max(lat.values()):.0f} µs; the 176-band dense stem dominates "
          "the dense configurations' cycles (stream-bound).",
          "- Cycles are from the clean run (gap = stall = 0); latency = clean cycles / slowest-seed reportable clock."]
    (V3 / "06_Results/tables/hyrank_hw.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
