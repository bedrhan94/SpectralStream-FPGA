"""
M4 feasibility summary (V3 continuation §5): every M4 Quartus compile (06_Results/raw/quartus_m4.json, strict timing
method v2) against the targets: fit (M20K <= 353 of the A3CZ135BB18AE7S) and a reportable clock >= 250 MHz on EVERY
seed (1, 2, 3). RTL revisions are kept apart: m4b = the verified M4 RTL (03_RTL/m4), m4s = the same RTL on the 202-band
sweep, m4c = the t3 revision (03_RTL/m4c), m4d = m4b core + m4c stream (03_RTL/m4d), m4e = m4d + descriptor ROM read pipeline (03_RTL/m4e), m4f = m4e + registered K-ROM address, m4g = m4f with synchronous reset (final revision). Development compiles (dev*) are excluded.
Synthetic models (syn_*) have random weights: hardware feasibility only, no accuracy meaning.
Latency = the pack's RTL frame cycles / the reportable clock of the slowest seed (the clock all three seeds sign off at);
throughput = 1 / latency (one frame at a time). Energy at the slowest seed's clock (TIMING_METHOD_V2.md).
-> 06_Results/tables/m4_feasibility.md, 06_Results/statistics/m4_feasibility.json
"""
import collections
import json
import os
import re
import statistics as st
from pathlib import Path

V3 = Path(os.environ["SATX_V3_ROOT"])
M20K_DEV = 353
F_MIN = 250.0
TAGS = ("m4b", "m4s", "m4c", "m4d", "m4e", "m4f", "m4g")
FINAL = "m4g"  # the final RTL revision (03_RTL/m4g, decided 2026-12-01)


def stem_type(export):
    m = re.search(r"(fsvd\d+|pw\d+|dense)", export)
    if m:
        return m.group(1)
    if "stfsvd8" in export or re.match(r"s1_X_", export):
        return "fsvd8"
    return "dense"


def target(shape):
    c, h, w = shape
    return f"{c}×{h}²" if h == w else f"{c}×{h}×{w}"


def main():
    allrows = [r for r in json.loads((V3 / "06_Results/raw/quartus_m4.json").read_text()) if r.get("qtag") in TAGS]
    rows = [r for r in allrows if not r.get("error")]
    # compiles that did not finish (e.g. the fitter refused: more M20K than the device has) are infeasible, not absent
    failed = collections.defaultdict(list)
    for r in allrows:
        if r.get("error"):
            failed[(r["qtag"], r["case"])].append(r)
    g = collections.defaultdict(list)
    for r in rows:
        g[(r["qtag"], r["case"])].append(r)
    out = []
    for (tag, case), rs in sorted(g.items(), key=lambda kv: (tuple(kv[1][0]["input_shape"]), kv[0][1], kv[0][0])):
        rs.sort(key=lambda r: r["seed"])
        f = [r["reportable_fmax_mhz"] for r in rs]
        fmin = min(f)
        r0 = rs[0]
        lat = r0["cycles"] / fmin
        e = [r["energy_total_uj_at_reportable"] for r in rs if r["reportable_fmax_mhz"] == fmin]
        rec = {"tag": tag, "case": case, "export": r0["export"], "target": target(r0["input_shape"]),
               "stem": stem_type(r0["export"]), "KS": r0["KS"], "mode": r0["stem_mode"], "tiles": r0["n_tiles"],
               "seeds": [r["seed"] for r in rs], "fmax": f, "fmax_min": fmin, "fmax_median": st.median(f),
               "limits": [r["timing_limit"] for r in rs], "signoff_all": all(r["signoff_ok"] for r in rs),
               "alm": r0["alms"], "registers": r0["registers"], "dsp": r0["dsps"], "m20k": r0["m20ks"],
               "m20k_seeds_equal": len({r["m20ks"] for r in rs}) == 1, "cycles": r0["cycles"],
               "sim_pass": all(r["sim_pass"] for r in rs), "latency_us_at_fmin": lat, "fps_at_fmin": 1e6 / lat,
               "latency_us_at_250": r0["cycles"] / 250.0, "energy_uj_at_fmin": e[0] if e else None,
               "fits": r0["m20ks"] <= M20K_DEV, "clock_ok_all_seeds": fmin >= F_MIN,
               "synthetic": r0["export"].startswith("syn_")}
        rec["feasible"] = rec["fits"] and rec["clock_ok_all_seeds"] and rec["signoff_all"] and rec["sim_pass"]
        out.append(rec)
    for (tag, case), rs in sorted(failed.items()):
        m = re.search(r"requires (\d+) M20K", rs[0].get("error_detail") or "")
        sh = re.match(r"syn_(\d+)x(\d+)_", case)
        out.append({"tag": tag, "case": case, "target": f"{sh.group(1)}×{sh.group(2)}²" if sh else "?",
                    "stem": stem_type(case), "seeds": sorted(r["seed"] for r in rs), "error": rs[0]["error"],
                    "error_detail": rs[0].get("error_detail"), "m20k_required": int(m.group(1)) if m else None,
                    "fits": False if m else None, "feasible": False, "synthetic": case.startswith("syn_")})
    (V3 / "06_Results/statistics/m4_feasibility.json").write_text(json.dumps(out, indent=1))

    L = ["# M4 feasibility: fit and clock on 3 seeds (Quartus Pro, A3CZ135BB18AE7S, strict timing method v2)", "",
         f"Targets: M20K ≤ {M20K_DEV} and reportable clock ≥ {F_MIN:.0f} MHz on every seed (1–3), RTL check passed "
         "(the pack's Verilator / cocotb run, exact). Latency at the slowest seed's clock. `syn_*` = synthetic models "
         "(random weights; hardware feasibility only). RTL: m4b / m4s = verified M4 RTL (`03_RTL/m4`), m4c = t3 "
         "revision (`03_RTL/m4c`), m4d = m4b core + m4c stream (`03_RTL/m4d`), m4e = m4d + descriptor ROM read pipeline (`03_RTL/m4e`), m4f = m4e + registered K-ROM address, **m4g** = m4f with synchronous reset (the final revision, `03_RTL/m4g`).", "",
         "| Target | Case | RTL | Stem | Mode | Tiles | M20K | ALM | DSP | MHz seeds 1 / 2 / 3 (limit) | Feasible | "
         "Cycles | Latency µs | Frames/s | Energy µJ |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in out:
        if r.get("error"):
            L.append(f"| {r['target']} | {r['case']} | {r['tag']} | {r['stem']} | – | – | "
                     f"**{r['m20k_required'] or '?'} (> {M20K_DEV})** | – | – | {r['error']} on seeds "
                     f"{', '.join(map(str, r['seeds']))} | **no** | – | – | – | – |")
            continue
        lim = "/".join(sorted({x[0] for x in r["limits"]}))  # s(etup) / m(pw) / r(ecovery)
        L.append(f"| {r['target']} | {r['case']} | {r['tag']} | {r['stem']} | {r['mode']} | {r['tiles']} | {r['m20k']} | "
                 f"{r['alm']:,} | {r['dsp']} | {' / '.join(f'{x:.1f}' for x in r['fmax'])} ({lim}) | "
                 f"{'yes' if r['feasible'] else '**no**'} | {r['cycles']:,} | {r['latency_us_at_fmin']:,.0f} | "
                 f"{r['fps_at_fmin']:,.0f} | {r['energy_uj_at_fmin']:,.0f} |")
    nf = sum(r["feasible"] for r in out)
    L += ["", f"{nf} / {len(out)} configurations are feasible (a compile the fitter refused counts as not feasible). "
          "Limit letters: s = setup, m = minimum pulse width (m4b w4a6: the stream requantization DSP, 295.2 MHz; "
          "w8a8: 266.6 MHz; m4c–m4g w4a6: 350.1 MHz, the core / head accumulators; m4g 202-band and 13×64² full: "
          "306.9 MHz, the address-multiply DSP with its pre-adder), r = recovery.", ""]
    # coverage of the §5 grid
    L += ["## Coverage of the requested grid (§5)", "", "| Target | Stems (feasible / configurations) | Not compiled |",
          "|---|---|---|"]
    grid = {"10×32²": None, "13×64²": None, "13×128²": None, "202×64²": None, "202×128²": None}
    stems_all = ["dense", "fsvd8", "fsvd16", "fsvd24", "fsvd32", "pw8", "pw16", "pw24", "pw32"]
    for t in grid:
        rs = [r for r in out if r["target"] == t]
        by = collections.defaultdict(list)
        for r in rs:
            by[r["stem"]].append(r["feasible"])
        have = ", ".join(f"{s} ({sum(v)}/{len(v)})" for s, v in sorted(by.items()))
        missing = [s for s in stems_all if s not in by] if t.startswith("202") else []
        L.append(f"| {t} | {have or '–'} | {', '.join(missing) if missing else '–'} |")
    L += ["", "10×32² = So2Sat S1 exports (real models); 13×64² = CF1 E (EuroSAT, real; full and 4-tile); "
          "13×128² and 202× = synthetic. The image-storing core (M3, `net_core_t2`) needed 406 (202×64²) and 587 "
          "(202×128²) M20K: it does not fit (`06_Results/raw/quartus_net_v3.json`)."]
    # the final RTL revision alone: one row per configuration, then the per-target summary
    fin = [r for r in out if r["tag"] == FINAL and not r.get("error")]
    L += ["", f"## Final revision ({FINAL}) only", "",
          "| Target | Stem | Mode | Tiles | M20K | MHz min (median) | Limits | Latency µs | Feasible |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in sorted(fin, key=lambda r: (r["target"], stems_all.index(r["stem"]) if r["stem"] in stems_all else 99,
                                          r["mode"], r["tiles"], r["case"])):
        lim = "/".join(sorted({x[0] for x in r["limits"]}))
        q = re.search(r"w\d+a\d+", r["case"])
        model = "_".join(r["case"].split("_")[1:3]) if r["case"].startswith("s1_") else "CF1 E"
        L.append(f"| {r['target']} | {r['stem']}{f' (real {model}, ' + q.group(0) + ')' if not r['synthetic'] and q else ''} | "
                 f"{r['mode']} | {r['tiles']} | {r['m20k']} | {r['fmax_min']:.1f} ({r['fmax_median']:.1f}) | {lim} | "
                 f"{r['latency_us_at_fmin']:,.0f} | {'yes' if r['feasible'] else '**no**'} |")
    L += ["", "| Target | Feasible / configurations | Slowest seed (MHz) | M20K range | Stems not compiled on " + FINAL + " |",
          "|---|---|---|---|---|"]
    for t in grid:
        rs = [r for r in fin if r["target"] == t]
        if not rs:
            L.append(f"| {t} | 0 / 0 | – | – | all |")
            continue
        missing = [s for s in stems_all if s not in {r["stem"] for r in rs}] if t.startswith("202") else []
        L.append(f"| {t} | {sum(r['feasible'] for r in rs)} / {len(rs)} | {min(r['fmax_min'] for r in rs):.1f} | "
                 f"{min(r['m20k'] for r in rs)}–{max(r['m20k'] for r in rs)} | {', '.join(missing) or '–'} |")
    L += ["", f"On {FINAL}, a second minimum-pulse-width ceiling of 306.9 MHz appears in the 202-band and 13×64² full "
          "packs: Quartus packs the pixel-address adder (`a3_pix = a2b_row + a2b_ix`) into the pre-adder of the "
          "address-multiply DSP, whose minimum period is 3.258 ns (`03_RTL/quartus/mpw_probe/m4g_202x64_pw24_tile_s1`). "
          "It binds only where setup timing would exceed 306.9 MHz (4-tile 202×64²); it is not fixed."]
    (V3 / "06_Results/tables/m4_feasibility.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
