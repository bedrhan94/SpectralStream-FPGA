"""
Check of the cycle model (spectral/cycle_model.py) against recorded simulations and board runs, with the critical path,
a single-buffer estimate, hardware metrics and the source-side storage. Read-only on the records; no simulation,
synthesis or board work.

Inputs (work tree $SATX_V3_ROOT):
  00_Freeze_M4G/sim/m4g/<case>         38 configurations, RTL runs with 20 % input gaps and output stalls
  00_Freeze_M4G/sim/m4g_clean/<case>   7 RTL runs without gaps or stalls
  03_RTL/sim/m4/m4g_r1_clean/<case>    runs of m4g_r1 without gaps or stalls
  03_RTL/sim/m4/m4g_hyr(_clean)/<pack> 18 HyRANK packs, with and without gaps and stalls
  00_Freeze_M4G/results/quartus_m4.json, 06_Results/raw/quartus_m4.json   core-only compilations
  11_Board_Validation/packs/<name>, results_r1/M4G_R1_TABLES.json          board cycle counter and clock
and, from this repository, results/board/builds/<name>/build.json (resource split of the board designs).
Output: $SS_ANALYSIS_OUT (default $SATX_V3_ROOT/06_Results/analysis)/cycle_model.{json,md}. Recorded output:
results/analysis/cycle_model.{json,md}.
Run: source env.sh v3; python scripts/analysis/cycle_model_check.py
"""
import json
import os
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

SS = Path(os.environ["SS_ROOT"])
V3 = Path(os.environ["SATX_V3_ROOT"])  # work tree with the simulation records
sys.path.insert(0, str(SS / "spectral"))
import cycle_model as A  # noqa: E402

OUT = Path(os.environ.get("SS_ANALYSIS_OUT") or V3 / "06_Results/analysis")
FZ = V3 / "00_Freeze_M4G"


BOARD_LABELS = {"hyrank_K2": "HyRANK K2", "hyrank_K5": "HyRANK K5", "hyrank_K6": "HyRANK K6", "hyrank_K1": "HyRANK K1",
                "so2sat_F": "So2Sat", "eurosat_cf1": "EuroSAT-MS CF1", "syn202": "SYN-202"}


def board_split():
    """resource split of the board designs from their build records (fitter resource utilization by entity)"""
    out = {}
    for name, label in BOARD_LABELS.items():
        b = json.loads((SS / "results/board/builds" / name / "build.json").read_text())
        e = b["entities"]

        def first(ent, col):
            return e[ent][col].split()[0]
        out[label] = {"alm": b["fit"]["alms"], "m20k": b["fit"]["m20ks"],
                      "accel_alm": first("|u_m4|", "ALMs needed [=A-B+C]"), "accel_m20k": first("|u_m4|", "M20Ks"),
                      "accel_dsp": first("|u_m4|", "DSP Blocks needed [=A-B]"),
                      "harness_alm": first("|u_harness|", "ALMs needed [=A-B+C]"),
                      "harness_m20k": first("|u_harness|", "M20Ks")}
    return out


PEAK_MAC_PER_CYCLE = 2 * A.PAR * A.PAR   # stream unit + body core, one P x P tap each per cycle


# ---------------------------------------------------------------- schedule with binding constraints (sequencer recurrence)
def schedule_trace(S, C, Nfc, mode, buffers=2):
    """same recurrence as cycle_model.schedule(); also returns the binding predecessor of every event and the
    stream / core cycles on the critical path. buffers=1 models a single-buffered stem map (pass p waits for tile p-1)."""
    a0, ss, cs_wait, sc, cc, end = (3, 4, 2, 2, 4, 3)
    j, m, jb, mb = [], [], [], []
    for i in range(max(len(S), len(C))):
        if i < len(S):
            a, pred = (a0, None) if i == 0 else (j[-1] + ss, ("j", i - 1))
            if i >= buffers and m[i - buffers] + cs_wait > a:
                a, pred = m[i - buffers] + cs_wait, ("m", i - buffers)
            j.append(a + S[i] - 1)
            jb.append(pred)
        if i < len(C):
            need = 0 if mode == "full" else i
            b, pred = j[need] + sc, ("j", need)
            if i > 0 and m[-1] + cc > b:
                b, pred = m[-1] + cc, ("m", i - 1)
            m.append(b + C[i] - 1)
            mb.append(pred)
    total = m[-1] + end + Nfc
    ps = pc = 0
    node = ("m", len(C) - 1)
    while node:
        kind, k = node
        if kind == "m":
            pc += C[k]
            node = mb[k]
        else:
            ps += S[k]
            node = jb[k]
    tiles_waiting_for_stream = sum(1 for i, p in enumerate(mb) if p and p[0] == "j" and i > 0)
    passes_waiting_for_core = sum(1 for p in jb if p and p[0] == "m")
    return {"total": total, "crit_stream": ps, "crit_core": pc, "tiles_waiting_for_stream": tiles_waiting_for_stream,
            "passes_waiting_for_core": passes_waiting_for_core}


def parts(mj, meta, rho=1.0):
    """S_p, Gamma_t, N_fc of a configuration, exactly as analytical_model.model() computes them"""
    p = mj["params"]
    stem = mj["stem"]
    Ls = meta[stem]
    C, H, W = Ls["c_in"], Ls["h_in"], Ls["w_in"]
    K = Ls["kh"]
    padk = (K - 1) // 2
    NG, NOG = A.cdiv(C, A.PAR), A.cdiv(Ls["c_out"], A.PAR)
    Hs, Ws = A.out_hw(Ls)
    Hf, Wf = A.out_hw(meta[mj["plan_body"][-1]])
    tg = A.tiles_geometry(meta, Hf, Wf, mj["tf"])
    passes = ([(t[stem], A.clip(A.need(Ls, t[stem]), (H, W))) for t in tg] if mj["stem_mode"] == "tile"
              else [((0, Hs, 0, Ws), (0, H, 0, W))])
    S, crops = [], []
    for win, crop in passes:
        h, w = win[1] - win[0], win[3] - win[2]
        hc, wc = crop[1] - crop[0], crop[3] - crop[2]
        oy0 = win[0] - crop[0]
        M = h * w * NOG * K * K * NG
        S.append(A.D_S + max(min(oy0 + 1 + padk, hc) * wc * NG / rho + M, hc * wc * NG / rho + w * NOG * K * K * NG))
        crops.append(crop)
    Ct = []
    for t in tg:
        mm = sum(A.area(t[n]) * A.cdiv(meta[n]["c_out"], A.PAR) * meta[n]["kh"] * meta[n]["kw"] *
                 A.cdiv(meta[n]["c_in"], A.PAR) for n in mj["plan_body"])
        Ct.append(mm + A.D_L * len(mj["plan_body"]) + A.D_T)
    Nfc = p["K_CLS"] * p["COG_FIN"] * A.PAR + 6
    return S, Ct, Nfc, crops, {"C": C, "H": H, "W": W, "NG": NG, "IN_W": p["IN_W"]}


def analyse(mj, meta, rho=1.0):
    S, Ct, Nfc, crops, g = parts(mj, meta, rho)
    base = A.model(mj, meta, rho)
    tr = schedule_trace(S, Ct, Nfc, mj["stem_mode"])
    assert abs(tr["total"] - base["frame"]) < 1e-6, (tr["total"], base["frame"])
    single = schedule_trace(S, Ct, Nfc, mj["stem_mode"], buffers=1)
    lb_stream = sum(S) + Ct[-1] + Nfc
    lb_core = S[0] + sum(Ct) + Nfc
    ub = sum(S) + sum(Ct) + Nfc + 7 * len(Ct)
    crit_cls = "stream" if tr["crit_stream"] > tr["crit_core"] else "core"
    lb_cls = "stream" if lb_stream > lb_core else "core"
    # source side: band buffer of a raster-order source for row-major tiles; frame buffer for comparison
    word_bits = A.PAR * g["IN_W"]
    band_rows = max(c[1] - c[0] for c in crops)
    words_frame = g["H"] * g["W"] * g["NG"]
    words_streamed = sum(A.area(c) * g["NG"] for c in crops)
    return {"frame": base["frame"], "n_tiles": base["n_tiles"], "stream_sum": sum(S), "core_sum": sum(Ct), "fc": Nfc,
            "lb_stream": lb_stream, "lb_core": lb_core, "ub": ub, "lb_class": lb_cls, "crit_class": crit_cls,
            "crit_stream_share": tr["crit_stream"] / (tr["crit_stream"] + tr["crit_core"]),
            "tiles_waiting_for_stream": tr["tiles_waiting_for_stream"],
            "passes_waiting_for_core": tr["passes_waiting_for_core"],
            "single_buffer_frame": single["total"], "double_buffer_gain_pct": 100 * (single["total"] / base["frame"] - 1),
            "stream_mac_cycles": base["stream_mac"], "body_mac_cycles": base["body_mac"],
            "words_frame": words_frame, "words_streamed": words_streamed, "reread": words_streamed / words_frame,
            "frame_bits": words_frame * word_bits, "band_rows": band_rows,
            "band_bits": band_rows * g["W"] * g["NG"] * word_bits if base["n_tiles"] > 1 else 0,
            "word_bits": word_bits}


def metrics(net_macs, a, f_mhz):
    """throughput and utilization at clock f"""
    sec = a["frame"] / (f_mhz * 1e6)
    return {"gops": 2 * net_macs / sec / 1e9, "peak_gops": 2 * PEAK_MAC_PER_CYCLE * f_mhz * 1e6 / 1e9,
            "mac_util_pct": 100 * net_macs / (PEAK_MAC_PER_CYCLE * a["frame"]),
            "stream_busy_pct": 100 * a["stream_mac_cycles"] / a["frame"],
            "core_busy_pct": 100 * a["body_mac_cycles"] / a["frame"],
            "lane_eff_pct": 100 * net_macs / (A.PAR * A.PAR * (a["stream_mac_cycles"] + a["body_mac_cycles"]))}


def slowest(path, tag):
    out = defaultdict(list)
    for r in json.loads(Path(path).read_text()):
        if r.get("qtag") == tag and not r.get("error"):
            out[r["case"]].append(r)
    return {c: {"f_min": min(x["reportable_fmax_mhz"] for x in v), "alms": max(x["alms"] for x in v),
                "m20k": max(x["m20ks"] for x in v), "dsp": max(x["dsps"] for x in v)} for c, v in out.items()}


def steady(summary):
    return min(summary["per_image"], key=lambda x: x["cyc_frame"])


def main():
    res = {"m4g38": [], "clean_rtl": [], "hyrank18": [], "board7": []}
    q38 = slowest(FZ / "results/quartus_m4.json", "m4g")
    # ---- 38 configurations (gapped RTL) + clean model
    for case in sorted(q38):
        d = FZ / "sim/m4g" / case
        cfg = json.loads((d / "cfg.json").read_text())
        mj = json.loads((d / "m4.json").read_text())
        meta, _ = A.load_meta(cfg["export"])
        im = steady(json.loads((d / "summary.json").read_text()))
        cl = analyse(mj, meta, 1.0)
        gp = A.model(mj, meta, 1.0 - cfg["gap"])
        mac = A.macs(meta, mj["input_shape"][1], mj["input_shape"][2])
        res["m4g38"].append({"case": case, "input_shape": mj["input_shape"], "mode": mj["stem_mode"], "tf": mj["tf"],
                             "gap": cfg["gap"], "gapped_rtl": im["cyc_frame"], "gapped_model": gp["frame"],
                             "clean_model": cl, "gap_overhead_pct": 100 * (im["cyc_frame"] / cl["frame"] - 1),
                             "net_macs": mac["net_macs"], "stem": mac["stem"], "rank": mac["rank"],
                             "quartus": q38[case], "metrics_at_fmin": metrics(mac["net_macs"], cl, q38[case]["f_min"])})
    # ---- clean RTL runs (m4g and m4g_r1)
    for tag, root in (("m4g_clean", FZ / "sim/m4g_clean"), ("m4g_r1_clean", V3 / "03_RTL/sim/m4/m4g_r1_clean")):
        for d in sorted(p for p in root.iterdir() if (p / "summary.json").exists()):
            cfg = json.loads((d / "cfg.json").read_text())
            mj = json.loads((d / "m4.json").read_text())
            meta, _ = A.load_meta(cfg["export"])
            im = steady(json.loads((d / "summary.json").read_text()))
            cl = analyse(mj, meta, 1.0)
            res["clean_rtl"].append({"set": tag, "case": d.name, "gap": cfg.get("gap"), "measured": im["cyc_frame"],
                                     "model": cl["frame"], "n_tiles": cl["n_tiles"], "mode": mj["stem_mode"],
                                     "stream_meas": im.get("cyc_stream"), "core_meas": im.get("cyc_core")})
    # ---- HyRANK 18 packs
    hy = json.loads((V3 / "06_Results/statistics/hyrank_hw.json").read_text())
    for cid, c in sorted(hy["candidates"].items()):
        row = {"cand": cid, "label": c["label"], "pack": c["pack"]}
        for tag in ("m4g_hyr_clean", "m4g_hyr"):
            d = V3 / "03_RTL/sim/m4" / tag / c["pack"]
            cfg = json.loads((d / "cfg.json").read_text())
            mj = json.loads((d / "m4.json").read_text())
            meta, _ = A.load_meta(cfg["export"])
            im = steady(json.loads((d / "summary.json").read_text()))
            row[tag] = {"gap": cfg["gap"], "measured": im["cyc_frame"], "model": A.model(mj, meta, 1.0 - cfg["gap"])["frame"]}
        row["clean"] = analyse(mj, meta, 1.0)
        row["net_macs"] = A.macs(meta, 16, 16)["net_macs"]
        row["metrics_250"] = metrics(row["net_macs"], row["clean"], 250.0)
        res["hyrank18"].append(row)
    # ---- board designs
    bt = json.loads((V3 / "11_Board_Validation/results_r1/M4G_R1_TABLES.json").read_text())
    rows = board_split()
    cmap = {"hyrank_K2": "HyRANK K2", "hyrank_K5": "HyRANK K5", "hyrank_K6": "HyRANK K6", "hyrank_K1": "HyRANK K1",
            "so2sat_F": "So2Sat", "eurosat_cf1": "EuroSAT-MS CF1", "syn202": "SYN-202"}
    for name, label in cmap.items():
        d = V3 / "11_Board_Validation/packs" / name
        mj = json.loads((d / "m4.json").read_text())
        pj = json.loads((d / "pack.json").read_text())
        meta, _ = A.load_meta(pj.get("export") or pj.get("export_dir"))
        cl = analyse(mj, meta, 1.0)
        b = bt["board"][name]
        r = rows[label]
        mac = A.macs(meta, mj["input_shape"][1], mj["input_shape"][2])
        alm_core, m_core, dsp = float(r["accel_alm"]), int(float(r["accel_m20k"])), int(float(r["accel_dsp"]))
        mt = metrics(mac["net_macs"], cl, b["clock"])
        mt.update({"gops_per_kalm": mt["gops"] / (alm_core / 1000), "gops_per_dsp": mt["gops"] / dsp,
                   "gops_per_m20k": mt["gops"] / m_core})
        res["board7"].append({"name": name, "label": label, "clock_mhz": b["clock"], "board_cycles": b["cyc_frame"],
                              "model": cl, "net_macs": mac["net_macs"], "stem_macs": mac["stem_macs"],
                              "metrics": mt,
                              "resources": {"total_alm": int(r["alm"]), "total_m20k": int(r["m20k"]),
                                            "accel_alm": alm_core, "accel_m20k": m_core, "harness_alm": float(r["harness_alm"]),
                                            "harness_m20k": int(float(r["harness_m20k"])), "dsp": dsp,
                                            "jtag_debug_alm": int(r["alm"]) - alm_core - float(r["harness_alm"]),
                                            "jtag_debug_m20k": int(r["m20k"]) - m_core - int(float(r["harness_m20k"]))}})

    # ---- summaries
    def exact(rows, a, b):
        return sum(1 for r in rows if round(r[a]) == r[b]), len(rows)
    cr = res["clean_rtl"]
    summ = {"clean_rtl_exact": exact(cr, "model", "measured"),
            "clean_rtl_tiled": sorted({r["n_tiles"] for r in cr}),
            "hyrank_clean_exact": (sum(1 for r in res["hyrank18"] if round(r["m4g_hyr_clean"]["model"]) == r["m4g_hyr_clean"]["measured"]), 18),
            "hyrank_gapped_mape_pct": st.mean(abs(r["m4g_hyr"]["model"] / r["m4g_hyr"]["measured"] - 1) * 100 for r in res["hyrank18"]),
            "hyrank_gapped_max_pct": max(abs(r["m4g_hyr"]["model"] / r["m4g_hyr"]["measured"] - 1) * 100 for r in res["hyrank18"]),
            "board_exact": (sum(1 for r in res["board7"] if round(r["model"]["frame"]) == r["board_cycles"]), 7),
            "board_tiles": [r["model"]["n_tiles"] for r in res["board7"]],
            "m4g38_gapped_mape_pct": st.mean(abs(r["gapped_model"] / r["gapped_rtl"] - 1) * 100 for r in res["m4g38"]),
            "m4g38_gapped_max_pct": max(abs(r["gapped_model"] / r["gapped_rtl"] - 1) * 100 for r in res["m4g38"]),
            "m4g38_gap_overhead_pct_range": [min(r["gap_overhead_pct"] for r in res["m4g38"]),
                                             max(r["gap_overhead_pct"] for r in res["m4g38"])],
            "class_disagreements": [r["case"] for r in res["m4g38"] if r["clean_model"]["lb_class"] != r["clean_model"]["crit_class"]],
            "class_counts": {k: sum(1 for r in res["m4g38"] if r["clean_model"]["crit_class"] == k) for k in ("stream", "core")}}
    res["summary"] = summ
    # cycle ranges by (C, H, W) group
    groups = defaultdict(list)
    for r in res["m4g38"]:
        groups[tuple(r["input_shape"])].append(r)
    res["cycles_by_input"] = {f"{k[0]}x{k[1]}x{k[2]}": {
        "n": len(v), "gapped_rtl_M": [min(x["gapped_rtl"] for x in v) / 1e6, max(x["gapped_rtl"] for x in v) / 1e6],
        "clean_model_M": [min(x["clean_model"]["frame"] for x in v) / 1e6, max(x["clean_model"]["frame"] for x in v) / 1e6]}
        for k, v in sorted(groups.items())}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "cycle_model.json").write_text(json.dumps(res, indent=1, default=str))

    # ---- markdown
    L = ["# Cycle model, critical path, metrics and source side", "",
         "Generated by `scripts/analysis/cycle_model_check.py` (read-only). Model: `spectral/cycle_model.py` "
         "(constants sigma=17, kappa=28, kappa0=2, kappa_fc=6, kappa_f=6 and the handshake offsets, all read off the RTL; "
         "nothing fitted).", "",
         "## Accuracy", "",
         f"- Clean RTL runs (m4g, m4g_r1): {summ['clean_rtl_exact'][0]} of {summ['clean_rtl_exact'][1]} exact; tile counts {summ['clean_rtl_tiled']}.",
         f"- HyRANK clean RTL: {summ['hyrank_clean_exact'][0]} of 18 exact. Gapped (rho = 0.8): MAPE "
         f"{summ['hyrank_gapped_mape_pct']:.4f} %, max {summ['hyrank_gapped_max_pct']:.4f} %.",
         f"- Board cycle counter: {summ['board_exact'][0]} of 7 exact (tiles {summ['board_tiles']}).",
         f"- 38 configurations, gapped RTL vs model at rho = 0.8: MAPE {summ['m4g38_gapped_mape_pct']:.4f} %, max "
         f"{summ['m4g38_gapped_max_pct']:.4f} %. Gapped RTL exceeds the clean model by "
         f"{summ['m4g38_gap_overhead_pct_range'][0]:.4f} to {summ['m4g38_gap_overhead_pct_range'][1]:.3f} %.", "",
         "| Set | Case | Tiles | Measured | Model |", "|---|---|---|---|---|"]
    L += [f"| {r['set']} | {r['case']} | {r['n_tiles']} | {r['measured']:,} | {r['model']:,.0f} |" for r in cr]
    L += [f"| board | {r['name']} | {r['model']['n_tiles']} | {r['board_cycles']:,} | {r['model']['frame']:,.0f} |" for r in res["board7"]]
    L += ["", "## Cycle ranges by input size (10^6)", "", "| Input | n | gapped RTL | clean model |", "|---|---|---|---|"]
    L += [f"| {k} | {v['n']} | {v['gapped_rtl_M'][0]:.3f}-{v['gapped_rtl_M'][1]:.3f} | "
          f"{v['clean_model_M'][0]:.3f}-{v['clean_model_M'][1]:.3f} |" for k, v in res["cycles_by_input"].items()]
    L += ["", "## Critical path and double buffering (analytical)", "",
          f"Critical-path class counts (38): {summ['class_counts']}; disagreements with the lower-bound rule: "
          f"{len(summ['class_disagreements'])} {summ['class_disagreements']}", "",
          "| Case | Tiles | Stream share of critical path | Crit. class | LB class | Tiles waiting for stream | Passes waiting for core | LB / N / UB | Single-buffer +% |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in res["m4g38"] + [{"case": "board:" + b["name"], "clean_model": b["model"]} for b in res["board7"]]:
        c = r["clean_model"]
        L.append(f"| {r['case']} | {c['n_tiles']} | {100 * c['crit_stream_share']:.1f} % | {c['crit_class']} | {c['lb_class']} | "
                 f"{c['tiles_waiting_for_stream']} | {c['passes_waiting_for_core']} | "
                 f"{max(c['lb_stream'], c['lb_core']):,.0f} / {c['frame']:,.0f} / {c['ub']:,.0f} | {c['double_buffer_gain_pct']:.1f} |")
    L += ["", "## Hardware metrics on the board (core resources from the board design split)", "",
          "| Config | f MHz | net MMAC | GOPS | peak GOPS | MAC util % | stream busy % | core busy % | lane eff % | GOPS/kALM | GOPS/DSP | GOPS/M20K |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for b in res["board7"]:
        m = b["metrics"]
        L.append(f"| {b['name']} | {b['clock_mhz']:.3f} | {b['net_macs'] / 1e6:.2f} | {m['gops']:.2f} | {m['peak_gops']:.1f} | "
                 f"{m['mac_util_pct']:.1f} | {m['stream_busy_pct']:.1f} | {m['core_busy_pct']:.1f} | {m['lane_eff_pct']:.1f} | "
                 f"{m['gops_per_kalm']:.2f} | {m['gops_per_dsp']:.3f} | {m['gops_per_m20k']:.3f} |")
    L += ["", "## Source side", "",
          "| Config | Tiles | rho_in | frame buffer (Mbit) | band buffer rows | band buffer (Mbit) | streamed (Mbit/frame) |",
          "|---|---|---|---|---|---|---|"]
    for b in res["board7"]:
        c = b["model"]
        L.append(f"| {b['name']} | {c['n_tiles']} | {c['reread']:.3f} | {c['frame_bits'] / 1e6:.3f} | {c['band_rows']} | "
                 f"{c['band_bits'] / 1e6:.3f} | {c['words_streamed'] * c['word_bits'] / 1e6:.3f} |")
    L += ["", "## Board resource split", "",
          "| Config | total M20K | core | harness | JTAG+debug | total ALM | core | harness | JTAG+debug |", "|---|---|---|---|---|---|---|---|---|"]
    for b in res["board7"]:
        q = b["resources"]
        L.append(f"| {b['name']} | {q['total_m20k']} | {q['accel_m20k']} | {q['harness_m20k']} | {q['jtag_debug_m20k']} | "
                 f"{q['total_alm']:,} | {q['accel_alm']:,.0f} | {q['harness_alm']:,.0f} | {q['jtag_debug_alm']:,.0f} |")
    (OUT / "cycle_model.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
