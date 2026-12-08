"""
R4 Phase 10: exhaustive enumeration of the tile-geometry search space with the FROZEN models (no synthesis, no
simulation). For each workload (export) and each point of
    mode in {tile, full} x tf in {2, ..., H_f} x buffers in {2, 1} (buffers only matters in tile mode with > 1 tile)
the real packer (netgen_m4_r4) is run and the frozen models give:
    M20K point estimate and conditional upper estimate (core-only), predicted frame cycles at offered input rate rho,
    input words streamed per frame (with halo re-reads), re-read factor, source-side storage (bits of the row band a
    raster-order source must hold so that tiles can be re-read: 0 for a single raster pass = full mode or one tile),
    rho_5 = smallest rho (grid 0.05) whose predicted latency is within 5 % of the latency at rho = 1.
Search space note: tile shapes are the packer's square tf x tf tiles of the final map (last row / column clipped);
nothing outside this discrete space is evaluated, so no result is called optimal outside it.

Optimisation problem (defined before enumeration; R4 protocol E4):
    minimise L(c; rho) subject to M20K_point(c) <= 353 (device) and storage(c) <= S_max,
    for rho in {1, 0.5, 0.25} and S_max in {0 (raster stream, no re-read), unlimited (row band allowed)}.
Reference points per workload: untiled (full mode, one tile); fixed geometries used so far (tf 8 and 16,
tile mode, two buffers); memory-minimising feasible point; latency-minimising feasible point; balanced point
= argmin over feasible points of L / L_min + M / M_min (both minima over the feasible set at rho = 1).
Pareto frontier: non-dominated feasible points in (M20K point, L at rho = 1, words streamed).
"""
import argparse
import json
import shutil
import sys
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import predict_r4 as PR  # noqa: E402

RHOS = (1.0, 0.75, 0.5, 0.25, 0.1)


def one(job):
    export, mode, tf, buffers, tmp = job
    from netgen_m4_r4 import build_m4
    d = Path(tmp) / f"{Path(export).name}_{mode}_tf{tf}_b{buffers}"
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    try:
        mj = build_m4(Path(export), d, tf, mode, 4, buffers)
        (d / "pack_info.json").write_text(json.dumps({"export": str(export)}))
        meta, _ = PR.A.load_meta(export)
        mem = PR.memory(mj["params"])
        cyc = {r: PR.cycles(mj, meta, r) for r in [x / 20 for x in range(1, 21)]}
        p = mj["params"]
        crops = [pp["crop"] for pp in mj["passes"]]
        band_rows = max(c[1] - c[0] for c in crops)
        storage = band_rows * mj["input_shape"][2] * p["NG"] * 8 * p["IN_W"] if (mode == "tile" and mj["n_tiles"] > 1) else 0
        L1 = cyc[1.0]["frame_pred"]
        rho5 = min(r for r, c in cyc.items() if c["frame_pred"] <= 1.05 * L1)
        out = {"export": Path(export).name, "mode": mode, "tf": tf, "buffers": buffers, "n_tiles": mj["n_tiles"],
               "m20k_point": mem["m20k_point"], "m20k_upper": mem["m20k_upper"], "feasible": mem["feasible_pred"],
               "words_streamed": mj["input_words_streamed"], "words_image": mj["input_words_image"],
               "reread": mj["input_words_streamed"] / mj["input_words_image"], "source_storage_bits": storage,
               "rho_5pct": rho5, **{f"L_rho{r}": cyc[r]["frame_pred"] for r in RHOS},
               "region_words": mj["region_words"], "params": {k: p[k] for k in ("REG_DEPTH", "S_DEPTH", "N_LAYERS",
                                                                                "N_PASS", "N_TILE", "H_MAX", "W_MAX")}}
    except Exception as e:  # noqa: BLE001  (a packer refusal is a result: the point is outside the supported space)
        out = {"export": Path(export).name, "mode": mode, "tf": tf, "buffers": buffers, "error": repr(e)[:300]}
    shutil.rmtree(d, ignore_errors=True)
    return out


def analyse(rows):
    res = {}
    for ex in sorted({r["export"] for r in rows}):
        pts = [r for r in rows if r["export"] == ex and "error" not in r]
        feas = [r for r in pts if r["feasible"]]
        out = {"n_points": len(pts), "n_feasible": len(feas), "n_errors": sum(1 for r in rows if r["export"] == ex and "error" in r)}
        if feas:
            Lmin = min(r["L_rho1.0"] for r in feas)
            Mmin = min(r["m20k_point"] for r in feas)
            key = lambda r: (r["mode"], r["tf"], r["buffers"])  # noqa: E731
            out["untiled"] = [key(r) for r in pts if r["mode"] == "full" and r["n_tiles"] == 1]
            out["fixed_tf8_tf16"] = [key(r) for r in pts if r["mode"] == "tile" and r["buffers"] == 2 and r["tf"] in (8, 16)]
            out["memory_min"] = key(min(feas, key=lambda r: (r["m20k_point"], r["L_rho1.0"])))
            out["balanced"] = key(min(feas, key=lambda r: (r["L_rho1.0"] / Lmin + r["m20k_point"] / Mmin, r["m20k_point"])))
            for rho in (1.0, 0.5, 0.25):
                for smax, lab in ((0, "raster"), (None, "band")):
                    cand = [r for r in feas if smax is None or r["source_storage_bits"] <= smax]
                    if cand:
                        out[f"latency_min_rho{rho}_{lab}"] = key(min(cand, key=lambda r: (r[f"L_rho{rho}"], r["m20k_point"])))
            par = []
            for r in feas:
                dom = any(o is not r and o["m20k_point"] <= r["m20k_point"] and o["L_rho1.0"] <= r["L_rho1.0"]
                          and o["words_streamed"] <= r["words_streamed"] and
                          (o["m20k_point"], o["L_rho1.0"], o["words_streamed"]) != (r["m20k_point"], r["L_rho1.0"], r["words_streamed"])
                          for o in feas)
                if not dom:
                    par.append(key(r))
            out["pareto"] = sorted(par)
        res[ex] = out
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--exports", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--procs", type=int, default=12)
    a = ap.parse_args()
    R4 = HERE.parent
    tmp = R4 / "sims/enum_tmp"
    jobs = []
    for ex in a.exports:
        meta, _ = PR.A.load_meta(ex)
        last = [n for n in meta if n.startswith("stack3.conv2")][-1]
        Hf = PR.A.out_hw(meta[last])[0]
        for tf in range(2, Hf + 1):
            jobs += [(ex, "tile", tf, 2, tmp), (ex, "tile", tf, 1, tmp), (ex, "full", tf, 2, tmp)]
    with Pool(a.procs) as pool:
        rows = pool.map(one, jobs, chunksize=1)
    rows = [r for r in rows if not (r.get("mode") == "tile" and r.get("buffers") == 1 and r.get("n_tiles") == 1)]
    Path(a.out).write_text(json.dumps({"rows": rows, "analysis": analyse(rows)}, indent=1))
    print(json.dumps(analyse(rows), indent=1)[:6000])
