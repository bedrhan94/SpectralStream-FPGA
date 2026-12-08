"""E4 summary: reference points of the frozen tile enumeration (results/e4/tile_enum.json) and their validation
(E4v / E3 packs: fitter M20K from results/quartus_r4.json, clean-run cycles from results/cycles/runs.csv)."""
import csv
import json
import os
from pathlib import Path

R4 = Path(os.environ["R4_ROOT"])
en = json.loads((R4 / "results/e4/tile_enum.json").read_text())
rows = {(r["export"], r["mode"], r["tf"], r["buffers"]): r for r in en["rows"] if "error" not in r}
refused = sorted({(r["export"], r["mode"], r["tf"]) for r in en["rows"] if "error" in r})
q = json.loads((R4 / "results/quartus_r4.json").read_text()) if (R4 / "results/quartus_r4.json").exists() else []
fit = {(x["qtag"], x["case"]): x for x in q if x["seed"] == 1}
cyc = {}
if (R4 / "results/cycles/runs.csv").exists():
    for r in csv.DictReader(open(R4 / "results/cycles/runs.csv")):
        if r["run"] == "clean" and r["post_restart"] == "False":
            cyc[(r["set"], r["case"])] = int(float(r["meas"]))
packs = {}
for s in ("e3", "e4v", "e5"):
    for r in json.loads((R4 / "results/predictions" / f"{s}.json").read_text())["records"]:
        if r["status"] == "packed":
            packs[(Path(r["export"]).name, r["mode"], r["tf"], r["buffers"])] = (s, r["id"])
out = ["| Workload | point | mode / tf / buffers | tiles | M20K pred (upper) | fitter M20K | L(rho 1) pred | measured | L(rho 0.25) pred | input words | reread | source storage (Mbit) | rho_5 % |",
       "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
for ex, a in en["analysis"].items():
    pts = [("tf 8, E", ("tile", 8, 2)), ("tf 16, E", ("tile", 16, 2)), ("memory-min", tuple(a["memory_min"])),
           ("balanced", tuple(a["balanced"])), ("lat-min raster", tuple(a["latency_min_rho1.0_raster"])),
           ("lat-min band", tuple(a["latency_min_rho1.0_band"]))]
    seen = set()
    for lab, k in pts:
        r = rows.get((ex,) + k)
        if r is None or k in seen:
            continue
        seen.add(k)
        pk = packs.get((ex,) + k)
        f = fit.get(pk) if pk else None
        fm = (f.get("m20ks") if f and not f.get("error") else ("fail" if f else "")) if pk else ""
        out.append(f"| {ex} | {lab} | {k[0]} / {k[1]} / {k[2]} | {r['n_tiles']} | {r['m20k_point']} ({r['m20k_upper']}) | {fm} | "
                   f"{r['L_rho1.0']:.0f} | {cyc.get(pk, '') if pk else ''} | {r['L_rho0.25']:.0f} | {r['words_streamed']} | "
                   f"{r['reread']:.2f} | {r['source_storage_bits'] / 1e6:.2f} | {r['rho_5pct']:.2f} |")
summ = {ex: {k: v for k, v in a.items() if k != "pareto"} | {"n_pareto": len(a.get("pareto", []))} for ex, a in en["analysis"].items()}
text = "\n".join(out) + "\n\nRefused by the packer (descriptor limits): " + ", ".join(f"{e} {m} tf{t}" for e, m, t in refused) + "\n"
(R4 / "results/e4/summary.md").write_text(text)
(R4 / "results/e4/summary.json").write_text(json.dumps(summ, indent=1))
print(text)
print(json.dumps({ex: (v["n_points"], v["n_feasible"], v["n_pareto"]) for ex, v in summ.items()}))
