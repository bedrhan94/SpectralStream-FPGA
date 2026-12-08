"""
Build a registered case set (exports + packs + frozen-model predictions); no simulation, no synthesis.

  build_set.py --set <name> --cases <cases.json> [--procs 8]

cases.json: [{"id", "export": <dir>} or {"id", "syn": {c, h, body, stem, config, in_bits}}, "mode", "tf", "buffers",
             "group", "why"}]
-> exports/<set>/<syn export>/ (make_synthetic_cd.py, random weights seed 0), sims/<set>/<id>/ (packer output and RTL
   snapshot), results/predictions/<set>.json (memory incl. per-array placement, cycles at rho in RHOS, m4.json sha256).
A case the packer refuses is recorded with its error (it stays in the set as a refused configuration).
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
R4 = HERE.parent
CD = Path(os.environ["SATX_CD_ROOT"])
sys.path.insert(0, str(HERE))
RHOS = (1.0, 0.75, 0.5, 0.25, 0.1)
BODY = {"f16": (16, ""), "f24e": (24, "s8.s16.s16.s16.f24.s16"), "f32": (32, "")}


def syn_name(s):
    return f"r4syn_c{s['c']}x{s['h']}_{s['body']}_{s['stem']}_{s['config']}_b{s['in_bits']}"


def make_syn(args):
    s, out = args
    if (out / "model.json").exists():
        return {"export": str(out), "status": "exists"}
    f, layers = BODY[s["body"]]
    cmd = [os.environ["SATX_PY"], str(CD / "03_RTL/make_synthetic_cd.py"), "--c", str(s["c"]), "--h", str(s["h"]),
           "--filters", str(f), "--stem", s["stem"], "--config", s["config"], "--in_bits", str(s["in_bits"]),
           "--seed", "0", "--out", str(out)] + (["--layers", layers] if layers else [])
    r = subprocess.run(cmd, capture_output=True, text=True)
    return {"export": str(out), "status": "ok" if r.returncode == 0 else "failed", "rc": r.returncode,
            "tail": (r.stdout + r.stderr)[-600:]}


def pack_one(args):
    case, export, set_name = args
    import predict_r4 as PR
    from run_m4_r4 import do_pack
    out = R4 / "sims" / set_name / case["id"]
    rec = {"id": case["id"], "export": str(export), "mode": case["mode"], "tf": case["tf"],
           "buffers": case.get("buffers", 2), "group": case.get("group", ""), "why": case.get("why", "")}
    try:
        info = do_pack(export, case["tf"], case["mode"], case.get("buffers", 2), out)
        pr = PR.predict_pack(out, RHOS)
        rec.update(status="packed", m4_json_sha256=info["m4_json_sha256"], prediction=pr)
    except Exception as e:  # noqa: BLE001
        rec.update(status="refused_by_packer", error=repr(e)[:400])
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True)
    ap.add_argument("--cases", required=True)
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--gen_procs", type=int, default=1, help="synthetic generations at once (a 270 x 128^2 one peaked at 62 GB RSS)")
    a = ap.parse_args()
    cases = json.loads(Path(a.cases).read_text())
    syn = {}
    for c in cases:
        if "syn" in c:
            syn[syn_name(c["syn"])] = c["syn"]
    edir = R4 / "exports" / a.set
    edir.mkdir(parents=True, exist_ok=True)
    with Pool(a.gen_procs) as p:
        gen = p.map(make_syn, [(s, edir / n) for n, s in syn.items()])
    failed = {Path(g["export"]).name: g for g in gen if g["status"] == "failed"}
    jobs = []
    for c in cases:
        if "syn" in c:
            n = syn_name(c["syn"])
            if n in failed:
                continue
            jobs.append((c, edir / n, a.set))
        else:
            jobs.append((c, Path(c["export"]), a.set))
    with Pool(a.procs) as p:
        recs = p.map(pack_one, jobs)
    recs += [{"id": c["id"], "status": "export_generation_failed", "detail": failed[syn_name(c["syn"])]}
             for c in cases if "syn" in c and syn_name(c["syn"]) in failed]
    out = R4 / "results/predictions" / f"{a.set}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"set": a.set, "cases_file_sha256": hashlib.sha256(Path(a.cases).read_bytes()).hexdigest(),
                               "rhos": RHOS, "records": sorted(recs, key=lambda r: r["id"])}, indent=1, default=str))
    for r in sorted(recs, key=lambda r: r["id"]):
        if r["status"] == "packed":
            m = r["prediction"]["memory"]
            print(f"{r['id']:10s} {r['mode']:4s} tf{r['tf']:<3d} b{r['buffers']} tiles {r['prediction']['n_tiles']:3d} "
                  f"M20K point {m['m20k_point']:4d} upper {m['m20k_upper']:4d} feasible {m['feasible_pred']} "
                  f"nearROM {m['roms_within_16_of_threshold']} cyc {r['prediction']['cycles'][0]['frame_pred']:.0f}")
        else:
            print(f"{r['id']:10s} {r['status']} {str(r.get('error') or r.get('detail', ''))[:200]}")


if __name__ == "__main__":
    main()
