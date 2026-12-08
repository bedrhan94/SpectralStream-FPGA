"""
R4 protocol freeze (Gate A). Writes 05_PREDICTIONS_PRE_SYNTHESIS.csv and results/predictions/per_array_predictions.csv,
copies every frozen file into protocol/frozen_v1/ (mode 0444) and records sha256 values in 04_R4_FREEZE.json.
Refuses to run twice (an existing 04_R4_FREEZE.json is never overwritten; changes are amendments).
  freeze_r4.py freeze | verify
"""
import csv
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

R4 = Path(os.environ["R4_ROOT"])
FZ = R4 / "04_R4_FREEZE.json"
SNAP = R4 / "protocol/frozen_v1"
SETS = ("e1", "e3", "e4v", "e5", "e2")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def frozen_files():
    pats = ["00_RESEARCH_INVENTORY.md", "01_R4_RESEARCH_QUESTIONS.md", "02_EXPERIMENT_DEPENDENCY_MAP.md", "03_R4_PROTOCOL.md",
            "05_PREDICTIONS_PRE_SYNTHESIS.csv", "06_CAMPAIGN_RESOURCE_PLAN.md", "protocol/cases_*.json", "protocol/*.md", "code/*.py",
            "code/*.sv", "code/*.json", "code/r4x", "code/r4_env.sh", "code/frozen_models/*.py",
            "results/predictions/*.json", "results/predictions/per_array_predictions.csv", "results/e4/tile_enum.json",
            "exports/real/*/model.json", "provenance/R4_TOOLS_SHA256.json"]
    out = []
    for p in pats:
        out += sorted(x for x in R4.glob(p) if x.is_file())
    return out


def predictions_csv():
    rows, arr = [], []
    for s in SETS:
        d = json.loads((R4 / "results/predictions" / f"{s}.json").read_text())
        for r in d["records"]:
            base = {"set": s, "id": r["id"], "group": r.get("group", ""), "status": r["status"],
                    "export": Path(r.get("export", "")).name, "mode": r.get("mode"), "tf": r.get("tf"),
                    "buffers": r.get("buffers"), "why": r.get("why", "")}
            if r["status"] != "packed":
                rows.append({**base, "error": r.get("error") or r.get("detail")})
                continue
            p = r["prediction"]
            m = p["memory"]
            cyc = {c["rho"]: c for c in p["cycles"]}
            rows.append({**base, "input_shape": "x".join(map(str, p["input_shape"])), "n_tiles": p["n_tiles"],
                         "m20k_point": m["m20k_point"], "m20k_upper": m["m20k_upper"], "feasible_pred": m["feasible_pred"],
                         "margin_blocks": m["margin_blocks"], "n_arrays_m20k": m["n_arrays_m20k"],
                         "roms_near_threshold": ";".join(m["roms_within_16_of_threshold"]),
                         **{f"cycles_rho{k}": v["frame_pred"] for k, v in sorted(cyc.items())},
                         "cycles_rho1_other_buffering": cyc[1.0]["frame_pred_other_buffering"],
                         "words_streamed": cyc[1.0]["words_streamed"], "reread": cyc[1.0]["reread"],
                         "m4_json_sha256": r["m4_json_sha256"]})
            for a in m["arrays"]:
                arr.append({"set": s, "id": r["id"], **{k: a[k] for k in ("unit", "name", "depth", "width", "cls", "pred_place",
                                                                            "b_slice", "b_max", "b_min", "rom_margin")}})
    for path, data in ((R4 / "05_PREDICTIONS_PRE_SYNTHESIS.csv", rows), (R4 / "results/predictions/per_array_predictions.csv", arr)):
        keys = list(dict.fromkeys(k for r in data for k in r))
        with open(path, "w", newline="") as fh:
            w = csv.DictWriter(fh, keys)
            w.writeheader()
            w.writerows(data)
    return len(rows), len(arr)


def freeze():
    assert not FZ.exists(), "04_R4_FREEZE.json exists: the freeze is never overwritten (use an amendment)"
    n, na = predictions_csv()
    files = frozen_files()
    SNAP.mkdir(parents=True, exist_ok=False)
    rec = {}
    for f in files:
        rel = str(f.relative_to(R4))
        dst = SNAP / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, dst)
        os.chmod(dst, 0o444)
        rec[rel] = sha(f)
    out = {"protocol": "03_R4_PROTOCOL.md version 1", "frozen_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "n_prediction_rows": n, "n_per_array_rows": na, "snapshot": str(SNAP.relative_to(R4)), "files": rec,
           "notes": ["No R4 simulation (other than the tool-test pack sims/tooltest), synthesis, training or evaluation of a "
                     "registered case had been run when this file was written.",
                     "Amendments are recorded in protocol/AMENDMENTS.json (date, reason, hashes); this file and the frozen predictions never change."],
           "amendments": []}
    FZ.write_text(json.dumps(out, indent=1))
    os.chmod(FZ, 0o444)
    print(f"frozen {len(rec)} files, {n} prediction rows, {na} array rows; sha256(04_R4_FREEZE.json) = {sha(FZ)}")


def verify():
    d = json.loads(FZ.read_text())
    bad = [k for k, v in d["files"].items() if sha(SNAP / k) != v]
    changed = [k for k, v in d["files"].items() if (R4 / k).exists() and sha(R4 / k) != v]
    print(json.dumps({"snapshot_ok": not bad, "bad_snapshot": bad, "working_copy_changed_since_freeze": changed,
                      "amendments": len(d.get("amendments", []))}, indent=1))


if __name__ == "__main__":
    {"freeze": freeze, "verify": verify}[sys.argv[1]]()
