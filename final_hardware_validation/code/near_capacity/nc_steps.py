"""
Near-capacity execution steps (registration 1e05a73d + amendments NC-1, NC-2). Uses only the copied frozen R4 chain in
near_capacity/code (byte-identical except the NC-2 root paths).

  nc_steps.py cases                 write protocol/cases_nc.json from the registration (input of build_set.py)
  nc_steps.py verify                export hashes (model.json, model.npz) and chain hashes against the registration
  nc_steps.py gate                  after build_set: recomputed prediction == registered point and upper (per config)
  nc_steps.py vbuild|clean|compile <NCk>
                                    one R4 step for one configuration; exit 3 (skipped) if its precondition is not met
                                    (export hash mismatch, packer refusal, prediction-gate failure)
Exit codes: 0 done, 1 failed, 3 skipped (precondition not met; the reason is the last line of the log).
"""
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

NC = Path(__file__).resolve().parents[1]
V3 = NC.parents[1]
CD = V3.parent
P = NC / "protocol"
REG = json.loads((P / "NEAR_CAPACITY_PREREGISTRATION.json").read_text())
CFG = {c["id"]: c for c in REG["configurations"]}
R4X = str(NC / "code/r4x")
RES = NC / "results"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def export_path(c):
    return V3 / c["export_dir"]  # registration paths are relative to V3 (06_Exports/synthetic, 18_.../exports/real)


def cases():
    out = [{"id": c["id"], "export": str(export_path(c)), "mode": c["stem_mode"], "tf": c["tf"], "buffers": c["buffers"],
            "group": "nc", "why": c["selection_reason"]} for c in REG["configurations"]]
    f = P / "cases_nc.json"
    if f.exists():
        assert json.loads(f.read_text()) == out, "cases_nc.json differs from the registration"
    else:
        f.write_text(json.dumps(out, indent=1))
    print(f"{f} sha256 {sha(f)}")


def cases_retry(ids):
    """protocol/cases_nc_retry.json: the configurations re-packed in the one logged operational retry"""
    out = [{"id": c["id"], "export": str(export_path(c)), "mode": c["stem_mode"], "tf": c["tf"], "buffers": c["buffers"],
            "group": "nc", "why": c["selection_reason"]} for c in REG["configurations"] if c["id"] in ids]
    f = P / "cases_nc_retry.json"
    assert not f.exists(), "cases_nc_retry.json exists"
    assert all(Path(x["export"]).joinpath("model.json").exists() for x in out)
    f.write_text(json.dumps(out, indent=1))
    print(f"{f} sha256 {sha(f)}")


def verify():
    RES.mkdir(parents=True, exist_ok=True)
    rec = {"exports": {}, "chain": {}}
    for cid, c in CFG.items():
        e = export_path(c)
        got = {n: sha(e / n) for n in c["export_sha256"]}
        rec["exports"][cid] = {"export": str(e), "expected": c["export_sha256"], "got": got,
                               "ok": got == c["export_sha256"], "vectors_npz": (e / "vectors.npz").exists()}
    nc2 = json.loads((P / "AMENDMENT_NC2_TOOLPATHS.json").read_text())
    for k, v in REG["model"]["sha256"].items():
        if not k.startswith("code/"):
            continue
        p = NC / k
        if not p.exists():
            rec["chain"][k] = {"ok": False, "note": "missing"}
            continue
        g = sha(p)
        amended = nc2["files"].get(k)
        rec["chain"][k] = {"registered": v, "got": g,
                           "ok": g == v or (amended is not None and amended["before_sha256"] == v and amended["after_sha256"] == g),
                           "via_amendment_NC2": amended is not None}
    rec["all_exports_ok"] = all(x["ok"] for x in rec["exports"].values())
    rec["all_chain_ok"] = all(x["ok"] for x in rec["chain"].values())
    (RES / "nc_verify.json").write_text(json.dumps(rec, indent=1))
    print(json.dumps({"all_exports_ok": rec["all_exports_ok"], "all_chain_ok": rec["all_chain_ok"],
                      "bad": [k for k, x in {**rec["exports"], **rec["chain"]}.items() if not x["ok"]]}))
    sys.exit(0 if rec["all_chain_ok"] else 1)  # an export mismatch stops only that configuration (see precondition)


def gate():
    recs, src = {}, {}
    for s in ("nc", "nc_retry"):  # a retried configuration (logged operational retry) uses its nc_retry record
        f = RES / "predictions" / f"{s}.json"
        if f.exists():
            for r in json.loads(f.read_text())["records"]:
                recs[r["id"]], src[r["id"]] = r, s
    out = {}
    for cid, c in CFG.items():
        r = recs.get(cid)
        e = {"registered_point": c["m20k_point"], "registered_upper": c["m20k_upper"],
             "registered_feasible": c["predicted_feasible"], "pack_set": src.get(cid)}
        if r is None or r["status"] != "packed":
            e.update(packed=False, outcome="packer_refusal", packer_error=(r or {}).get("error"), gate_pass=False)
        else:
            m = r["prediction"]["memory"]
            e.update(packed=True, recomputed_point=m["m20k_point"], recomputed_upper=m["m20k_upper"],
                     recomputed_feasible=m["feasible_pred"], n_tiles=r["prediction"]["n_tiles"],
                     m4_json_sha256=r["m4_json_sha256"])
            e["gate_pass"] = (m["m20k_point"] == c["m20k_point"] and m["m20k_upper"] == c["m20k_upper"]
                              and m["feasible_pred"] == c["predicted_feasible"] and r["prediction"]["n_tiles"] == c["n_tiles"])
            if not e["gate_pass"]:
                e["outcome"] = "prediction_gate_failure"
        out[cid] = e
    (RES / "nc_gate.json").write_text(json.dumps(out, indent=1))
    for cid, e in out.items():
        print(cid, "gate", "PASS" if e["gate_pass"] else "FAIL", e.get("recomputed_point"), e.get("recomputed_upper"),
              e.get("outcome", ""))


def precondition(cid):
    v = json.loads((RES / "nc_verify.json").read_text())
    if not v["exports"][cid]["ok"]:
        print(f"SKIP {cid}: export hash mismatch")
        sys.exit(3)
    g = json.loads((RES / "nc_gate.json").read_text())[cid]
    if not g["gate_pass"]:
        print(f"SKIP {cid}: {g.get('outcome')}")
        sys.exit(3)


def step(stage, cid):
    precondition(cid)
    pack = str(NC / "sims" / json.loads((RES / "nc_gate.json").read_text())[cid].get("pack_set", "nc") / cid)
    cmd = {"vbuild": [R4X, "py", str(NC / "code/run_m4_r4.py"), "vbuild", "--pack", pack],
           "clean": [R4X, "py", str(NC / "code/run_m4_r4.py"), "clean", "--pack", pack, "--n", "2"],
           "compile": [R4X, "py", str(NC / "code/quartus_m4_r4.py"), "--pack", pack, "--qtag", "nc", "--seeds", "1",
                       "--jobs", "1", "--threads", "4", "--keep_qdb"]}[stage]
    print("$", " ".join(cmd), flush=True)
    r = subprocess.run(cmd, cwd=str(NC))
    sys.exit(r.returncode)


if __name__ == "__main__":
    a = sys.argv[1:]
    os.chdir(NC)
    if a[0] == "cases_retry":
        cases_retry(a[1].split(","))
    else:
        {"cases": cases, "verify": verify, "gate": gate}.get(a[0], lambda: step(a[0], a[1]))()
