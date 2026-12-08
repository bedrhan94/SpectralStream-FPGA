"""
Campaign job lists from the registered case sets (protocol 03, sections E1-E5) -> status/jobs_<name>.json, then
`campaign.py add`. Only packed cases get jobs (packer refusals are results already).
  make_jobs.py hw      vbuild, clean run, compiles (seed 1; registered extra seeds)
  make_jobs.py e2      E2 arrival / stall matrix (48 runs per workload)
  make_jobs.py e3r     E3 rate runs (periodic rho 0.5 and 0.25 for arms D and E)
"""
import json
import os
import sys
from pathlib import Path

R4 = Path(os.environ["R4_ROOT"])
PY = [str(R4 / "code/r4x"), "py"]
RUN = str(R4 / "code/run_m4_r4.py")
QRT = str(R4 / "code/quartus_m4_r4.py")
EXTRA_SEEDS = {**{c: [2, 3] for c in ("e1_03", "e1_04", "e1_12", "e1_27", "e1_29", "e1_30")},
               "e3_r128K2_E": [2, 3], "e3_r128K2_D": [2, 3]}
NIMG = {"e5_r64K2_E": 4, "e3_r64K6_E": 4, "e3_r64K6_D": 4, "e3_r64K6_C": 4}
E2_PACKS = {"hyK2": "e3/e3_hyK2_C", "hyK6": "e2/e2_hyK6", "so2sat": "e2/e2_so2sat", "eur": "e3/e3_eur_E",
            "syn202x64": "e2/e2_syn202x64", "r64K2": "e5/e5_r64K2_E"}


def packed(set_name):
    pr = json.loads((R4 / "results/predictions" / f"{set_name}.json").read_text())
    return [r for r in pr["records"] if r["status"] == "packed"]


def hw_jobs():
    jobs = []
    for s in ("e1", "e3", "e4v", "e5", "e2"):
        for r in packed(s):
            cid, pack = r["id"], str(R4 / "sims" / s / r["id"])
            big = r["prediction"]["input_shape"][1] >= 128
            jobs.append({"id": f"vb.{cid}", "queue": "sim", "group": s, "est_sec": 240, "cmd": PY + [RUN, "vbuild", "--pack", pack]})
            jobs.append({"id": f"cl.{cid}", "queue": "sim", "group": s, "deps": [f"vb.{cid}"], "est_sec": 600 if big else 120,
                         "cmd": PY + [RUN, "clean", "--pack", pack, "--n", str(NIMG.get(cid, 2))]})
            if s == "e2":
                continue  # E2-only packs are simulation workloads (their configurations were compiled before)
            for seed in [1] + EXTRA_SEEDS.get(cid, []):
                jobs.append({"id": f"q.{cid}.s{seed}", "queue": "quartus", "group": s, "deps": [f"cl.{cid}"] +
                             ([f"q.{cid}.s1"] if seed != 1 else []), "est_sec": 900 if big else 500,
                             "cmd": PY + [QRT, "--pack", pack, "--qtag", s, "--seeds", str(seed), "--jobs", "1",
                                          "--threads", "4", "--keep_qdb"]})
    return jobs


def e2_jobs():
    jobs = []
    for wid, rel in E2_PACKS.items():
        pack = str(R4 / "sims" / rel)
        cid = Path(rel).name
        runs = [("per", {"kind": "periodic", "rho": r}, {"kind": "none"}) for r in (0.1, 0.25, 0.5, 0.75, 1.0)]
        for kind, tag in (("bernoulli", "ber"), ("bursty", "bur")):
            runs += [(f"{tag}{sd}", {"kind": kind, "rho": r, "seed": sd, "burst": 64}, {"kind": "none"})
                     for r in (0.1, 0.25, 0.5, 0.75) for sd in (1, 2, 3)]
        runs += [("clu", {"kind": "clustered", "rho": r}, {"kind": "none"}) for r in (0.1, 0.25, 0.5, 0.75)]
        for r in (0.5, 1.0):
            runs += [(f"per_sb{sd}", {"kind": "periodic", "rho": r}, {"kind": "bernoulli", "p": 0.2, "seed": sd}) for sd in (1, 2, 3)]
            runs += [(f"per_sbu{sd}", {"kind": "periodic", "rho": r}, {"kind": "bursty", "p": 0.2, "burst": 32, "seed": sd}) for sd in (1, 2, 3)]
        runs += [(f"ber{sd}_sb{sd}", {"kind": "bernoulli", "rho": 0.5, "seed": sd}, {"kind": "bernoulli", "p": 0.2, "seed": sd}) for sd in (1, 2, 3)]
        for tag, arr, st in runs:
            name = f"e2_{tag}_r{arr['rho']}"
            jobs.append({"id": f"e2.{wid}.{tag}.r{arr['rho']}", "queue": "sim", "group": "e2", "deps": [f"cl.{cid}"],
                         "est_sec": 300, "cmd": PY + [RUN, "sim", "--pack", pack, "--run", name,
                                                      "--cfg", json.dumps({"n_images": 1, "arrival": arr, "stall": st})]})
    return jobs


def e3r_jobs():
    jobs = []
    for r in packed("e3"):
        if r["mode"] != "tile":
            continue
        pack = str(R4 / "sims/e3" / r["id"])
        for rho in (0.5, 0.25):
            jobs.append({"id": f"e3r.{r['id']}.r{rho}", "queue": "sim", "group": "e3", "deps": [f"cl.{r['id']}"],
                         "est_sec": 600, "cmd": PY + [RUN, "sim", "--pack", pack, "--run", f"e3_per_r{rho}",
                                                      "--cfg", json.dumps({"n_images": 1, "arrival": {"kind": "periodic", "rho": rho},
                                                                           "stall": {"kind": "none"}})]})
    return jobs


if __name__ == "__main__":
    which = sys.argv[1]
    jobs = {"hw": hw_jobs, "e2": e2_jobs, "e3r": e3r_jobs}[which]()
    out = R4 / "status" / f"jobs_{which}.json"
    out.write_text(json.dumps(jobs, indent=1))
    print(which, len(jobs), "jobs ->", out)
