"""
Enqueues the five-arm pipeline of one dataset (STAGE1_PROTOCOL.md) with dependencies:

  A  PTQ w8a8 (flow.quant)                         on F1 resnet8_f16_s{k}                 -> export f16_s{k}_w8a8
  B  QAT w4a6 (flow.qat)                           on F1                                  -> f16_s{k}_w4a6_qat
  C  flow.hawq (F1 seed 0) -> flow.mixed 0.80 hawq -> QAT w6a6 + derived bits, tag hq0.80 -> f16_s{k}_w6a6_hq0.80_qat
  D  QAT w4a6                                      on F2 resnet8_f24_spatial0.305_m8_s{k}  -> f24_spatial0.305_m8_s{k}_w4a6_qat
  Et QAT w4a6 (E-transfer control)                 on F3 resnet8_f24_Ls8.s8.f16.s16.s40.s32_s{k}
  E  selector driver (selector_geo.py all) on F4 resnet8_f24_s{0,1,2}; budget = arm D's cycles at this input
     size from the selector's own (shape-patched) cost model, window scaled 8000 x B / 152424

  scripts/satx arms enqueue --dataset eurosat_rgb --prefix rgb [--seeds 0,1,2,3,4]
  scripts/satx arms enqueue_c --dataset eurosat_rgb --prefix rgb   (run by the queue after flow.mixed)
"""
import argparse
import json
import os
import sys
from pathlib import Path

from integer_reference.orig_pipeline import export_root, install, load_queue, pipeline_root

SATX = Path(os.environ["SATX_ROOT"])
RUNS = {"f16": "resnet8_f16", "f24u": "resnet8_f24_spatial0.305_m8", "f24t": "resnet8_f24_Ls8.s8.f16.s16.s40.s32",
        "f24d": "resnet8_f24"}
EXPN = {"f16": "f16", "f24u": "f24_spatial0.305_m8", "f24t": "f24_Ls8.s8.f16.s16.s40.s32"}
D_SPEC = "s8.s8.s8.s24.s24.s48"


def fid(prefix, arch, k):
    return f"{prefix}.float.{RUNS[arch]}_s{k}"


def qat_job(prefix, ds, arm, arch, k, extra=(), tag=""):
    exp = export_root(ds) / (f"{EXPN[arch]}_s{k}_" + ("w6a6" if arm == "C" else "w4a6") + (f"_{tag}" if tag else "") + "_qat")
    cfg = "w6a6" if arm == "C" else "w4a6"
    return {"id": f"{prefix}.arm{arm}.{exp.name}", "priority": 25, "deps": [fid(prefix, arch, k)],
            "cmd": ["pipe", "qat", "--dataset", ds, "--run", f"runs/{RUNS[arch]}_s{k}", "--config", cfg, "--epochs", "30",
                    *extra, *(["--tag", tag] if tag else []), "--export", str(exp)], "group": f"{prefix}.arms"}


def enqueue(a):
    install(a.dataset)
    import flow.select as S
    seeds = [int(s) for s in a.seeds.split(",")]
    P, ds = a.prefix, a.dataset
    B = S.cost(24, D_SPEC)["cycles"]
    W = round(8000 * B / 152424)
    jobs, prev = [], None
    for k in seeds:
        exp = export_root(ds) / f"f16_s{k}_w8a8"
        j = {"id": f"{P}.armA.{exp.name}", "priority": 25, "deps": [fid(P, "f16", k)] + ([prev] if prev else []),
             "cmd": ["pipe", "quant", "--dataset", ds, "--runs", f"runs/{RUNS['f16']}_s{k}", "--configs", "w8a8",
                     "--export", str(exp)], "group": f"{P}.arms", "note": "chained: flow.quant merges quant_val.json"}
        jobs.append(j)
        prev = j["id"]
        jobs.append(qat_job(P, ds, "B", "f16", k))
        jobs.append(qat_job(P, ds, "D", "f24u", k))
        jobs.append(qat_job(P, ds, "Et", "f24t", k))
    jobs.append({"id": f"{P}.armC.hawq", "priority": 15, "deps": [fid(P, "f16", 0)], "group": f"{P}.arms",
                 "cmd": ["pipe", "hawq", "--dataset", ds, "--runs", f"runs/{RUNS['f16']}_s0"]})
    jobs.append({"id": f"{P}.armC.mixed", "priority": 15, "deps": [f"{P}.armC.hawq"], "gpu": False, "group": f"{P}.arms",
                 "cmd": ["pipe", "mixed", "--dataset", ds, "--run", f"runs/{RUNS['f16']}_s0", "--budgets", "0.8",
                         "--sens_kind", "hawq"]})
    jobs.append({"id": f"{P}.armC.enqueue", "priority": 15, "deps": [f"{P}.armC.mixed"], "gpu": False,
                 "group": f"{P}.arms", "cmd": ["arms", "enqueue_c", "--dataset", ds, "--prefix", P, "--seeds", a.seeds]})
    jobs.append({"id": f"{P}.selector", "priority": 30, "gpu": False, "group": f"{P}.selector",
                 "deps": [fid(P, "f24d", k) for k in (0, 1, 2)],
                 "cmd": ["selector", "all", "--dataset", ds, "--budget", str(B), "--window", str(W)],
                 "note": f"budget = arm D cycles {B}, window {W}"})
    q = load_queue()
    with q.locked() as qq:
        added = [j["id"] for j in jobs if q.add_job(qq, j)]
    print(f"budget {B}, window {W}; added {len(added)} of {len(jobs)} jobs")
    print(q.start_scheduler())


def enqueue_c(a):
    install(a.dataset)
    root = pipeline_root(a.dataset)
    row = next(r for r in json.loads((root / "runs" / "analysis" / "mixed_resnet8_f16_s0_hawq.json").read_text())["rows"]
               if abs(r["budget"] - 0.8) < 1e-9)
    extra = (["--wbits", row["wbits"]] if row["wbits"] else []) + (["--abits", row["abits"]] if row["abits"] else [])
    jobs = [qat_job(a.prefix, a.dataset, "C", "f16", int(k), extra, tag="hq0.80") for k in a.seeds.split(",")]
    for j in jobs:
        j["note"] = f"bits from mixed_resnet8_f16_s0_hawq.json budget 0.80: wbits={row['wbits']!r} abits={row['abits']!r}"
    q = load_queue()
    with q.locked() as qq:
        added = [j["id"] for j in jobs if q.add_job(qq, j)]
    print(f"arm C bits: wbits={row['wbits']!r} abits={row['abits']!r}; added {len(added)} jobs")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["enqueue", "enqueue_c"])
    p.add_argument("--dataset", required=True)
    p.add_argument("--prefix", required=True)
    p.add_argument("--seeds", default="0,1,2,3,4")
    a = p.parse_args()
    (enqueue if a.cmd == "enqueue" else enqueue_c)(a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
