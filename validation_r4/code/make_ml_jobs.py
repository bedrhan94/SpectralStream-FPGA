"""
E7 / E8 / E9 job list (protocol 03) -> status/jobs_ml.json. Commands identical to the V3 confirmation jobs
(04_Experiments/hyrank_jobs_confirm.json) except the run prefix r4c and the R4 wrapper (loader variants).
"""
import json
import os
from pathlib import Path

R4 = Path(os.environ["R4_ROOT"])
PY = [str(R4 / "code/r4x"), "py"]
C = str(R4 / "code")
VARS = {"F": "hyrank_global_max_b8", "Xp": "hyrank_perband_mse6_b6", "NF": "hyrank_nativeF_b16", "PCA": "hyrank_pca30_b16"}
FLOAT = [("F", "pw16"), ("Xp", "dense"), ("NF", "dense"), ("NF", "fsvd8"), ("NF", "pw16"), ("PCA", "dense")]
QAT = [("F", "pw16"), ("Xp", "dense")]
SEEDS = [5, 6, 7, 8, 9]


def main():
    jobs = [{"id": "ml.pca30", "queue": "cpu", "group": "e8", "est_sec": 120,
             "cmd": PY + ["-c", f"import sys; sys.path.insert(0, '{C}'); import r4_train; r4_train.pca30()"]}]
    for v, stem in FLOAT:
        for k in SEEDS:
            jid = f"ml.float.{v}_{stem}_s{k}"
            jobs.append({"id": jid, "queue": "gpu", "group": "e7" if v != "PCA" else "e8", "est_sec": 150,
                         "deps": ["ml.pca30"] if v == "PCA" else [],
                         "cmd": PY + [f"{C}/r4_train.py", "train", "--dataset", VARS[v], "--exp_id", f"r4c_{v}_{stem}_f16_s{k}",
                                      "--stem", stem, "--seed", str(k), "--filters", "16", "--epochs", "75", "--snapshots", "75",
                                      "--batch_size", "128"]})
    for v, stem in QAT:
        for k in SEEDS:
            jobs.append({"id": f"ml.qat.{v}_{stem}_s{k}", "queue": "gpu", "group": "e7", "est_sec": 200,
                         "deps": [f"ml.float.{v}_{stem}_s{k}"],
                         "cmd": PY + [f"{C}/r4_train.py", "pipe", "qat", "--dataset", VARS[v], "--run",
                                      f"runs/r4c_{v}_{stem}_f16_s{k}_e075", "--config", "w4a6", "--epochs", "30"]})
    ev = {"F_pw16": [f"ml.qat.F_pw16_s{k}" for k in SEEDS], "Xp_dense": [f"ml.qat.Xp_dense_s{k}" for k in SEEDS],
          "native": [f"ml.float.NF_{s}_s{k}" for s in ("dense", "fsvd8", "pw16") for k in SEEDS],
          "pca": [f"ml.float.PCA_dense_s{k}" for k in SEEDS]}
    for g, deps in ev.items():
        jobs.append({"id": f"ml.eval.{g}", "queue": "gpu", "group": "e7", "est_sec": 120, "deps": deps,
                     "cmd": PY + [f"{C}/eval_dioni_r4.py", "--group", g]})
    for k in SEEDS:
        jobs.append({"id": f"ml.hybridsn_s{k}", "queue": "gpu", "group": "e8", "est_sec": 300, "deps": ["ml.pca30"],
                     "cmd": PY + [f"{C}/classical_r4.py", "hybridsn", "--seed", str(k)]})
    jobs.append({"id": "ml.sklearn", "queue": "cpu", "group": "e8", "est_sec": 3600, "deps": ["ml.pca30"],
                 "cmd": PY + [f"{C}/classical_r4.py", "sklearn"]})
    jobs.append({"id": "ml.stats", "queue": "cpu", "group": "e10", "est_sec": 300,
                 "deps": ["ml.eval.F_pw16", "ml.eval.Xp_dense", "ml.eval.native"],
                 "cmd": PY + [f"{C}/stats_r4.py"]})
    (R4 / "status/jobs_ml.json").write_text(json.dumps(jobs, indent=1))
    print(len(jobs), "ml jobs")


if __name__ == "__main__":
    main()
