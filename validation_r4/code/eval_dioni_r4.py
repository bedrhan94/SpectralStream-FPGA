"""
R4 Dioni-val evaluation of the new E7 / E9 models (protocol 03, E7). Mirrors V3/scripts/hyrank_eval.py evaluate():
integer models rebuilt from qat.pt (w4a6) and checked against the accuracy their own QAT job reported; float
predictions of the same (FP32-code) parent; native-input float models evaluated on the hyrank_nativeF_b16 inputs.
Loukia is never read.

  eval_dioni_r4.py --group F_pw16 | Xp_dense   (r4c: float + W4A6, seeds 5-9)
  eval_dioni_r4.py --group native (r4c FP32-native(F) dense / fsvd8 / pw16, seeds 5-9)
-> results/ml/preds/<cfg>_s<k>.npz (int_pred / float_pred), results/ml/eval_<group>.json
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

R4 = Path(os.environ["R4_ROOT"])
V3 = Path(os.environ["SATX_V3_ROOT"])
SATX = Path(os.environ["SATX_ROOT"])
sys.path[:0] = [str(R4 / "code"), str(V3 / "02_Software"), str(V3 / "scripts"), str(SATX / "scripts")]
SEEDS = [5, 6, 7, 8, 9]
GROUPS = {"F_pw16": [("F_pw16", "F", "pw16", "w4a6")], "Xp_dense": [("Xp_dense", "Xp", "dense", "w4a6")],  # one dataset per process
          "native": [("NF_dense", "NF", "dense", None), ("NF_fsvd8", "NF", "fsvd8", None), ("NF_pw16", "NF", "pw16", None)],
          "pca": [("PCA_dense", "PCA", "dense", None)]}
VARS = {"F": "hyrank_global_max_b8", "Xp": "hyrank_perband_mse6_b6", "NF": "hyrank_nativeF_b16", "PCA": "hyrank_pca30_b16"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", choices=list(GROUPS), required=True)
    a = ap.parse_args()
    import r4_train
    r4_train.install()
    import hyrank_run
    hyrank_run.install()
    import torch
    import hyrank
    from hyrank_eval import metrics
    from final_eval import integer_model
    from integer_reference.orig_pipeline import install, pipeline_root
    out_p = R4 / "results/ml/preds"
    out_p.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    res = {"group": a.group, "evaluated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "per_seed": {}, "checks": []}
    for name, v, stem, qat in GROUPS[a.group]:
        ds = VARS[v]
        install(ds)
        from flow.quant import N_CAL, int_forward
        import flow.qat as Q
        data = hyrank.load(ds, dev)
        x, y = data["val"]
        y_np = y.cpu().numpy()
        x_cal = data["train"][0][:N_CAL]
        root = pipeline_root(ds) / "runs"
        for k in SEEDS:
            run = f"r4c_{v}_{stem}_f16_s{k}_e075"
            m = {}
            with torch.no_grad():
                if qat is not None:
                    q, reported, model = integer_model(ds, run, qat, x_cal)
                    ip = torch.cat([int_forward(q, x[i:i + 512]).argmax(1) for i in range(0, len(x), 512)]).cpu().numpy()
                    m = metrics(ip, y_np)
                    ok = abs(m["oa"] - reported) < 0.5 / len(y_np)
                    res["checks"].append({"config": name, "seed": k, "reported": reported, "rebuilt": m["oa"], "match": ok})
                    if not ok:
                        raise SystemExit(f"{name} s{k}: rebuilt {m['oa']} != reported {reported}")
                else:
                    model, _ = Q.load_run(f"runs/{run}")
                    ip = None
                model = model.to(dev).eval()
                fp = torch.cat([model(x[i:i + 512].float()).argmax(1) for i in range(0, len(x), 512)]).cpu().numpy()
            fm = metrics(fp, y_np)
            rec = {**({k2: v2 for k2, v2 in m.items()} if m else {}), "float_oa": fm["oa"], "float_aa": fm["aa"],
                   "float_macro_f1": fm["macro_f1"], "float_per_class_f1": fm["per_class_f1"], "float_confusion": fm["confusion"],
                   "float_result_json": json.loads((root / run / "result.json").read_text())["final_val_acc"]}
            np.savez_compressed(out_p / f"{name}_s{k}.npz", float_pred=fp.astype(np.uint8),
                                **({"int_pred": ip.astype(np.uint8)} if ip is not None else {}))
            res["per_seed"].setdefault(name, {})[k] = rec
            print(f"{name} s{k}: int {m.get('oa')} float {fm['oa']:.4f}", flush=True)
    (R4 / "results/ml" / f"eval_{a.group}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
