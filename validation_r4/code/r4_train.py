"""
R4 training wrapper (protocol 03, E7): runs the UNCHANGED V3 HyRANK runner (02_Software/hyrank_run.py: train | pipe)
after installing one R4-only, process-local loader variant:

  hyrank_nativeF_b16 : Dioni train / val patches as float32 values of the F calibration map
                       (v - lo) * 255 / (hi - lo) with the train-region parameters of input_params.json["global_max"],
                       WITHOUT rounding or clipping (no input quantization).
  hyrank_pca30_b16   : (E8 PCA-CNN baseline) per-pixel PCA, 30 components, fitted on the per-band standardised
                       train-region pixels only (train-region mean / std; results/ml/pca30.npz), as float32 patches.
  Every other dataset name is untouched.

  r4x py code/r4_train.py train --dataset hyrank_nativeF_b16 --exp_id r4c_NF_dense_f16_s5 --stem dense --seed 5 ...
Loukia is not reachable (the variant only builds the Dioni train and val splits, like hyrank.load).
"""
import json
import os
import sys
from pathlib import Path

V3 = Path(os.environ["SATX_V3_ROOT"])
sys.path.insert(0, str(V3 / "02_Software"))
import hyrank  # noqa: E402
import numpy as np  # noqa: E402

NATIVE = "hyrank_nativeF_b16"
PCA = "hyrank_pca30_b16"
R4 = Path(os.environ.get("R4_ROOT", V3 / "18_R4_Final_Scientific_Validation"))


def train_region_mask(W):
    split = json.loads((hyrank.C / "split.json").read_text())
    assert split["grid"] == "cols64" and split["rows"] == 1
    return ~np.isin(np.arange(W) // split["block_cols"], split["val_blocks"])


def pca30():
    """PCA (30 components) of the standardised TRAIN-region pixels; cached in results/ml/pca30.npz"""
    f = R4 / "results/ml/pca30.npz"
    if f.exists():
        z = np.load(f)
        return z["mu"], z["sd"], z["comp"], z["mean_z"]
    x16 = np.load(hyrank.C / "dioni_x.npy").astype(np.float64)
    tr = x16[:, train_region_mask(x16.shape[1]), :].reshape(-1, x16.shape[2])
    mu, sd = tr.mean(0), tr.std(0)
    zt = (tr - mu) / sd
    mean_z = zt.mean(0)
    _, _, vt = np.linalg.svd(zt - mean_z, full_matrices=False)
    comp = vt[:30]
    f.parent.mkdir(parents=True, exist_ok=True)
    np.savez(f, mu=mu, sd=sd, comp=comp, mean_z=mean_z, n_pixels=len(tr))
    return mu, sd, comp, mean_z


def pca_scene():
    mu, sd, comp, mean_z = pca30()
    x16 = np.load(hyrank.C / "dioni_x.npy").astype(np.float64)
    return ((((x16 - mu) / sd) - mean_z) @ comp.T).astype(np.float32)


def native_scene():
    params = json.loads((hyrank.C / "input_params.json").read_text())["params"]["global_max"]
    lo = np.array([p[0] for p in params], np.float64)
    hi = np.array([p[1] for p in params], np.float64)
    x16 = np.load(hyrank.C / "dioni_x.npy").astype(np.float64)
    return ((x16 - lo) * 255.0 / (hi - lo)).astype(np.float32)


def install():
    import torch
    orig, orig_info = hyrank.load, hyrank.info

    def info(dataset):
        d = orig_info(dataset)
        if dataset == PCA:
            d["shape"] = (30, hyrank.P, hyrank.P)
        return d
    hyrank.info = info

    def load(dataset, device="cpu"):
        if dataset not in (NATIVE, PCA):
            return orig(dataset, device)
        sc = native_scene() if dataset == NATIVE else pca_scene()
        out = {}
        for split in ("train", "val"):
            yx = np.load(hyrank.C / f"{split}_yx.npy")
            y = np.load(hyrank.C / f"{split}_y.npy").astype(np.int64)
            out[split] = (torch.from_numpy(hyrank.patches(sc, yx)).to(device), torch.from_numpy(y).to(device))
        return out
    hyrank.load = load


if __name__ == "__main__":
    install()
    import hyrank_run
    sys.argv = [str(V3 / "02_Software/hyrank_run.py")] + sys.argv[1:]
    hyrank_run.main()
