"""
R4 E8 baselines on the Dioni train / val partition (protocol 03, E8). Dioni val is evaluated once per model and never
used for fitting or tuning; Loukia is never read.

  classical_r4.py sklearn            majority, SVM-RBF, RF, PCA+SVM (spectral), PCA+SVM (spectral-spatial)
  classical_r4.py hybridsn --seed k  3D-2D CNN on PCA-30 patches (seeds 5-9)
-> results/ml/classical.json, results/ml/preds/<model>[_s<k>].npz, results/ml/hybridsn_s<k>.json

Tuning: inner spatial validation on the train anchors only: 3 block-folds (train blocks of the cols64 grid in
ascending order, fold = rank mod 3); best mean inner OA -> refit on all train anchors -> one Dioni-val evaluation.
"""
import argparse
import itertools
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

R4 = Path(os.environ["R4_ROOT"])
V3 = Path(os.environ["SATX_V3_ROOT"])
sys.path[:0] = [str(R4 / "code"), str(V3 / "02_Software"), str(V3 / "scripts")]
import hyrank  # noqa: E402
import r4_train  # noqa: E402

OUT = R4 / "results/ml"
NCLS = 14


def data():
    x16 = np.load(hyrank.C / "dioni_x.npy").astype(np.float64)
    split = json.loads((hyrank.C / "split.json").read_text())
    d = {}
    for s in ("train", "val"):
        yx = np.load(hyrank.C / f"{s}_yx.npy")
        d[s] = (yx, np.load(hyrank.C / f"{s}_y.npy").astype(np.int64))
    return x16, split, d


def folds(yx_tr, split):
    blk = yx_tr[:, 1] // split["block_cols"]
    tb = sorted(set(blk.tolist()))
    rank = {b: i % 3 for i, b in enumerate(tb)}
    return np.array([rank[b] for b in blk])


def metrics(pred, y):
    from hyrank_eval import metrics as m
    r = m(pred, y)
    cm = np.array(r["confusion"])
    present = np.nonzero(cm.sum(1))[0]
    tp = np.diag(cm).astype(float)
    prec = np.divide(tp, cm.sum(0), out=np.zeros(len(cm)), where=cm.sum(0) > 0)
    rec = np.divide(tp, cm.sum(1), out=np.zeros(len(cm)), where=cm.sum(1) > 0)
    r["per_class_precision"] = {int(c) + 1: float(prec[c]) for c in present}
    r["per_class_recall"] = {int(c) + 1: float(rec[c]) for c in present}
    return r


def run_sklearn():
    from joblib import Parallel, delayed
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    t0 = time.time()
    x16, split, d = data()
    (yx_tr, y_tr), (yx_va, y_va) = d["train"], d["val"]
    fold = folds(yx_tr, split)
    mu, sd, comp, mean_z = r4_train.pca30()
    z = ((x16 - mu) / sd - mean_z)
    pca = z @ comp.T  # (H, W, 30)
    P, A = hyrank.P, hyrank.A

    def patch_mean(arr, yx):
        cs = np.cumsum(np.cumsum(np.pad(arr, ((1, 0), (1, 0), (0, 0))), 0), 1)
        y0, x0 = yx[:, 0] - A, yx[:, 1] - A
        y1, x1 = y0 + P, x0 + P
        return (cs[y1, x1] - cs[y0, x1] - cs[y1, x0] + cs[y0, x0]) / (P * P)

    feats = {
        "svm_spectral": lambda yx: x16[yx[:, 0], yx[:, 1]],
        "pca10_svm_spectral": lambda yx: pca[yx[:, 0], yx[:, 1], :10],
        "pca30_svm_spectral": lambda yx: pca[yx[:, 0], yx[:, 1], :30],
        "pca30_svm_spectral_spatial": lambda yx: np.concatenate([pca[yx[:, 0], yx[:, 1], :30], patch_mean(pca, yx)], 1),
        "rf_spectral": lambda yx: x16[yx[:, 0], yx[:, 1]]}
    res = {"protocol": "03_R4_PROTOCOL.md E8", "n_train": int(len(y_tr)), "n_val": int(len(y_va)),
           "inner_folds": {int(k): int((fold == k).sum()) for k in range(3)}, "models": {}}
    maj = int(np.bincount(y_tr, minlength=NCLS).argmax())
    pm = np.full(len(y_va), maj)
    res["models"]["majority_train"] = {"class": maj + 1, **metrics(pm, y_va)}
    np.savez_compressed(OUT / "preds/majority_train.npz", float_pred=pm.astype(np.uint8))

    def svc_grid(nf):
        return [{"C": c, "gamma": g / nf} for c, g in itertools.product((1, 10, 100, 1000), (0.1, 1, 10))]

    def fit_eval(model_fn, Xtr, ytr, Xte):
        m = model_fn()
        m.fit(Xtr, ytr)
        return m.predict(Xte)

    for name, f in feats.items():
        Xtr, Xva = f(yx_tr), f(yx_va)
        sc = StandardScaler().fit(Xtr)
        Xtr, Xva = sc.transform(Xtr), sc.transform(Xva)
        if name.startswith("rf"):
            grid = [{"max_features": mf, "min_samples_leaf": ml} for mf in ("sqrt", 0.3) for ml in (1, 5)]
            mk = lambda p: (lambda: RandomForestClassifier(500, random_state=0, n_jobs=8, **p))  # noqa: E731
            jobs = 2
        else:
            grid = svc_grid(Xtr.shape[1])
            mk = lambda p: (lambda: SVC(kernel="rbf", **p))  # noqa: E731
            jobs = 16
        tasks = [(gi, k) for gi in range(len(grid)) for k in range(3)]
        preds = Parallel(n_jobs=jobs)(delayed(fit_eval)(mk(grid[gi]), Xtr[fold != k], y_tr[fold != k], Xtr[fold == k])
                                      for gi, k in tasks)
        inner = np.zeros((len(grid), 3))
        for (gi, k), p in zip(tasks, preds):
            inner[gi, k] = (p == y_tr[fold == k]).mean()
        best = int(inner.mean(1).argmax())
        pv = fit_eval(mk(grid[best]), Xtr, y_tr, Xva)
        res["models"][name] = {"best": grid[best], "inner_oa": inner.mean(1).tolist(), "grid": grid, **metrics(pv, y_va)}
        np.savez_compressed(OUT / f"preds/{name}.npz", float_pred=pv.astype(np.uint8))
        print(f"{name}: best {grid[best]} inner {inner.mean(1)[best]:.4f} val OA {res['models'][name]['oa']:.4f}", flush=True)
    res["seconds"] = round(time.time() - t0)
    (OUT / "classical.json").write_text(json.dumps(res, indent=1))


def run_hybridsn(seed):
    import torch
    import torch.nn as nn
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = "cuda"
    r4_train.install()
    dd = hyrank.load(r4_train.PCA, dev)
    (xtr, ytr), (xva, yva) = dd["train"], dd["val"]

    class HybridSN(nn.Module):
        def __init__(self):
            super().__init__()
            self.c3 = nn.Sequential(nn.Conv3d(1, 8, (7, 3, 3)), nn.ReLU(), nn.Conv3d(8, 16, (5, 3, 3)), nn.ReLU(),
                                    nn.Conv3d(16, 32, (3, 3, 3)), nn.ReLU())
            self.c2 = nn.Sequential(nn.Conv2d(32 * 18, 64, 3), nn.ReLU())
            self.fc = nn.Sequential(nn.Linear(64, 256), nn.ReLU(), nn.Dropout(0.4), nn.Linear(256, NCLS))

        def forward(self, x):
            h = self.c3(x.unsqueeze(1))
            h = self.c2(h.flatten(1, 2))
            return self.fc(h.mean((2, 3)))

    net = HybridSN().to(dev)
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    lossf = nn.CrossEntropyLoss()
    t0 = time.time()
    g = torch.Generator(device="cpu").manual_seed(seed)
    for ep in range(75):
        net.train()
        perm = torch.randperm(len(xtr), generator=g).to(dev)
        for i in range(0, len(perm), 128):
            idx = perm[i:i + 128]
            xb = hyrank.augment_d4(xtr[idx].float())
            opt.zero_grad()
            lossf(net(xb), ytr[idx]).backward()
            opt.step()
    net.eval()
    with torch.no_grad():
        pv = torch.cat([net(xva[i:i + 512].float()).argmax(1) for i in range(0, len(xva), 512)]).cpu().numpy()
    m = metrics(pv, yva.cpu().numpy())
    np.savez_compressed(OUT / f"preds/HybridSN_s{seed}.npz", float_pred=pv.astype(np.uint8))
    (OUT / f"hybridsn_s{seed}.json").write_text(json.dumps({"seed": seed, "epochs": 75, "seconds": round(time.time() - t0),
                                                            "params": sum(p.numel() for p in net.parameters()), **m}, indent=1))
    print(f"HybridSN s{seed}: val OA {m['oa']:.4f} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["sklearn", "hybridsn"])
    ap.add_argument("--seed", type=int)
    a = ap.parse_args()
    (OUT / "preds").mkdir(parents=True, exist_ok=True)
    run_sklearn() if a.what == "sklearn" else run_hybridsn(a.seed)
