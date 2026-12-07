"""
EuroSAT multispectral audit + native uint16 cache (read straight from the verified zip; nothing is extracted to disk,
to save space on C:).

  scripts/satx prepare_ms  -> 01_Datasets/EuroSAT_Multispectral/cache/eurosat_ms_uint16.npz
                              01_Datasets/manifests/eurosat_ms_{train,val,test}.csv
                              01_Datasets/provenance/EuroSAT_MS_audit.json

Checks:
  integrity     zip md5 (fetch step), 27,000 GeoTIFFs, 64x64x13 uint16 each, unique names
  identity      every RGB file name has its MS counterpart (same class folder, same index), same class counts; per
                image the RGB JPEG channels correlate with MS B04/B03/B02 far above a shuffled-pair baseline
  class order   the RGB loader's alphabetical order
  splits        the frozen Neumann et al. lists (.jpg names) map 1:1 to .tif names; identical order to the RGB cache
  band order    3x13 mean correlation matrix RGB channel vs MS band: R -> B04, G -> B03, B -> B02 expected with the
                TorchGeo order B01..B12, B8A
  values        per-band distributions (train only, for preprocessing), zeros (possible no-data), values > 10,000 and
                == 65,535 (saturation), extreme outliers; integrity counts are reported for all splits but no
                statistic derived from val/test is used for preprocessing
"""
import csv
import hashlib
import io
import json
import os
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import tifffile

SATX = Path(os.environ["SATX_ROOT"])
DS = SATX / "01_Datasets"
MS = DS / "EuroSAT_Multispectral"
BANDS = ["B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B09", "B10", "B11", "B12", "B8A"]
CLASSES = ["AnnualCrop", "Forest", "HerbaceousVegetation", "Highway", "Industrial", "Pasture", "PermanentCrop",
           "Residential", "River", "SeaLake"]


def corr_rows(a, b):
    a = a - a.mean(-1, keepdims=True)
    b = b - b.mean(-1, keepdims=True)
    den = np.sqrt((a * a).sum(-1) * (b * b).sum(-1))
    return np.where(den > 0, (a * b).sum(-1) / np.maximum(den, 1e-12), np.nan)


def main():
    t0 = time.time()
    z = zipfile.ZipFile(MS / "raw" / "EuroSAT_MS.zip")
    members = {Path(i.filename).name: i for i in z.infolist() if i.filename.lower().endswith(".tif")}
    assert len(members) == 27000, len(members)
    rgb = np.load(DS / "EuroSAT_RGB" / "cache" / "eurosat_rgb_uint8.npz")
    assert list(rgb["classes"]) == CLASSES
    out, audit = {}, {"bands": BANDS, "classes": CLASSES}
    for s in ("train", "val", "test"):
        names = [ln.strip() for ln in (DS / "manifests" / "splits" / f"eurosat-{s}.txt").read_text().splitlines() if ln.strip()]
        rows_rgb = list(csv.DictReader(open(DS / "manifests" / f"eurosat_rgb_{s}.csv")))
        assert [Path(r["file"]).name for r in rows_rgb] == names  # RGB cache order == split list order
        x = np.empty((len(names), 13, 64, 64), np.uint16)
        y = np.empty(len(names), np.int64)
        rows = []
        for i, n in enumerate(names):
            m = members[n.replace(".jpg", ".tif")]
            cls = Path(m.filename).parent.name
            assert cls == rows_rgb[i]["class"], (n, cls)
            raw = z.read(m)
            a = tifffile.imread(io.BytesIO(raw))
            assert a.shape == (64, 64, 13) and a.dtype == np.uint16, (n, a.shape, a.dtype)
            x[i] = a.transpose(2, 0, 1)
            y[i] = CLASSES.index(cls)
            rows.append({"file": m.filename, "class": cls, "label": int(y[i]), "sha256": hashlib.sha256(raw).hexdigest()})
        assert (y == rgb[f"y_{s}"]).all()
        with open(DS / "manifests" / f"eurosat_ms_{s}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["file", "class", "label", "sha256"])
            w.writeheader()
            w.writerows(rows)
        out[f"x_{s}"], out[f"y_{s}"] = x, y
        # identity + band order: RGB channels vs every MS band, per image
        xr = rgb[f"x_{s}"].reshape(len(y), 3, -1).astype(np.float64)
        xm = x.reshape(len(y), 13, -1).astype(np.float64)
        cm = np.stack([np.stack([corr_rows(xr[:, c], xm[:, b]) for b in range(13)], 1) for c in range(3)], 1)  # N,3,13
        own = np.nanmean(np.stack([cm[:, 0, 3], cm[:, 1, 2], cm[:, 2, 1]], 1), 1)
        perm = np.random.default_rng(0).permutation(len(y))
        shuf = np.nanmean(np.stack([corr_rows(xr[:, 0], xm[perm, 3]), corr_rows(xr[:, 1], xm[perm, 2]),
                                    corr_rows(xr[:, 2], xm[perm, 1])], 1), 1)
        flat = x.transpose(1, 0, 2, 3).reshape(13, -1)
        audit[s] = {
            "n": len(y), "class_counts": {c: int((y == k).sum()) for k, c in enumerate(CLASSES)},
            "identity_corr_rgb_vs_B04B03B02": {"mean": float(np.nanmean(own)), "p1": float(np.nanpercentile(own, 1)),
                                               "min": float(np.nanmin(own)), "n_below_0.8": int((own < 0.8).sum()),
                                               "n_nan": int(np.isnan(own).sum())},
            "shuffled_pair_baseline_corr": {"mean": float(np.nanmean(shuf)), "p99": float(np.nanpercentile(shuf, 99))},
            "band_order_corr_matrix_RGB_x_MS": np.nanmean(cm, 0).round(3).tolist(),
            "band_argmax_for_RGB": [BANDS[int(np.nanargmax(np.nanmean(cm, 0)[c]))] for c in range(3)],
            "zeros_per_band": [int((flat[b] == 0).sum()) for b in range(13)],
            "images_with_any_zero_band_pixel": int((x == 0).any(axis=(1, 2, 3)).sum()),
            "gt10000_per_band": [int((flat[b] > 10000).sum()) for b in range(13)],
            "eq65535_per_band": [int((flat[b] == 65535).sum()) for b in range(13)],
            "max_per_band": [int(flat[b].max()) for b in range(13)],
        }
        if s == "train":  # preprocessing statistics: train only
            pct = np.percentile(flat, [0, 0.1, 1, 50, 99, 99.9, 100], axis=1)
            audit["train_stats"] = {"percentiles": [0, 0.1, 1, 50, 99, 99.9, 100], "per_band": {
                BANDS[b]: {"pcts": pct[:, b].tolist(), "mean": float(flat[b].mean()), "std": float(flat[b].std())}
                for b in range(13)}}
        print(f"{s}: {len(y)} images, identity corr mean {audit[s]['identity_corr_rgb_vs_B04B03B02']['mean']:.3f} "
              f"(shuffled {audit[s]['shuffled_pair_baseline_corr']['mean']:.3f}), argmax {audit[s]['band_argmax_for_RGB']}",
              flush=True)
    cache = MS / "cache"
    cache.mkdir(exist_ok=True)
    np.savez(cache / "eurosat_ms_uint16.npz", classes=np.array(CLASSES), bands=np.array(BANDS), **out)
    audit.update(cache=str((cache / "eurosat_ms_uint16.npz").relative_to(SATX)),
                 cache_sha256=hashlib.sha256((cache / "eurosat_ms_uint16.npz").read_bytes()).hexdigest(),
                 seconds=round(time.time() - t0, 1), prepared_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                 zip_md5_verified_by="scripts/satx fetch eurosat_ms --allow_large (01_Datasets/provenance/EuroSAT_MS.json)")
    (DS / "provenance" / "EuroSAT_MS_audit.json").write_text(json.dumps(audit, indent=1))
    print(json.dumps({k: audit[k] for k in ("cache_sha256", "seconds")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
