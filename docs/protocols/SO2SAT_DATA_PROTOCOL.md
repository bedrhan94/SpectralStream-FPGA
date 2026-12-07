# So2Sat LCZ42: independent-evaluation data protocol (pre-registered)

Status: **frozen 2026-11-29 ~08:50 UTC, before any So2Sat label or sample statistic was looked at.** Amendments are
appended with a date. This is a new dataset, retrained from scratch; it is **not** zero-shot cross-dataset transfer.

## Source and integrity

- **Release:** So2Sat LCZ42 version 4 (the 2026-03 update with corrected EPSG codes and a per-sample `city` entry).
  It is taken from the official HuggingFace mirror named in https://github.com/zhu-xlab/So2Sat-LCZ42:
  https://huggingface.co/datasets/zhu-xlab/So2Sat-LCZ42 (licence CC BY 4.0, not gated).
- **Files** (`08_Datasets/So2Sat_LCZ42/raw/`): every file verified against the LFS sha256 of the 2026-11-29 file
  listing (`08_Datasets/so2sat_hf_tree_20261129.json`). `SHA256SUMS` is written; the files are read-only.

| File | Bytes | sha256 |
|---|---|---|
| `training.h5.gz` | 16,002,423,246 | `a72f8e83…` |
| `testing.h5.gz` | 1,100,520,239 | `df7c3498…` |
| `training_geo.h5` | 3,764,259 | `9421a772…` |
| `testing_geo.h5` | 238,360 | `c7b77100…` |
| `validation_geo.h5` | 238,950 | `e701f5fa…` |

- **`validation.h5.gz` is not downloaded.** It holds the western halves of the 10 test cities, so it shares cities
  with the test set and cannot serve as independent validation.

## Bands

- **Primary optical experiment:** all 10 designated Sentinel-2 bands (B2, B3, B4, B5, B6, B7, B8, B8A, B11, B12;
  10 m resampled), 32×32 patches. No band is removed.
- **Sentinel-1 (8 SAR channels) is not optical** and is excluded from the primary experiment, explicitly. It is not
  stored.
- **Storage:** the release stores reflectance / 10,000 as float64. It is stored as uint16 = round(10,000 · value),
  clipped to [0, 65,535], with the maximum reconstruction error and the clipped fraction reported. The conversion
  is reversible to the stored precision.

## Splits

All three are disjoint at the city level.

- **TEST (sealed):** `testing.h5`, the eastern halves of the 10 culture-zone cities (24,188 patches).
  - Images and geo metadata are stored normally.
  - Labels are written once by the extraction into `sealed/test_labels.npy` (mode 0400) and their sha256 is
    recorded. The V3 loader refuses to return them unless `V3/06_Results/V3_FREEZE.json` exists. That record is
    written only after the complete method, baselines, metrics and evaluation protocol are frozen.
  - No test statistic involving labels is computed before that.
- **TRAIN / VAL:** `training.h5`, 42 cities. VAL is a set of whole held-out cities, chosen deterministically from
  TRAINING labels only:
  - From 20,000 random city subsets (`numpy.random.default_rng(20261129)`), keep those holding 12–18 % of the
    training patches and containing every class present in training.
  - Choose the subset whose class distribution has the smallest L1 distance to that of the remaining cities. Ties
    go to the earliest draw.
- **City disjointness** of TRAIN, VAL and TEST is verified from the `city` entries.

## Duplicate and overlap checks (reported, before any training)

1. **Exact duplicates:** sha-1 of each patch's uint16 bytes, within each split and across splits.
2. **Near-duplicates:**
   - (a) **Geometric:** two patches whose footprints overlap. Same EPSG, upper-left corners from `tfw` within
     320 m in both x and y. Checked within each split and across splits.
   - (b) **Radiometric:** identical 4×4-mean-pooled signatures, quantized to 1/100 reflectance, across splits.
3. **Geographic overlap:** city sets and EPSG zones per split. Any cross-split footprint overlap is a protocol
   violation. If one occurs, the overlapping VAL samples are removed (TEST is never altered) and the removal is
   reported.

## Preprocessing

- **Fixed before training, from TRAIN only:** per-band input ranges for 8-bit and 6-bit integer input. The
  `perband_mse` rule with levels 256 / 64 is used, as for EuroSAT MS, and the frozen global-max variant is the
  reference.
- **VAL and TEST statistics are never used** for preprocessing or model selection.
