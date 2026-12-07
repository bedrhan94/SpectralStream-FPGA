# HyRANK protocol: spectral-spatial patch classification on native 176-band Hyperion data

Status: **frozen before any HyRANK preparation output or training exists**. The sha256 and UTC time are in
`hyrank_protocol_sha256.txt`, and a read-only copy is in `frozen/HYRANK_PROTOCOL_v1.md`. Written 2026-12-01 under the final experimental campaign instruction (§3–§7).
What was known when it was written:
- the dataset record and checksums;
- the band count, image sizes and per-class pixel counts of Dioni and Loukia;
- Dioni's label geometry (connected polygons per class).

No model had been trained on HyRANK. Changes after freezing are numbered amendments with a reason, a date and their
own hash. Results are never used to change a registered comparison, the margin or the statistics.

## 1. Data

| Item | Value |
|---|---|
| Record | HyRANK Hyperspectral Satellite Dataset I, v001, Zenodo, DOI 10.5281/zenodo.1222202 (Karantzalos, Karakizi, Kandylakis, Antoniou, 2018) |
| Licence | CC BY 4.0 (Zenodo record metadata; the Hugging Face mirror `danaroth/hyrank` states the same) |
| File | `HyRANK_satellite.zip`, 415,652,689 bytes, md5 `a940e79ffa65a6b28174b0d2b3ce8836` (matches the record) |
| Mirror check | the 7 extracted TIFFs equal the mirror's LFS sha256 (mirror revision `20f167ac`) |
| Sensor | EO-1 Hyperion, 30 m, 2006 (late May to early July). 176 bands: the providers removed 66 of the 242 Hyperion bands (Datt et al., 2003) before release |
| Labelled scenes | Dioni 250 × 1376 (20,024 labelled px, 12 classes: no 6, no 8); Loukia 249 × 945 (13,503 px, 14 classes) |
| Unlabelled scenes | Erato, Nefeli, Kirki. Their labels were never published; the official evaluation server is not used. They are not used for any accuracy figure |

Classes (official report, Figure 1): 1 dense urban fabric, 2 mineral extraction sites, 3 non-irrigated arable land,
4 fruit trees, 5 olive groves, 6 broad-leaved forest, 7 coniferous forest, 8 mixed forest, 9 dense sclerophyllous
vegetation, 10 sparse sclerophyllous vegetation, 11 sparsely vegetated areas, 12 rocks and sand, 13 water,
14 coastal water. Label 0 = unlabelled.

The 176 released bands are the native dimensionality of this dataset. No band is removed, and no PCA or other
projection is applied outside the network.

## 2. Task and patch geometry (one geometry, chosen before any training)

- **Sample:** a 176 × 16 × 16 patch whose anchor pixel is at index (8, 8). The patch covers rows y − 8 … y + 7 and
  columns x − 8 … x + 7 of the anchor (y, x).
- **Target:** the reference class of the anchor pixel. Label-0 pixels are never targets, but they appear as context.
- **Why 16:** `ResNet8Geo` requires a size divisible by 4 (`assert img_size % 4 == 0`). 16 is the smallest size that
  keeps both stride-2 stages with a 4 × 4 final map. It is 480 m of context at 30 m, within the 11–27 px range common
  in HSI patch CNNs. No other size is trained (no patch-size search).
- **Borders:** an anchor is used only if its whole patch lies inside the image. There is no padding. The labelled
  pixels lost this way are reported per class.
- **Augmentation (training only):** a uniformly random element of the dihedral group D4 (identity, 3 rotations,
  4 reflections) about the anchor pixel.
  - The 16 × 16 patch is extended by one replicated row and column on the far side, to 17 × 17 with the anchor at the
    centre. It is transformed, and rows / columns 0–15 are kept.
  - The anchor and its label therefore never move. There is no interpolation and no spectral mixing.
  - This replaces the MLPerf rotation / shift augmentation of the original flow for HyRANK only. That augmentation
    moves the anchor pixel and resamples spectra. The replacement is process-local (`02_Software/hyrank_hooks.py`):
    no shared or original file is changed.

## 3. Splits

### 3.1 Scenes

- **Development (train / val): Dioni only.**
- **Sealed test: Loukia, the whole scene.** It is scene-independent: a different region and acquisition, and nothing
  from it is used for training, normalization, model selection or protocol decisions.
- Classes 6 and 8 occur only in Loukia, so no model can predict them.
  - Primary test metrics use the 12 classes present in training. Loukia pixels of classes 6 / 8 are excluded from
    them.
  - Their count and the predicted classes for them are reported separately.
  - An all-14 OA, in which those pixels are necessarily errors, is reported as secondary.
- **No in-scene sealed test.** A three-way spatially disjoint split of Dioni cannot keep the classes covered:
  - class 2 has 2 polygons (104 and 100 px);
  - class 12 has 4 polygons, one of 410 of its 492 px;
  - class 7 lies in the last 50 columns.

  This limitation is reported.

### 3.2 Dioni train / val blocks (pre-specified rule, labels of Dioni only, no model)

- **Footprint rule.** A center is assigned to the split of its block. It is kept only if its whole 16 × 16 footprint
  lies inside the union of blocks of that split, and inside the image.
  - Train and val footprints are therefore disjoint by construction: no pixel is an input to both splits. This is
    checked explicitly (§4).
- **Candidate block grids:** full-height column blocks of 64 or 86 columns; 2 row bands × 86 or × 128 columns.
- **Val fraction target:** 0.25 of the usable labelled pixels per class.
- **Objective** (lower is better):

  J = mean over the 12 classes of |f_c − 0.25| + 0.25 · (number of classes with fewer than 20 val px)
      + 0.25 · (number of classes with fewer than 50 train px) + 0.5 · (fraction of in-image labelled px lost to the
      footprint rule)

  Here f_c = val_c / (train_c + val_c), counted after the footprint rule.
- **Search:**
  - 1-row grids: exhaustive over all subsets of 2 … ⌈0.4 · blocks⌉ val blocks.
  - 2-row grids: 300,000 random subsets of the same sizes (numpy `default_rng(20261201)`), then 1-block swap
    hill-climbing to a local minimum.
  - Choose the global minimum of J. Ties go to fewer val blocks, then to the lexicographically smallest block list.
  - The 10 best candidates and the chosen one are recorded in `prep_audit.json`.
- Class support (train / val / test per class) is reported and was not used beyond J.

### 3.3 Calibration and normalization (train only)

All input parameters come from the pixels of the **train-region blocks** (every pixel inside the train blocks,
labelled or not). Val and Loukia pixels are not used.

| Variant | Dataset name | Parameters | Bits |
|---|---|---|---|
| F (original calibration) | `hyrank_global_max_b8` | one range [0, max] over all bands | 8 |
| R8 (train-derived robust) | `hyrank_perband_q9999_b8` | per band [q 0.01 %, q 99.99 %] | 8 |
| P8 | `hyrank_perband_mse_b8` | per band MSE-optimal range (`mse_range`, 256 levels) | 8 |
| X′ (CF1 input) | `hyrank_perband_mse6_b6` | per band MSE-optimal range (64 levels) | 6 |

- Codes are `clip(round((v − lo) · (2^b − 1) / (hi − lo)), 0, 2^b − 1)`, applied in memory. No converted copy is
  stored.
- The network's BN / quantization calibration uses train patches only (the original flow's `N_CAL` train images).

## 4. Leakage and integrity checks (`02_Software/prepare_hyrank.py`)

1. sha256 of the 7 TIFFs against `08_Datasets/HyRANK/meta/extracted_sha256.txt`.
2. Footprint disjointness: an occupancy map of all train and val footprints has no pixel covered by both.
3. Exact duplicate patches (int16 bytes) within and across train, val and test. Exact duplicate pixel spectra
   between Dioni and Loukia, excluding all-zero pixels, as a geographic-overlap check (the scenes carry no
   georeferencing).
4. Test labels: Loukia anchors and labels go to `sealed/` (mode 0400, sha256 recorded). The preparation prints only
   per-class counts.
5. The patch tensors are built in memory from the scene array and the anchor index; no patch file is written.

## 5. Training conditions (matched across all configurations)

- **Model:** `ResNet8Geo` (16 × 16 input), the stems of `models/resnet8_geo.py`, and the existing flows: float
  training `train_budget.py`; PTQ / QAT / HAWQ / mixed through `orig_pipeline.py`. Both run under
  `02_Software/hyrank_hooks.py`.
- Optimizer, coupled L2, lr schedule `lr · 0.93^epoch`, batch and BN are the trainer defaults (lr 1e-3, l2 1e-4,
  batch 128). QAT: the original defaults (30 epochs, lr 2e-4, batch 64), the same as the CF1 arms.
- **Precision arms:**
  - A: w8a8 PTQ.
  - B: w4a6 QAT.
  - C: HAWQ sensitivity on the stage's first-seed f16 model → `flow.mixed` budget 0.80 → w6a6 QAT with the derived
    bits.
  - E: the hardware-aligned low-rank body `f24e` (filters 24, layers `s8.s16.s16.s16.f24.s16`), w4a6 QAT.
- **Stems:**
  - dense: 3 × 3, 176 → f;
  - fsvd r: 3 × 3, 176 → r, then 1 × 1, r → f;
  - pw r: 1 × 1, 176 → r, then 3 × 3, r → f.
  At f = 16, fsvd r costs ≥ the dense stem for r ≥ 16 (25,344 + 16 r MACs per pixel), so the fsvd ranks are 4 and 8.
- **Integer models:** every reported integer accuracy comes from the exported integer model
  (`flow.quant.int_forward`). Its rebuild is checked against the reported value, as in TB1.

### 5.1 Pilot (resource and budget; one configuration, not comparative)

- **Configuration:** F, dense stem, f16, float; seeds 0 and 1; 200 epochs; snapshots 10, 20, 30, 50, 75, 100, 150,
  200. Dioni val only.
- **Recorded:** seconds per epoch, peak GPU memory, host RSS.
- **Batch rule:** batch 128 if the peak GPU memory is below 50 % of the free GPU memory, else 64.
- **Budget rule:** E* = the smallest snapshot epoch whose mean val OA over the two seeds is at least the best
  snapshot mean minus 0.5 points.
- The pilot models are not used in any comparison.

### 5.2 Development search (seeds 0 and 1, Dioni val; bounded, not a Cartesian product)

| Block | Configurations (all arm B unless stated) | Purpose |
|---|---|---|
| D-stem | {F, X′} × {dense, fsvd4, fsvd8, pw8, pw16, pw32} | stem family and rank under the original and the per-band 6-bit input |
| D-cal | {F, R8, P8, X′} × dense | input calibration |
| D-prec | F × dense × arms {A, C, E} | precision / body (B is in D-stem) |

17 distinct configurations: D-stem 12, plus R8 and P8 from D-cal, plus 3 in D-prec. Each is trained with 2 seeds:
E* float epochs, then the arm's quantization. Arm C's HAWQ sensitivity uses the first seed's f16 model of its stage
(seed 0 here, seed 5 in the confirmation).

**Selection rules** (mechanical, on the mean integer val OA of the two seeds):
- r_fsvd* = the best fsvd rank under X′.
- r_pw* = the best pw rank under X′.

Ties within 0.25 points go to the smaller rank. Nothing else is selected from the development search.

### 5.3 Confirmation (fresh seeds 5–9; registered now)

| Id | Configuration | Role |
|---|---|---|
| K1 | F, dense, A (w8a8) | dense 8-bit reference |
| K2 | F, dense, B (w4a6) | dense uniform low precision |
| K3 | F, dense, C (HAWQ w6a6) | dense mixed precision |
| K4 | F, dense, E (f24e w4a6) | hardware-aligned low-rank body |
| K5 | X′, fsvd r_fsvd*, B | spectral-adaptive (the CF1 method family: per-band 6-bit input + factorized spectral stem) |
| K6 | X′, pw r_pw*, B | pointwise-first spectral stem |
| K7 | R8, dense, B | train-derived robust calibration |
| K8 | F, fsvd r_fsvd*, B | factorized stem without the per-band input |

Registered comparisons (difference = first − second, points of integer OA):

| Id | Comparison | Question |
|---|---|---|
| Q1 | K2 − K1 | cost of uniform 4/6-bit precision |
| Q2 | K3 − K2 | mixed vs uniform low precision |
| Q3 | K4 − K2 | low-rank body vs dense body |
| Q4 | K5 − K2 | spectral-adaptive vs dense low precision (**primary**) |
| Q5 | K6 − K2 | pointwise-first vs dense |
| Q6 | K6 − K5 | pointwise-first vs filter-SVD |
| Q7 | K7 − K2 | robust vs original calibration |
| Q8 | K8 − K2 | factorized stem alone |
| Q9 | K5 − K8 | per-band 6-bit input given the factorized stem |

## 6. Metrics and statistics

- **Metrics per model:** OA (primary), AA (mean per-class recall), macro-F1, per-class F1, Cohen's κ, the confusion
  matrix, and float → integer OA change. On Loukia also the classes-6/8 report and the all-14 OA.
- **Unit of replication:** the training seed. Pixels are not independent replicates.
- **Uncertainty (primary):** a two-level cluster bootstrap.
  - Each replicate resamples the 5 seeds with replacement and the reference polygons of the evaluation scene with
    replacement. Polygons are 8-connected components of equal label in the reference map.
  - OA is recomputed from the resampled pixels; paired differences use the same resample for both configurations.
  - 10,000 replicates, `default_rng(5)`, percentile intervals.
- **Secondary:** the paired t-interval over seeds, as in TB1 / TBC.
- **Readings** (unchanged from the So2Sat protocols):
  - "significant" = the 95 % interval excludes 0;
  - "non-inferior" = the 90 % lower bound > −1 point;
  - "equivalent" (TOST) = the 90 % interval lies inside ±1 point.

  A difference whose interval contains 0 is not called equivalent unless TOST holds.
- The margin is **1 percentage point of OA**, as registered for So2Sat. It is not changed after any result.
- **Multiplicity:** Q1–Q9 are reported with raw intervals and with Holm-adjusted p-values (bootstrap p from the
  two-sided percentile). Q4 is the single primary comparison.
- **Scene-wise generalization:** for each Kx, Loukia OA (12 classes) minus Dioni val OA.

## 7. Sealed test procedure

- Loukia is evaluated only by `hyrank.load_sealed_test()`.
- **Access conditions:**
  - `06_Results/V3_FREEZE.json` exists. It is created only after the owner approves the freeze package.
  - `SATX_SEALED_EVAL` equals its sha256.
  - The sealed labels match their prep hash.

  Every attempt is logged in `08_Datasets/HyRANK/sealed/ACCESS_LOG.jsonl`.
- The test evaluates exactly the K1–K8 models of §5.3 (5 seeds each) with the statistics of §6, once.

## 8. Hardware export (§6 of the instruction; not part of the accuracy comparison)

- Representative confirmed models (K2, K5, K6, and K1 if the 8-bit stem fits) are exported and packed for m4g.
- They are checked exactly against `int_forward` on real Dioni val patches: stem words, every body layer, logits,
  class, restart, gaps / stalls.
- Each is compiled on 3 fitter seeds.
- The hardware figures are reported separately from accuracy. The 202-band synthetic results remain scalability
  evidence only.
