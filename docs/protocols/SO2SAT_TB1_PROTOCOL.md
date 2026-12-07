# So2Sat TB1: training-budget and input-calibration pilot (development only, pre-registered)

Status: **frozen 2026-11-30 13:40 Europe/Istanbul, before any TB1 job was queued.** Amendments are appended, never
edited in place.

**Scope:**
- S1 (`SO2SAT_S1_PROTOCOL.md`) and its results stay immutable. TB1 is a separate development experiment.
- VAL only. The test split stays sealed until `V3_FREEZE.json`.
- The S1 1.0-point margin is not changed.

## Why

S1 used the P0 budget: 5 float + 5 QAT epochs, lr decay 0.93 per epoch. P0 itself noted 5.7–6.9 points of
epoch-to-epoch val fluctuation; the S1 runs end at 86–87 % train accuracy and 59–66 % val. Two S1 conclusions could be
artifacts of that short budget:
1. fsvd8 stem below dense (X − X′ < 0);
2. the single-range 8-bit input F at least as good as per-band inputs.

The input diagnostic (`06_Results/tables/input_clip_diag.md`, train-derived parameters) adds a third question:
- The registered 8-bit ranges use a 28,000 DN top (saturated pixels). F and P8 therefore carry only 4.4–4.6 bits of
  code entropy.
- A train-only robust per-band range [q 0.01 %, q 99.99 %] keeps 6.4–6.6 bits and clips 0.006 % of val pixels.

## Design

**Arms and variants (identical recipe):**
- B: f16 → w4a6 QAT.
- E: f24 `s8.s16.s16.s16.f24.s16` → w4a6 QAT.

| Id | Dataset | Stem |
|---|---|---|
| F | `so2sat_global_max_b8` | dense |
| P8 | `so2sat_perband_mse_b8` | dense |
| X′ | `so2sat_perband_mse6_b6` | dense |
| X | `so2sat_perband_mse6_b6` | fsvd8 |
| R8 | `so2sat_perband_q9999_b8` (new; params `08_Datasets/So2Sat_LCZ42/dev_params/input_params_dev.json`, TRAIN sample of `prepare_so2sat.py`, written before this protocol) | dense |

**Seeds:** 0, 1, 2 for each arm × variant, giving 30 float runs.

**Float training (`02_Software/train_budget.py`):**
- The S1 recipe: batch 128, Adam lr 1e-3, lr × 0.93^epoch, L2 1e-4, same augmentation.
- 50 epochs. VAL is evaluated after every epoch (learning curve only).
- Snapshots at epochs 5, 20 and 50 are complete pipeline runs.
- The schedule does not depend on the total budget, so the epoch-E snapshot is the E-epoch model. Epoch 5 is the S1
  budget.
- Final-epoch weights of each budget; no selection from the curve.

**QAT (`pipe qat`, w4a6, defaults: lr 2e-4, batch 64):**
- E_q = 5 on every snapshot (5 / 20 / 50).
- E_q = 10 on the epoch-50 snapshots of arm B (all variants, seeds 0–2) and arm E seed 0.

**Justification:**
- E_q = 5 is the P0-chosen QAT budget.
- E_q = 10 tests whether a longer float budget also needs a longer QAT budget (20 % of the 50-epoch float budget).

**Metrics (VAL):**
- Integer top-1. The job's `val_qat_int` is checked by rebuilding the integer model, as in S1.
- Macro-F1 and per-class F1.
- Per-city accuracy (10 val cities), worst-city accuracy and the city-mean accuracy.
- Float learning curves.
- Train (20,000 fixed non-augmented images) − val gap at each snapshot.
- Seed sd per cell.

## Analysis (registered)

1. **Budget effect:** paired by seed, acc(E_f) − acc(5) for E_f ∈ {20, 50}, per arm × variant (E_q = 5).
2. **Contrasts at each budget, paired by seed, per arm:**
   - X − X′ (stem factorization);
   - X′ − F;
   - P8 − F (calibration and packing);
   - R8 − F and R8 − P8 (robust calibration).
3. **QAT budget:** acc(q10) − acc(q5) at E_f = 50.
4. With 3 seeds the pilot is **descriptive**.
   - Report mean, sd and the 95 % CI (t, n = 3).
   - No equivalence or non-inferiority conclusion is drawn from the pilot.
   - A CI containing 0 is not equivalence.

## Decision rules (frozen; applied once to the pilot records by a script)

- **R-budget:** E* = the smallest E_f ∈ {5, 20, 50} whose mean integer val accuracy (E_q = 5; mean over arms B and E,
  all 5 variants, seeds 0–2) is within 0.3 points of the best E_f's mean.
- **R-qat:** E_q* = 10 if the mean of q10 − q5 over the arm-B cells at E_f = 50 is ≥ +0.3 points; otherwise 5. If
  E* < 50, E_q* applies unchanged (an assumption, stated).
- **R-material** (does a confirmatory campaign run?): yes if, for arm B or E, at E* compared with E_f = 5:
  - a registered contrast (analysis 2) changes its mean by ≥ 1.0 point;
  - or it changes sign with |mean at E*| ≥ 0.5;
  - or the mean integer accuracy over variants rises by ≥ 1.0 point.
- **R-variants:**
  - The confirmatory campaign compares F, P8, X′ and X.
  - R8 is added if, at E*, its mean integer accuracy for arm B or E is ≥ that of F.

## Confirmatory campaign (only if R-material; registered now)

- **Seeds 5–9.** These are fresh seeds, disjoint from the pilot seeds that chose E*.
- **Arms:**
  - A (w8a8 PTQ), B and C (HAWQ on seed 5 of each variant → `flow.mixed` 0.80 → w6a6 QAT), all from the f16 float
    model;
  - E.
- **Not rerun:** D and Et (a stated limitation; their S1 results stand at the S1 budget).
- **Budget** (E*, E_q*); variants per R-variants.
- **Statistics and margin:** S1 paired statistics (within- and across-variant), with the same 1.0-point margin:
  - non-inferiority: the 90 % CI lower bound > −1;
  - TOST: the 90 % CI within ±1;
  - significance: the 95 % CI excludes 0.
- **Reporting:** the confirmatory results are reported next to S1, not instead of it.
- **Test:** stays sealed.

## Cost and storage

- **Measured epoch time:** f16 ~12 s, E ~20 s with 4 concurrent jobs; QAT 5 epochs: f16 349 s, E 1,007 s.
- **Estimated:** about 27 GPU-job-hours, about 7 h of wall time at 4 slots.
- **Storage:** no integer exports in the pilot (`qat.pt` only); checkpoints < 0.2 GB.

## Amendment 1 (2026-12-01 00:40 Europe/Istanbul: after the pilot rules were applied, before any confirmatory job)

**Rule application.**
- The queued `tb1.eval.combine` crashed three times before writing any output. Cause: the seed keys of the JSON part
  files are strings, and the learning-curve average indexed them as integers.
- Fix: `curves[v][a][str(k)]`. No rule, threshold or input changed. No `tb1.json` or `tb1_val.md` existed before the
  fix.
- The rules were then applied once (`06_Results/tables/tb1_val.md`, `06_Results/statistics/tb1.json`; 110 integer
  models rebuilt, all matching).

**Outcome:**

| Rule | Result |
|---|---|
| R-budget | E* = 20 (mean integer accuracy 63.33 / 63.45 / 63.66 at 5 / 20 / 50) |
| R-qat | E_q* = 5 (q10 − q5 on arm B: +0.17) |
| R-material | **yes** |
| R-variants | R8 joins (arm E at E* = 20: R8 65.60 ≥ F 62.48) |

- R-material was triggered only by arm E contrasts (X − X′, X′ − F, R8 − F, R8 − P8).
- Their 3-seed 95 % CIs at E* all contain 0. The pilot is descriptive; the confirmatory campaign is the registered
  way to resolve it.

**Implementation of the registered confirmatory campaign** (fixed now; `scripts/enqueue_tbc.py`,
`scripts/tbc_eval.py`):

- **Float:** `02_Software/train_budget.py --epochs 20 --snapshots 20`. This is the TB1 trainer (S1 recipe, schedule
  0.93^epoch). Run `tbc_<V>_<arch>_s<k>`; the model used is the snapshot `tbc_<V>_<arch>_s<k>_e020`.
- **Seeds:** 5, 6, 7, 8, 9.
- **Variants:** F, P8, X′, X (fsvd8 stem) and R8.
- **Arms:**

| Arm | Float model | Quantization |
|---|---|---|
| A | f16 | `pipe quant --configs w8a8 --export …` (PTQ, chained because of the `quant_val.json` merge) |
| B | f16 | `pipe qat --config w4a6 --epochs 5` (no integer export; `qat.pt` only, as in TB1) |
| C | f16 | `pipe hawq` on the seed-5 f16 model of each variant → `pipe mixed --budgets 0.8 --sens_kind hawq` → `pipe qat --config w6a6 --epochs 5 --tag hq0.80` with the selected bits, seeds 5–9 |
| E | f24e `s8.s16.s16.s16.f24.s16` | `pipe qat --config w4a6 --epochs 5` |

- **Analysis:** VAL only, test sealed.
  - Integer models are rebuilt and must match their reported accuracy, as in S1.
  - S1 paired statistics (`final_eval.paired`), margin 1.0 point, the S1 readings:
    - non-inferior: 90 % CI lower bound > −1;
    - TOST: 90 % CI inside ±1;
    - significant: 95 % CI excludes 0.
  - Primary metric: integer top-1; macro-F1 also reported.
  - **Within a variant:** E − C and C − A. These are the S1 pairs whose arms are rerun; E − D, E − Et and D − B are
    dropped because D and Et are not rerun.
  - **Across variants, per arm:** P8 − F, X′ − F, X − X′, X − P8 (S1), plus R8 − F and R8 − P8 (R8 joined).
  - Per-city accuracy and worst-city accuracy are reported descriptively.
  - **Reporting:** results are reported next to S1. S1 tables and files are not modified.
- **Expected cost:** about 18 GPU-job-hours, about 5–6 h of wall time at 4 slots.
- **Storage:** about 0.5 GB (25 A exports × 17 MB, checkpoints).
