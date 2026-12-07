# So2Sat S1: method comparison on an independent, city-disjoint dataset (pre-registered)

Status: **frozen 2026-11-29 ~13:35 Europe/Istanbul, before the P0 budget result and before any S1 job.** The
training budget is the one P0 freezes (`SO2SAT_TRAINING_PROTOCOL.md`, section "P0 result"); every method uses it.
This is retraining on a new dataset, not zero-shot transfer. The test split stays sealed (`so2sat.load_sealed_test`)
until `V3_FREEZE.json`.

## Variants (identical for every arm)

| Id | Stem | Input (TRAIN-derived ranges, 10 bands) | Hardware reading |
|---|---|---|---|
| F | dense | `global_max_b8` (frozen-style single range, 8 bit) | frozen core: pixel split, ⌈10/4⌉ = 3 groups |
| P8 | dense | `perband_mse_b8` (per band, 8 bit) | 8-bit-preserving M2 stream (unsplit, 2 groups) |
| X′ | dense | `perband_mse6_b6` (per band, 6 bit) | unsplit on the frozen core, 2 groups |
| X | fsvd8 | `perband_mse6_b6` | CF1 method |

## Arms (frozen definitions; ranks transferred, no selector rerun)

| Arm | Float model | Integer model |
|---|---|---|
| A | f16 | w8a8 PTQ |
| B | f16 | w4a6 QAT |
| C | f16 | HAWQ on seed 0 of the variant → `flow.mixed` 0.80 → w6a6 QAT (tag hq0.80) |
| D | f24 `--kind spatial --mults_ratio 0.305 --rank_multiple 8` | w4a6 QAT |
| Et | f24 `s8.s8.f16.s16.s40.s32` | w4a6 QAT |
| E | f24 `s8.s16.s16.s16.f24.s16` | w4a6 QAT |

## Seeds, metrics and statistics

- **Seeds:** 0–4 for every arm × variant, giving 80 float runs (f16, D, Et, E × 4 variants × 5).
- **Metrics (VAL, development):** integer top-1, macro-F1, per-class F1.
- **Within a variant:** paired by seed, for E − C, E − D, E − Et, D − B and C − A.
- **Across variants for the same arm:** paired by seed (same seed, same arm), for P8 − F, X′ − F, X − X′ and
  X − P8. This isolates input calibration, packing and stem factorization.
- **Uncertainty:** mean, sd, 95 % CI; margin 1.0 point.
  - Non-inferiority: lower bound of the 90 % CI > −1.
  - Equivalence (TOST): both bounds of the 90 % CI within ±1.
  - Significance: the 95 % CI excludes 0.
  - A CI containing 0 is **not** read as equivalence.
- **Hardware for every variant × arm:** RTL ±0 LSB of the seed-0 export, plus cycles and memory from the validated
  models. P8 cycles come from the M2 stream front-end + core.
- **Test:** read once, only after `V3_FREEZE.json`, i.e. after the complete V3 method (stem, precision, ranks, tile
  and group policy) and this analysis plan are frozen.
