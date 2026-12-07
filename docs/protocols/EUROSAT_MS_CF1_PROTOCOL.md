# Confirmatory campaign CF1 (pre-registered)

Status: **frozen 2026-11-28 ~19:10 UTC, before any CF1 job ran.** Derived from `CONFIRMATORY_PROTOCOL_DRAFT.md`
after the P1 ∪ P2 screening (`CONV0_PILOT_P2_PROTOCOL.md`, section "Result"). Amendments are appended.

## Variant under confirmation

**X = V9**:
- conv0 as filter-SVD rank 8 (3×3 C → 8, BN, 1×1 8 → f)
- input = per-band MSE-optimal 6-bit ranges (`perband_mse6_b6`, train-derived, `ms_input_params_cd.json`)
- 6-bit pixels in 6-bit lanes: conv0 reads 2 lane groups unsplit, against 4 split

Pilot values (2 seeds, val, selection-biased): mean Δ −0.19, worst −0.38 points; E 579,456 cycles (RTL), −38.1 %
against frozen E.

**Secondary set X′ = V8**: dense conv0 with the same 6-bit input. It isolates the input-packing fix, with no
factorization and no hardware change. Pilot values: mean Δ −0.03; E 714,600 cycles.

## Arms (X applied identically to all; frozen definitions otherwise)

| Arm | Float model | Integer model |
|---|---|---|
| A | f16 dense stacks + X | w8a8 PTQ |
| B | same float | w4a6 QAT |
| C | same float | HAWQ on seed 5 → `flow.mixed` budget 0.80 → w6a6 QAT with the derived bits (tag hq0.80) |
| D | f24, `--kind spatial --mults_ratio 0.305 --rank_multiple 8` + X | w4a6 QAT |
| Et | f24 `s8.s8.f16.s16.s40.s32` + X | w4a6 QAT |
| E | f24 `s8.s16.s16.s16.f24.s16` + X (frozen MS ranks, no selector rerun) | w4a6 QAT |

X′ is run for the f16 float (A PTQ and B QAT) and for E.

## Seeds, rules and data

- **Seeds: 5–9, pre-registered.** Seeds 0–1 of f16 / Et / E were used to select X in the pilots and are not reused.
- **Training:** Stage 1–2 rules (`train_geo.py`, 500 epochs; QAT 30 epochs).
- **Data:** EuroSAT MS train trains every model.
  - EuroSAT MS val is development: the reported numbers are "development, after selection on the same split".
  - EuroSAT test is read once, after the CF1 freeze record, as "disclosed split, secondary".

## Hardware

- **RTL:** all exports, ±0 LSB, 8 val images, packed with M1b (`--region_depths`), cycles from the RTL.
- **Quartus 26.3:** core-only, M1b, seed-0 export of each arm (seed 5), 3 fitter seeds.

## Statistics (as `scripts/final_eval.py`)

- **Within CF1, paired by seed 5–9:** E − C, E − D, E − Et, D − B and C − A. Reported as mean, sd, 95 % CI and
  macro-F1, with margin δ = 1.0 point (non-inferiority: 90 % CI lower bound > −1; TOST ±1).
- **X-arm versus its frozen Stage 1–2 counterpart (seeds 0–4):** unpaired (Welch 95 % CI). The model families
  differ, so seeds do not pair.

## What may be claimed

- **Cycles, memory and synthesis:** exact, from RTL and Quartus.
- **Accuracy:** development evidence only.
- **Unseen-data claims:** require the sealed set of `INDEPENDENT_EVALUATION_STRATEGY.md`, where X and the frozen
  counterparts are retrained and evaluated once. Its acquisition is pending.

## Scale

- **X:** 20 float runs, 25 QAT, 5 PTQ, 1 HAWQ + mixed, 30 RTL, 6 Quartus.
- **X′:** 10 float runs, 10 QAT, 5 PTQ, 15 RTL.
- **Estimate:** ≈ 8 h on the measured 4-slot throughput.

## Result (2026-11-29; `06_Results/CF1_SUMMARY.md`)

- **Completion:** 349 / 349 campaign jobs (CF1: 130). RTL 45/45 ±0 LSB. Quartus for all six X arms.
- **Freeze:** `06_Results/cf1_FREEZE.json`, 04:26 UTC. The disclosed test was read once, after the freeze.
- **X against the frozen counterparts:**
  - val Δ from −0.24 to +0.12 points
  - test Δ from −0.34 to +0.18 points
  - every Welch 95 % CI includes 0
- **X′ (input only):** −0.15 to +0.19 points.
- **Within CF1 (test):** E − C −0.40 [−0.62, −0.18], non-inferior and equivalent within ±1 point (as the frozen
  arms: −0.38).
- **Cycles:**
  - E 579,456, against frozen E 935,784 (−38.1 %)
  - width-matched E vs C −30.7 %
  - DSP 9 for every arm except A (45)
