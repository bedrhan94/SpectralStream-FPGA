# Independent selector confirmation on HyRANK (final campaign §7)

Status: **frozen before any fresh-seed training (seeds 10–12), before any candidate's hardware measurement, and before
the HyRANK development results existed** (sha256 in `selector_protocol_sha256.txt`). The So2Sat selector evidence
(`06_Results/tables/joint_selector.md`) was developed after inspecting results and stays **exploratory**. This
protocol confirms it on an independent dataset and candidate set.

## 1. Candidates and schedule

- **C** = the 17 HyRANK development configurations (`hyrank_design.DEV`), plus **T** = (X′, fsvd8, arm E), the CF1
  transfer configuration. 18 candidates in total.
- Every candidate runs on the **complete m4g pipeline**: streaming stem, body, on-FPGA pool and FC, class.
  - At 176 × 16 × 16 the final map is 4 × 4, so the only schedule is the full-stem schedule with tf 4 (1 tile).
  - No host-assisted core is a candidate, so every candidate has the same execution boundary.

## 2. Estimators (what the selector may use)

- **S0:** integer val OA of development seed 0.
- **S01:** mean integer val OA of development seeds 0 and 1.

T is not in the development search, so it gets its own seed-0 / seed-1 development runs with the same recipe.

## 3. Hardware: predicted (selector input) vs measured (evaluation only)

**Predicted, from the seed-0 export's m4g pack (packing only, no simulation, no synthesis):**
- cycles: `hw_cost_model.m4_schedule` with the overheads calibrated in `hw_model_validate.py`;
- M20K: `hw_cost_model.m20k(memories(params, "m4"))`;
- clock, by a rule fixed now:
  - w8a8 → 266.6 MHz (the measured w8a8 MPW class);
  - otherwise the median slowest-seed reportable clock of the frozen m4g full-mode compiles with ≥ 13 input bands
    (`00_Freeze_M4G`), capped at 306.9 MHz (the pre-adder MPW class).
- predicted feasible = M20K ≤ 353 and predicted clock ≥ 250 MHz; predicted latency = cycles / predicted clock.

**Measured, for every candidate, from the seed-10 export:**
- RTL clean run (gap = stall = 0) on m4g: cycles; exactness required;
- 3 fitter seeds: M20K and the slowest-seed reportable clock.

Measured feasible = M20K ≤ 353 and ≥ 250 MHz on all 3 seeds. Measured latency = clean cycles / slowest-seed clock.

## 4. Truth

True accuracy = mean integer val OA (Dioni val) over **fresh seeds 10, 11, 12**, for all 18 candidates, with the same
recipe (E* float epochs, the arm's quantization). These seeds are disjoint from development (0, 1), the pilot (0, 1)
and the confirmation (5–9).

## 5. Latency budgets (fixed now, relative to a reference)

L ∈ {∞, 0.5 · L_ref, 0.25 · L_ref}, where L_ref = the **predicted** latency of (F, dense, arm A).

## 6. Strategies

| Strategy | Pick under budget L | Training runs used |
|---|---|---|
| Joint selector | max S0 among predicted-feasible candidates with predicted latency ≤ L | 18 (seed 0 of all) |
| Joint selector (2 seeds) | max S01, same constraints | 36 |
| CF1 transfer | T if it is predicted feasible and within L, else "none" | 0 |
| Fixed 8-bit heuristic | (P8, dense, B) if it is predicted feasible and within L, else "none" | 0 |
| Minimum-cycle heuristic | min predicted latency among predicted-feasible candidates | 0 |
| Sequential (algorithm, then hardware) | max S0 regardless of hardware. If that pick is not predicted feasible within L: "none" | 18 |
| Budget-matched random search | draw 9 candidates uniformly, train seeds 0 and 1 (18 runs). Pick max S01 among the drawn ones that are predicted feasible within L. Expected regret over 10,000 draws (`default_rng(7)`) | 18 |
| Exhaustive reference (oracle) | max true accuracy among **measured**-feasible candidates within the measured latency L | 54 (seeds 10–12) + 18 seed-0 |

Ties within 0.25 points go to the lower predicted latency.

## 7. Reported quantities

- **Per budget and strategy:**
  - the pick;
  - its true accuracy;
  - **regret** = oracle true accuracy − pick true accuracy, counting a pick that is not measured-feasible within L
    as infeasible (reported, not silently replaced);
  - measured M20K, clock and latency;
  - the training runs and GPU job-hours used.
- **Ranking quality:** Spearman and Kendall between S0 (and S01) and the truth over the 18 candidates.
- **Feasibility prediction errors:**
  - M20K (MAE, max);
  - cycles (MAPE);
  - clock (predicted vs measured slowest seed);
  - false-feasible and false-infeasible counts.
- **The accuracy–latency front:** predicted vs measured.

## 8. Interpretation rules

- A predicted clock is not timing closure. Only measured 3-seed results count as feasible in the evaluation.
- No claim of universal selector superiority. The results hold for this candidate set, these budgets and this
  dataset. With 18 candidates and 3 truth seeds, regrets below about 0.5 points are within seed noise and are
  reported as such.
- The So2Sat selector table stays as it is, labelled exploratory. Its picks that used the host-assisted core schedule
  are flagged there as a different execution boundary.

## Amendment 1 (2026-12-01 11:56 Europe/Istanbul, clarification; no rule changed)

The status line says the protocol was frozen "before the HyRANK development results existed". More precisely, at
freezing (11:56:37):
- No combined development result (`hyrank_dev.json`) existed.
- Six individual development QAT results had been printed in job logs at 11:49 and seen: F-dense-B, F-fsvd4-B and
  F-dense-C, seeds 0 and 1.
- No seed 10–12 run and no candidate hardware measurement existed.

The strategies and the evaluation rules do not depend on those six values.
