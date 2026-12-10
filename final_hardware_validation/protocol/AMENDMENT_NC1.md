# Near-capacity validation: protocol amendment NC-1 (decision rule)

| | |
|---|---|
| Amendment | NC-1 (the first amendment of this registration) |
| Written | 2026-12-09, about 23:12 UTC, before any packing, prediction gate, simulation or compilation of NC1–NC8 |
| Freeze record | `near_capacity/protocol/AMENDMENT_NC1_FREEZE.json` (sha256 of this file and of the machine-readable `AMENDMENT_NC1.json`, UTC time) |
| Registration amended | `NEAR_CAPACITY_PREREGISTRATION.json` (plan folder of the project), sha256 `1e05a73ddf36bc87b239755d157a280f2015b689463a6d94a67d0e7b698b5a33`, frozen 2026-12-09T20:11:14Z. The registration file is **not** changed; a byte copy is kept in `near_capacity/protocol/`. |
| Authority | Owner instruction "Final Hardware Validation and Scientific Closure", section 4.2 (2026-12-10) |
| Not changed | the eight configurations, their exports, tile factors, stem modes, buffer counts, fitter seed 1, point predictions, conditional upper estimates, the frozen predictor and model files, and the compile chain. The model is not refit. |

## 1. Reason

The registered reading was "SUPPORTED if C1, C2 and C3 hold over all memory evidence; NOT SUPPORTED otherwise".

That reading has a logical gap: C1–C3 are conditions on memory evidence. If configurations fail for reasons unrelated to memory (packer refusal, simulation failure, an unrelated fitter or tool failure), they give no memory evidence. The criteria could then hold vacuously, and the reading would be SUPPORTED with too little evidence.

This amendment adds a third conclusion, INCONCLUSIVE, and requires interpretable memory evidence from all eight configurations for SUPPORTED.

## 2. Outcome classes (one per configuration)

| Class | Definition | Memory evidence |
|---|---|---|
| `fit` | The Quartus fitter completes successfully. The M20K count is "Total RAM Blocks" of the fitter summary (`layer.fit.summary`). Per-array placement is parsed from `layer.fit.rpt` with the frozen `fitrpt.py`. | yes (count and per-array placement) |
| `memory_infeasible` | The fitter stops with the explicit message `Project requires N M20K RAM blocks, but the selected device can contain only 353 M20K RAM blocks` (Quartus error 170019, the wording of R4 e1_17), found in the raw fitter report or the compile log. The required count N is recorded. | yes (feasibility and the required count N) |
| `other_fitter_failure` | Any other fitter error: placement, routing, congestion, legality, or a resource message not of the form above. Its text is quoted verbatim. | **no**; never reported as memory infeasibility |
| `packer_refusal` | The frozen R4 packer refuses the configuration. It is recorded and not compiled. | no |
| `prediction_gate_failure` | The prediction recomputed by the frozen predictor differs from the registered point or upper value. The configuration is stopped and not compiled; the discrepancy is reported. | no |
| `rtl_failure` | The required bit-exact clean RTL simulation fails. The compile chain refuses an unverified pack. | no |
| `tool_failure` | An operational or tool failure (wrapper, license, file system, crash, interruption) that is not a fitter decision. At most one logged retry is allowed (§5). If it persists, the configuration keeps this class. | no |

A `memory_infeasible` outcome without a parsable N counts as memory evidence for feasibility (C1) only. C2 cannot be checked for it, so it is not interpretable under §3.

## 3. Interpretable memory-related outcome

A configuration has an interpretable memory-related outcome if, and only if, its class is one of these two:
- `fit`, with the fitter summary M20K count and a parsable per-array placement;
- `memory_infeasible`, with the required count N parsed from the explicit message.

## 4. Criteria and the three conclusions

Sign convention: error = predicted point − measured (positive = over-prediction).

| Criterion | Condition |
|---|---|
| C1 (safety) | No predicted-feasible configuration (NC1–NC4; point ≤ 353) is `memory_infeasible`. |
| C2 (no under-prediction of the point estimate) | For every `fit`: fitter M20K ≤ frozen point prediction. For every `memory_infeasible`: reported required count N ≤ frozen point prediction. |
| C3 (conditional upper estimate, per array) | For every `fit`: no M20K array exceeds its own conditional upper estimate b_max. An M20K array that is absent from the predicted inventory counts as a violation (b_max = 0), as in R4 `eval_memory.py`. |

**Conclusions**

| Conclusion | Condition |
|---|---|
| **NOT SUPPORTED** | Any of C1, C2 or C3 is violated by any configuration. A violation decides even if other configurations are not interpretable. |
| **SUPPORTED** | (a) all eight configurations have an interpretable memory-related outcome (§3); and (b) no predicted-feasible configuration is `memory_infeasible` (C1); and (c) no fitter M20K count or reported required count exceeds the frozen point prediction (C2); and (d) no fitted array exceeds its conditional upper estimate (C3). |
| **INCONCLUSIVE** | No criterion is violated, but at least one configuration lacks an interpretable memory-related outcome: packer refusal, prediction-gate failure, RTL failure, other fitter failure, tool failure, or `memory_infeasible` without a parsable N. |

- All interpretable partial results are reported in every case.
- The point prediction and the conditional upper estimate are never conflated. C2 uses the point prediction only. C3 uses the per-array b_max only. The design-level total of the upper estimate (`m20k_upper`) is reported for information and is not a criterion.

## 5. Retry rule

- At most one retry per configuration, and only for a demonstrably operational or tool-related failure (`tool_failure`). The retry is logged with the reason and the evidence of the first attempt.
- A fitter decision (`fit`, `memory_infeasible`, `other_fitter_failure`), a packer refusal, a prediction-gate failure or an RTL failure is never retried.
- No result is retried to obtain a different scientific outcome.

## 6. Order of operations per configuration (unchanged from the registration)

1. Verify the export hashes against the registration.
2. Pack with the frozen R4 packer (`build_set.py` → `netgen_m4_r4.build_m4`).
3. Recompute the prediction with the frozen predictor (`predict_r4.predict_pack`). It must equal the registered `m20k_point` and `m20k_upper`; otherwise `prediction_gate_failure`.
4. Clean bit-exact RTL simulation (`run_m4_r4.py vbuild` + `clean --n 2`, as R4).
5. Core-only compile, fitter seed 1, one Quartus chain (`quartus_m4_r4.py --seeds 1 --jobs 1 --threads 4`, as R4).
6. Classify from the raw reports and evaluate with §4.

## 7. Reported analyses (not decisive)

The following are reported but do not decide the conclusion:
- per configuration: predicted and measured (or required) M20K, signed and absolute error, capacity margin, predicted feasibility, actual outcome, compile duration, and restricted Fmax for fits;
- exact prediction count, mean absolute error, maximum over- and under-prediction;
- the feasibility confusion matrix, over the configurations with interpretable outcomes;
- predicted-infeasible configurations that fit, identified explicitly as conservative feasibility misclassifications;
- per-array upper-estimate checks;
- all non-memory failures, verbatim.

## 8. Tool-path changes

The R4 code is copied to `20_Final_Hardware_Validation/near_capacity/code/`. Only root paths change: the R4 root, the wrapper's `BIN` and its allowed project directory, as in R4 Amendment 1. This is recorded separately, as amendment NC-2 (`near_capacity/protocol/AMENDMENT_NC2_TOOLPATHS.json`), with before and after hashes. It changes no configuration, prediction, threshold or analysis.
