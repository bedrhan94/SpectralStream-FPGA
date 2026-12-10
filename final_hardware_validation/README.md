# final_hardware_validation: two registered hardware experiments

This folder holds two experiments that were registered after the separately registered validation in
`validation_r4/`. Both reuse its frozen packer, block-memory and cycle models, RTL test and Quartus compile scripts, and
both were run with one Quartus compilation at a time (Quartus Prime Pro 26.3.0, build 114, device A3CZ135BB18AE7S with
353 M20K blocks).

1. **Physical schedule comparison (called Gate E in the records).** The EuroSAT-MS CF1 packs of the R4 schedule
   ablation were built as complete board designs and run on the DE23-Lite board:
   - arm E: two stem buffers (double-buffered schedule);
   - arm D: one stem buffer (single-buffered schedule).
   Both arms run at a common 250 MHz clock. The packs are identical except for the pass schedule, the region-S
   descriptors and the depth of region S.
2. **Near-capacity test of the memory model (NC1-NC8).** Eight configurations were taken from the frozen tile
   enumeration, with predictions of 347 to 360 M20K blocks. They were registered with their predictions before any of
   them was packed, then compiled core-only with fitter seed 1 and not run on the board.

The board was configured through volatile JTAG programming only. No test image, label or accuracy was used. No power or
energy was measured. The tools' own power-estimate reports, produced by the compile flow, are not included and were
not analysed.

## Contents

| Path | Contents |
|---|---|
| `protocol/NEAR_CAPACITY_PREREGISTRATION.json` | Registration of NC1-NC8 with the frozen point predictions and conditional upper estimates (byte copy; sha256 in `PROVENANCE.md`) |
| `protocol/FREEZE_RECORD_NEAR_CAPACITY.json` | Freeze record of the registration |
| `protocol/AMENDMENT_NC1.md`, `AMENDMENT_NC1.json`, `AMENDMENT_NC1_FREEZE.json` | Amendment NC-1, written and frozen before any packing: outcome classes, decision rule (SUPPORTED / NOT SUPPORTED / INCONCLUSIVE), retry rule. The `.md` is a public copy with one path reworded; see `PROVENANCE.md` |
| `protocol/AMENDMENT_NC2_TOOLPATHS.json` | Amendment NC-2: tool root paths only, with the hashes before and after the change |
| `protocol/cases_nc.attempt1_defective.json`, `cases_nc_retry.json` | Case lists of the first packing attempt, whose export paths were wrong (see below), and of the logged retry |
| `protocol/GATE_E_EXPECTATIONS.json` | Expected cycle counts, correctness criteria and minimum frame counts, frozen before the board builds |
| `protocol/GATE_E_CONFIGURATION_MANIFEST.json` | File-by-file correspondence of arms D and E |
| `protocol/GATE_E_FLOW_CHANGES.json`, `GATE_E_FLOW_CHANGES_2.json` | Changes to the copied board scripts, with diffs. Change 2 replaced a test assumption, as explained below |
| `protocol/CLOCK_DECISION.json` | Common-clock decision (250 MHz, fallback 225 MHz; not needed) |
| `records/gate_e/board/<arm>/*.json` | Raw result files of the 13-step board suite of each arm |
| `records/gate_e/quartus/<arm>/` | Fitter summary and verbatim extracts of the timing report (Fmax and slack tables) and of the fitter's resource table by entity (`u_m4` is the accelerator core) |
| `records/gate_e/*.csv`, `*.json` | Summaries written by the campaign's analysis script, including the frequency check against the R4 reports |
| `records/near_capacity/quartus/<NC>/` | Fitter summary and, for a fit, the timing extract; for a memory-infeasible design, the fitter error lines |
| `records/near_capacity/*.csv`, `*.json` | Per-configuration results, per-array placement check, feasibility matrix, prediction gate, export verification, predictions |
| `records/FINAL_HARDWARE_EXECUTION_LEDGER.csv` | Every job of both experiments, including failed, skipped and blocked attempts |
| `code/gate_e/` | Scripts as run: packing, vectors, frequency check, build, board suite, stem-region check, analysis, and the five board scripts changed for this experiment (copies of `hardware/board/scripts/`) |
| `code/near_capacity/` | Job steps and evaluation. The compile chain is `validation_r4/code/` with the tool root paths of amendment NC-2 |
| `tools/rederive_final_hw.py`, `expected_final_hw.json`, `selftest_rederive.py` | Re-derivation of the reported values from these records, with a self-test |

Paths inside the records are written with the placeholders `$V3/` and `$CD/`, as in `validation_r4/`.

## Results (sign convention for the memory model: error = predicted - fitter count)

**Physical schedule comparison** (one fitter seed per arm, one board):

| Quantity | D (one buffer) | E (two buffers) |
|---|---|---|
| Requested / measured clock | 250 / 250.0018 MHz | 250 / 250.0013 MHz |
| Restricted Fmax, board design / R4 core-only | 260.69 / 323.42 MHz | 262.26 / 315.36 MHz |
| Worst setup / hold slack at 250 MHz | 0.164 / 0.000 ns | 0.187 / 0.002 ns |
| Frame cycles from idle (= RTL prediction) | 853,169 | 757,233 |
| Compute latency at 250 MHz | 3.412676 ms | 3.028932 ms |
| Sustained REPLAY throughput | 292.98 frames/s | 330.13 frames/s |
| End to end over JTAG, median | 73.69 ms | 73.47 ms |
| M20K, board total / accelerator core | 132 / 81 | 136 / 85 |
| ALM, board total / accelerator core | 9,365 / 7,004 | 9,369 / 6,999 |
| Registers, board total / accelerator core | 21,188 / 15,216 | 21,372 / 15,445 |
| DSP blocks | 18 | 18 |

- **Cycles.** Every frame started from idle took exactly the RTL count in both arms. D/E = 1.126693, so the double
  buffer saves 11.24 % of the frame cycles. Sustained REPLAY throughput rises by 12.7 %. The double buffer costs
  4 M20K blocks and no DSP block.
- **End to end.** About 70 ms of the end-to-end time is the input transfer over the JTAG debug link, so this path
  shows no benefit.
- **Timing.** The restricted Fmax values are single-seed values. An earlier build of the identical E pack reached
  253.23 MHz.
- **Correctness, per arm.** No logit, class, CRC or loop mismatch occurred in:
  - 1,444 complete read-backs;
  - 20,440 per-frame CRC and class checks;
  - 10,128 hardware-timed restarts;
  - 420 host-timed restart and reset events;
  - 148 gap- or stall-injected frames.
  These categories overlap. In total, 40,601 (D) and 42,538 (E) frames completed. They are repeated executions of
  8 validation inputs and 4 on-chip PATTERN images, not independent classification samples.

**Near-capacity test:**

| Id | Predicted | Fitter | Error | Outcome | Restricted Fmax (2.5 ns constraint) |
|---|---|---|---|---|---|
| NC1 | 353 | 353 | 0 | fit | 223.51 MHz |
| NC2 | 351 | 351 | 0 | fit | 227.74 MHz |
| NC3 | 350 | 350 | 0 | fit | 238.66 MHz |
| NC4 | 347 | 340 | +7 | fit | 302.66 MHz |
| NC5 | 354 | 354 required | 0 | memory-infeasible | - |
| NC6 | 358 | 349 | +9 | fit | 214.41 MHz |
| NC7 | 359 | 359 required | 0 | memory-infeasible | - |
| NC8 | 360 | 360 required | 0 | memory-infeasible | - |

- **Decision rule: SUPPORTED.**
  - Every configuration gave an interpretable memory outcome.
  - No under-prediction: the mean absolute error is 2.0 blocks over all eight and 3.2 over the five fits.
  - No design predicted to fit was rejected for memory.
  - None of the 142 fitted arrays exceeded its conditional upper estimate.
- **NC6 is a conservative misclassification.** It was predicted infeasible but fit. Its stream weight table and one
  bank of region S were implemented in logic: 22,993 ALM against 8,235 to 9,803 for the other fits, and the lowest
  Fmax. The reports state no reason.
- **NC4** also has its stream weight table in logic (+7).
- **A fit is not timing closure.** Only NC4 exceeds 250 MHz.
- **What this does not show.** The eight configurations were selected near the boundary and compiled once each. They
  do not estimate a probability of safe prediction.

## Recorded deviations and corrections

- **A test check that assumed two stem buffers.** Before the builds, the first harness simulation of arm D failed 2 of
  29 checks: the read-back of region S. The check assumed two stem buffers, but in D every pass writes the same buffer
  by design.
  - It was replaced by a final-writer rule: each address must hold the word of the last pass that writes it.
  - On the saved dumps the new rule gives the same result as the old one for E, and matches every word for D.
  - Both arms were simulated again with the corrected test and passed 29 of 29 checks.
  - The accelerator RTL was not changed (`GATE_E_FLOW_CHANGES_2.json`).
- **A path error in one of this experiment's job scripts.** The first packing attempt of six near-capacity
  configurations passed non-existent export paths to the packer.
  - The six were packed once more under the retry rule of amendment NC-1.
  - The 6 skipped and 12 blocked jobs of the first attempt stay in the ledger.
  - No fitter decision was retried.

## Re-derivation

```bash
python3 final_hardware_validation/tools/rederive_final_hw.py      # every reported value from the records
python3 final_hardware_validation/tools/selftest_rederive.py      # must detect 12 single-value changes
```

The script recomputes every value from the raw board result files, the fitter summaries, the verbatim report extracts,
the registration and the per-array check, and compares the results with `tools/expected_final_hw.json`. Those expected
values were extracted separately from the complete Quartus reports and board records.
