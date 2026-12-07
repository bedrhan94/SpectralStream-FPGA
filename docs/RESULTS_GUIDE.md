# Results guide

`results/` holds the records of the experiments, as JSON. They were written by the scripts of this repository during
the recorded runs and are released unchanged, except that absolute paths of the original work tree are replaced by
the tokens `V3/`, `CD/`, `SATX/` and `ORIG/` ([configs/README.md](../configs/README.md) explains them). Negative and
null outcomes are included.

Electrical power measurements are not part of the release (their instrument documentation is incomplete). Energy
values in the hardware records come from the Quartus power analyzer and are estimates.

## Accuracy (`results/accuracy/`)

All accuracy values come from the integer models (the arithmetic the hardware executes), not from floating-point
networks.

| File | Content | Written by |
|---|---|---|
| `so2sat_p0_budget.json` | So2Sat P0 pilot: training budget and learning-rate schedule chosen by the pre-specified rule | `p0_rule` (not released) |
| `s1_val.json` | So2Sat S1, validation: every variant x arm x seed, within- and across-variant comparisons | `scripts/s1_eval.py` |
| `so2sat_test_s1.json` | So2Sat S1 on the test cities | `scripts/so2sat_test_eval.py` |
| `tb1.json` | So2Sat TB1 pilot (training budget, input calibration), validation only, descriptive | `scripts/tb1_eval.py` |
| `tbc_val.json`, `so2sat_test_tbc.json` | So2Sat TBC confirmation, validation and test | `scripts/tbc_eval.py`, `scripts/so2sat_test_eval.py` |
| `input_clip_diag.json` | So2Sat input calibration diagnostics (clipping, code use), training and validation samples | `scripts/input_clip_diag.py` |
| `hyrank_pilot.json` | HyRANK pilot: batch size and float-training budget by rule | `hyrank_pilot_rule` (not released) |
| `hyrank_dev.json`, `hyrank_dev_selection.json` | HyRANK development configurations (seeds 0, 1) and the mechanical rank selection | `scripts/hyrank_eval.py` |
| `hyrank_confirm_val.json` | HyRANK K1 to K8, seeds 5 to 9, Dioni validation blocks; comparisons Q1 to Q9 | `scripts/hyrank_eval.py` |
| `hyrank_test.json` | Same configurations on the Loukia scene (cross-scene test) | `scripts/hyrank_test_eval.py` |
| `eurosat_ms_cf1_val.json`, `eurosat_ms_cf1_test.json` | EuroSAT-MS configurations with the filter-SVD rank-8 stem and per-band 6-bit input (seeds 5 to 9), validation and test, with comparisons to earlier dense EuroSAT-MS models | `scripts/cf1_eval.py` |

Common fields:

- `per_seed`: one entry per model (configuration x seed) with its metrics.
- `summary`: mean metrics per configuration: overall accuracy (`oa`, `top1`), average accuracy (`aa`), macro F1,
  Cohen's kappa, per-class values. HyRANK test records also give the drop from the training scene
  (`scene_generalization_*_pts`).
- `comparisons` (HyRANK): `diff_pts` is the difference of overall accuracy in percentage points (first minus second
  configuration); `ci95` and `ci90` are bootstrap intervals over seeds and reference polygons
  (`bootstrap.replicates`); `p_boot` is the bootstrap p-value and `p_holm` its Holm-adjusted value over Q1 to Q9;
  `significant` means that the 95 % interval excludes 0, without multiplicity adjustment, as defined in the protocol;
  `noninferior_1pt` and `tost_1pt` test a 1-point margin; `paired_t` repeats the comparison over seeds.
- `within`, `across`, `within_variant`, `across_variants` (So2Sat): comparisons of arms within an input variant and of
  input variants within an arm, with intervals.

Stored test predictions, written by `scripts/hyrank_test_eval.py` and `scripts/so2sat_test_eval.py`:

- `hyrank_test_preds/K<i>_s<k>.npz`: for every eligible Loukia anchor, `pred` (argmax over the 14 HyRANK labels),
  `correct`, and `seen` (the anchor belongs to one of the 12 classes present in the training scene; OA12 uses
  these anchors). `anchors_polygon.npy` gives the reference polygon of every anchor, the cluster of the bootstrap.
- `so2sat_test_preds/<experiment>/<variant>_<arm>_s<seed>.npz`: `pred` for every test patch and `correct_by_city`.

`scripts/analysis/stats_reproduce.py` recomputes the HyRANK statistics from them. The label files are not included,
but the label of every correctly classified anchor follows from `pred` and `correct`.

## RTL (`results/rtl/`)

| File | Content |
|---|---|
| `m4_matrix_m4g_r1.json` | The 45-case verification matrix on `m4g_r1`: pass flag, cycles per image, words checked, restart, tiles, passes, memory words per case; `rtl_sha256` of the simulated RTL |
| `tiled_ref_tests.json` | Tiled software reference against untiled `int_forward` |
| `tiled_ref_sizes.json` | Tiled software reference for image sizes that are not multiples of 4, on two real exports: the version of the first release (`original_*`) and the corrected one (`r2_*`) against `int_forward` |
| `nout_tests.json`, `nout_equiv_check.json` | Descriptor field widening: field tests and byte-equivalence of unaffected packs |
| `pack_hashes_m4g.json` | sha256 of every file of the packs used for the hardware grid and the board (read by `bv_pack.py`) |

## Hardware (`results/hardware/`)

| File | Content |
|---|---|
| `quartus_m4_compiles.json` | One row per core-only compile (configuration x fitter seed), all RTL revisions: resources (ALMs, registers, DSPs, M20K, block-memory bits), restricted, setup-slack and reportable clock, limiting check, sign-off flag, full timing record, cycles, latency, power-analyzer estimate; failed fits are rows with an `error` field |
| `m4_feasibility.json` | Per configuration: fit within the device's 353 M20K blocks and a reportable clock of at least 250 MHz on every seed, by RTL revision |
| `hyrank_hw.json` | The 18 HyRANK hardware candidates (seed-10 models): RTL exactness (gapped, clean, restart), three fitter seeds, cycles, latency, input traffic, estimated energy; execution boundary stated in `boundary` |
| `hw_model_validation.json` | Calibration and held-out check of the earlier cost model (`spectral/hw_cost_model.py`) against packed and compiled designs, written by `scripts/hw_model_validate.py`. The fitted MLAB threshold (`mlab_bits_fitted`, 20,480 bits) differs from the default in the code (1,280 bits). The memory part is superseded by `spectral/hw_memory_model.py` (`results/analysis/memory_model.json`) |
| `tiling_strategies.json` | Memory, recomputation and input re-reads for tile sizes and stem modes of four networks |

The `qtag` field of a compile row names the RTL revision and campaign (for example `m4g` for the final grid,
`m4g_hyr` for the HyRANK candidates). Rows of earlier revisions (`m4b` to `m4f`) are kept; their RTL is not part of
this release.

## Selector (`results/selector/`)

An exploratory selector tried to predict the best accuracy and hardware trade-off from cheap measurements.

| File | Content |
|---|---|
| `joint_selector.json` | So2Sat, exploratory: candidates, estimators, ranking quality |
| `hyrank_selector_confirm.json` | HyRANK confirmation with a pre-specified protocol: predicted and measured rankings, errors |

The confirmation failed: the selector did not predict the measured ranking reliably. The scripts depend on RTL
revisions that are not released; the records are kept as negative results.

## Board (`results/board/`)

| Folder | Content |
|---|---|
| `m4g_harness_v1/BOARD_SUMMARY.json` | First board campaign with revision `m4g` and harness v1: per case pack, simulation, build and every board experiment, including the restart experiments in which the restart defect appeared |
| `m4g_r1/<case>/` | Revalidation with `m4g_r1` and harness v2 |
| `m4g_harness_v2/hyrank_K2/` | Revision `m4g` with harness v2 (hardware-timed restarts) for comparison |
| `builds/<case>/` | The seven `m4g_r1` board designs: `build.json` (source hashes, resources per entity, timing sign-off), the Quartus fitter and timing summaries, and four sections of the fitter report (summary, resource usage, utilization by entity, RAM summary) with the sha256 of the full report |

Board experiment records (`<experiment>.json`) share `case`, `experiment`, `rev`, `utc`, `tag` (build), `rc` and
`session_seconds`. Main fields per experiment:

- `program`: sha256 of the programmed `.sof`, programming time, JTAG chain before and after.
- `link`: harness ID and build ID checks, JTAG read and write bandwidth.
- `replay`: frames at line rate from the on-chip buffer, cycles, `cls_crc_equal_all` over repeats.
- `e2e`: end-to-end latency per frame including the JTAG link.
- `sweep`: `frames_checked`, `mismatches`, `all_exact` (class and CRC-32 of all logits against the integer
  reference), end-to-end frame rate, link throughput.
- `sustain`: loops of continuous frames, frames compared with the first frame, `pass`.
- `restart`, `restart_diag_*`, `rs_known`, `rs_sweep`: restart events, interrupted frames, corrupted frames, offsets.
- `faults`: error counters after malformed transactions and injections, `pass`.
- `pattern`: PATTERN frames and the stem region compared with the integer reference.

Which comparisons are value-by-value and which use the CRC is described in [VERIFICATION.md](VERIFICATION.md).

## Analyses (`results/analysis/`)

| File | Content | Written by |
|---|---|---|
| `memory_model.json`, `.md` | Block-memory model against the 363 successful core-only compiles of the m4g grid and the HyRANK candidates (309 to choose its one parameter, the 54 HyRANK compiles held out) and the seven board designs: where the fitter placed each array, blocks per array, errors of the earlier model (`r1_1280` with its default threshold, `r1_fit` with the fitted one) and of `spectral/hw_memory_model.py` (`r2_point`, and `r2_upper`, a packing-independent upper estimate) | `scripts/analysis/memory_model_check.py` |
| `cycle_model.json`, `.md` | `spectral/cycle_model.py` against RTL runs with and without input gaps and output stalls and against the board cycle counter; critical path, cycles without double buffering (model only), throughput, multiply-array utilization, source-side storage of tiled schedules, board resource split | `scripts/analysis/cycle_model_check.py` |
| `stats_sensitivity.json`, `.md` | Reproduction of the HyRANK test statistics from the stored predictions, then post-hoc analyses: coarser spatial clusters, other margins, Holm and Benjamini-Hochberg adjustment of the So2Sat comparisons. The post-hoc results do not replace the pre-specified ones | `scripts/analysis/stats_reproduce.py` |

The first two scripts read records of the work tree that are not in this repository (the fitter report and the
simulation summary of every compile and run); the third needs only this repository.

## Pre-test record (`results/freeze/`)

`V3_FREEZE_redacted.json` is the record written before the So2Sat and HyRANK test splits were opened
(`$SATX_V3_ROOT/06_Results/V3_FREEZE.json`, sha256 `1ae390177389810da1bc851fb79bc7fd8cee0ee9dff9344179349c17ac1297a0`): hashes of the
protocols, the models, the code dependencies and the preflight check. The loaders open the test splits only against
such a record ([DATASETS.md](DATASETS.md)). One free-text field, an internal approval note, is withheld and replaced by
its sha256 and length, and workspace paths are tokenized, so the file's own hash differs from the original.

## Datasets (`results/datasets/`)

Preparation audits of So2Sat LCZ42 and HyRANK: input file hashes, split construction, duplicate and leakage checks,
class support, output hashes. The test labels themselves are not included.
