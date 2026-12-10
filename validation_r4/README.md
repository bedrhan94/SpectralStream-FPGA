# validation_r4: separately registered validation of the frozen models

This folder holds a second, separately registered validation campaign (called R4 in the file names). It was run
after the original experiments, and it is not part of their pre-specified protocol. Before any confirmatory run, its
protocol, case lists, predictions, model code and evaluation scripts were frozen (sha256 of every file in
`protocol/04_R4_FREEZE.json`). Two later amendments are recorded in `protocol/AMENDMENTS.json`:
1. a corrected Quartus wrapper, with one re-run of ten compilations that had stopped before synthesis;
2. frames that follow an interrupted frame are reported separately from frames started from idle.

No test scene was read. Accuracy work used only the HyRANK Dioni training and validation partitions.

| Path | Contents |
|---|---|
| `protocol/03_R4_PROTOCOL.md` | The registered protocol (public copy; see PROVENANCE.md for the four reworded phrases) |
| `protocol/05_PREDICTIONS_PRE_SYNTHESIS.csv`, `records/predictions/` | Predictions of the frozen models, written before the corresponding simulation or synthesis |
| `protocol/cases_*.json`, `code/e1_configs.json` | Registered configurations: 32 prospective memory cases (E1), schedule arms (E3), tile points (E4), real-input packs (E5), arrival-pattern workloads (E2) |
| `protocol/08_EXPERIMENT_LEDGER.csv`, `09_FAILURE_LEDGER.csv` | Every job and every failure |
| `code/` | Scripts as run (packer variant with a single-buffer schedule, testbench with event log and buffer-ownership monitor, simulation runner, Quartus driver, evaluations, tile enumeration, statistics, classical baselines) |
| `code/frozen_models/` | Aliases to the repository models (`spectral/hw_memory_model.py`, `spectral/cycle_model.py`, `scripts/analysis/cycle_model_check.py`, `scripts/analysis/fitrpt.py`), which are functionally identical to the frozen copies |
| `records/` | Compact result records: per-compilation and per-array memory evaluation, every simulated frame (`cycles/runs.csv`), tile enumeration, statistics, classical baselines, Chikusei feasibility, independent recomputations |
| `tools/` | `verify_records.py`, `compare_outputs.py`, `selftest_compare.py`, `selftest_runner.py`, `run_r4_reproduction_v2.py` |

## Results in brief (numbers in `records/`; sign convention: error = predicted - measured)

- **Memory model, prospective.** 32 configurations were registered.
  - 7 were refused by the packer (descriptor field limits).
  - 24 fitted; 1 did not fit the device, and the model had predicted that.
  - 22 of the 24 were predicted exactly; mean absolute error 0.29 blocks.
  - Over all 48 seed-1 fits of the campaign: 42 exact, 6 over-predicted by 1 to 7 blocks, none under-predicted; MAE
    0.5625 blocks.
  - No compiled configuration was predicted between 328 and 376 blocks, so the behaviour next to the 353-block
    device limit was untested here; it was tested later in `final_hardware_validation/` (NC1-NC8).
  - The absence of under-predictions is an observation on these configurations, not a guarantee.
- **Cycle model.**
  - 60 of 60 frames started from idle were cycle-exact (1 to 121 tiles).
  - Arrival patterns, 288 runs:
    - periodic sources were never under-predicted (at most 2.25 % over);
    - Bernoulli gaps were under-predicted in 14 of 72 runs, by at most 0.13 %, and over-predicted by at most 2.26 %;
    - bursty sources reached 6.2 % (both signs);
    - clustered sources were always under-predicted, by up to 24.2 %;
    - output stalls stayed within 0.91 %.
  - Frames that follow an interrupted frame took up to 17.8 % longer.
- **Double buffering, same RTL.** The double-buffered schedule needs 11 to 26 % fewer cycles than the single-buffered
  one, at a cost of 1 to 20 M20K blocks. The prediction is exact at full input rate. At a quarter of the input rate,
  the single-buffer prediction over-estimates the frame by up to 25.5 %.
- **Real 176-band windows.** 64 x 64 and 128 x 128 HyRANK windows were run: 12 packs, 6 distinct windows, 32 clean
  frame executions, 16 synthesis runs. All are bit-exact against the integer reference and all fit the device. No
  accuracy is defined at these sizes, and no board run was made.
- **Tile geometry.** 558 points were enumerated and 504 packed. Tile size 8 is Pareto-efficient for all six workloads;
  the other points trade memory for latency. Seven points were compiled and simulated.
- **Dioni validation accuracy.** No quantization, input-coding or stem effect was established. A spectral RBF-SVM
  reached a higher validation accuracy than every CNN evaluated. That is a descriptive single-fit comparison on one
  scene.
- **Large-window classification.** The Chikusei labels do not support a defensible 64 x 64 or 128 x 128 task under the
  registered rule, so no classification was run.

## Reproduction

1. Recompute the headline values from the compact records and compare them with the values derived from the complete
   records. Exact for counts, identifiers and decisions; floats within an absolute 1e-8 plus a relative 1e-9:

       source env.sh v3
       python validation_r4/tools/verify_records.py --out "$SS_WORK/verify_records.json"
       python validation_r4/tools/selftest_compare.py validation_r4

2. The complete raw records (simulation event logs, Quartus reports and projects without databases, training records,
   about 0.5 GB) are kept in a private validation archive. It is not part of this repository. Inside an extracted copy
   of it, `tools/run_r4_reproduction_v2.py` re-runs every analysis and compares each output with the archived one.
   It uses the same tolerance rules, reports every non-zero difference, and checks that no statistical decision
   changes.

   The comparator (`tools/compare_outputs.py`, revision 3) compares NaN and infinite values by class, never with the
   tolerance; checks the integer fields of the record CSV files (M20K blocks, measured cycles, tiles, frames, words)
   against a declared schema; reports the largest absolute difference of every compared number; and requires Markdown
   reports to be byte-identical. The runner verifies the extracted copy against its checksums, keeps verified copies of
   the archived outputs, removes only the designated outputs before running, and fails if any script does not write
   its outputs; with `--archive` it also checks that the archive is unchanged. `tools/selftest_compare.py` (62 cases)
   and `tools/selftest_runner.py` (14 cases) are the regression tests.
3. Re-running simulations or syntheses requires Verilator 5.052, cocotb 2.1.0, Quartus Prime Pro 26.3 for the
   A3CZ135BB18AE7S device, and the research directory layout these scripts expect:
   - an R4 directory containing `code/`, placed inside the V3 work tree;
   - `$V3/` in the case lists and prediction records stands for that work tree (`$CD/` for the EuroSAT-MS work
     tree one level above it).

   The scripts are published as run and are not wired into `env.sh`.

## Known limitations

- Up to three Quartus compilations ran concurrently, instead of the single compilation chain that had been planned.
  Each compilation used its own project directory, a fixed thread count and its assigned seed. Its recorded source
  hashes match its simulated pack. No cross-job contamination was found. Whether concurrency changed placement or
  Fmax was not tested.
- Synthesis used one device and one tool version. Fitter seeds changed Fmax by up to 9.4 % while the M20K count did
  not change. Two compilations of one configuration had restricted Fmax values below 250 MHz.
- The 16-bit `n_out` field of the standard packing refused two configurations with 32-channel stems at 128 x 128. The
  original experiments widened that field inside the packing process (`rtl/nout/`); this validation did not use the
  widening. Further format limits:
  - with 8-bit inputs split into two words, at most 248 bands;
  - no untiled 128 x 128 frame (14-bit address field);
  - no tile sizes 30 to 32 at 128 x 128.
- No board measurement, no formal verification and no power measurement belongs to this validation.

## Data

- HyRANK: Zenodo record 1222202, doi:10.5281/zenodo.1222202, CC BY 4.0 (see `docs/DATASETS.md`). The real-input
  windows come from the Dioni scene.
- Chikusei: labels were read only for the feasibility check and are not redistributed. Source: the Space Application
  Laboratory, University of Tokyo (CC BY 3.0). Cite N. Yokoya and A. Iwasaki, "Airborne hyperspectral data over
  Chikusei", Space Appl. Lab., Univ. Tokyo, Tech. Rep., May 2016, as the data provider asks.
