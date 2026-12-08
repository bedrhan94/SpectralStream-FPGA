# Provenance of validation_r4/

Files were copied from the validation workspace. Copies are byte-identical, with the exceptions listed below.

## Path placeholder

In `protocol/cases_e2.json`, `cases_e3.json`, `cases_e4v.json`, `cases_e5.json` and `records/predictions/*.json`, two
absolute paths of the private work tree are replaced by literal placeholders:
- `$V3/` for the main work tree;
- `$CD/` for the work tree of the EuroSAT-MS experiments, one level above it.

Nothing else in these files was changed.

`tools/run_r4_reproduction_v2.py`: in the docstring, the file name of the private archive is replaced by "the private R4
validation archive".

## Literal patches

| File | Original | Public copy |
|---|---|---|
| `code/predict_r4.py` (docstring) | `byte copies of <R2 analysis folder name>;` | `byte copies of the R2 model files;` |
| `code/predict_r4.py` (docstring) | `(point estimate, Eq. 10 of <the project's write-up>)` | `(point estimate)` |
| `code/tile_enum_r4.py` (docstring) | `fixed geometries used in <the project's write-up>` | `fixed geometries used so far` |
| `protocol/03_R4_PROTOCOL.md` | four phrases referring to the private write-up and the publication steps | neutral wording (`publication steps`, `as used before R4`, `reported latency comparison`, `RTL, protocols and data are read only`) |

Code statements were not changed. The sha256 of every file as frozen is in `protocol/04_R4_FREEZE.json`. Three code
files were later changed by the amendments; their new sha256 values are in `protocol/AMENDMENTS.json`.

## Frozen models

The validation imported byte copies of four model files. In this repository, `code/frozen_models/*.py` are aliases
that load the corresponding repository modules:
- `analytical_model` → `spectral/cycle_model.py`
- `hw_cost_model_r2` → `spectral/hw_memory_model.py`
- `r2_cycle_model` → `scripts/analysis/cycle_model_check.py`
- `fitrpt` → `scripts/analysis/fitrpt.py`

An AST comparison found every function body and module-level constant identical between the frozen copies and these
modules. The exceptions are `main()` and the output-path constants of the cycle-model check script, which the
validation does not use. Each alias states the sha256 of the frozen copy it replaces.

## Not included

- the private archive builder;
- the Quartus wrapper for the local Windows installation;
- the environment script of the workspace;
- the one-time tool that generated the packer variant and the Quartus driver (both generated files are included);
- test vectors, simulation builds and event logs, Quartus projects and reports, training checkpoints, dataset files;
- the per-anchor validation predictions.

The headline numbers can be recomputed from `records/` with `tools/verify_records.py`.
