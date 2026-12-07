# Reproducing the experiments

The experiments were run as jobs of a queue. Every job's command, dependencies and final state are recorded in
`configs/`. This page explains how the pieces fit together and how to rerun them with this repository.

## Pipeline

1. **Data preparation** ([DATASETS.md](DATASETS.md)).
2. **Float training.** `software/training/train_geo.py` (EuroSAT-MS, So2Sat) and `spectral/train_budget.py` (So2Sat
   and HyRANK runs with epoch snapshots). HyRANK jobs run through `spectral/hyrank_run.py`, which installs the HyRANK
   loader and the D4 augmentation around the anchor pixel for that process only.
3. **Quantization and export.** `software/integer_reference/orig_pipeline.py` (`./ss pipe ...`) runs the drivers of
   `flow/`:
   - `pipe quant`: post-training quantization (W8A8);
   - `pipe qat`: quantization-aware training (for example W4A6);
   - `pipe hawq` and `pipe mixed`: Hessian-based sensitivity and mixed-precision assignment;
   - `--export <dir>`: writes the integer model (`model.json`, `model.npz`) and reference vectors (`vectors.npz`).
4. **Integer evaluation and statistics.** `scripts/s1_eval.py`, `scripts/tb1_eval.py`, `scripts/tbc_eval.py`
   (So2Sat validation), `scripts/hyrank_eval.py` (HyRANK validation), `scripts/so2sat_test_eval.py` and
   `scripts/hyrank_test_eval.py` (test splits), `scripts/final_eval.py` (EuroSAT-MS).
5. **Hardware.** Packing and RTL simulation (`rtl/m4g_r1/run_m4.py`), core-only compiles (`rtl/m4g_r1/quartus_m4.py`),
   board builds and experiments (`hardware/board/scripts/`); see [VERIFICATION.md](VERIFICATION.md) and
   [HARDWARE_SETUP.md](HARDWARE_SETUP.md).

## Configurations

**Model.** `ResNet8Geo` (`software/models/resnet8_geo.py`): a ResNet-8-style network with three residual stages,
configurable width (`--filters`), input bands and size, and stem type:

- `dense`: one 3x3 convolution;
- `fsvd<r>`: a 3x3 convolution to `r` channels followed by a 1x1 convolution (filter-SVD factorization);
- `pw<r>`: a 1x1 convolution to `r` channels followed by a 3x3 convolution (pointwise-first).

**Input coding.** 8 bits with one global range (`global_max_b8`, label F), per-band ranges with 8 bits (P8, R8 with a
robust quantile rule) or 6 bits (`perband_mse6_b6`, label X′), all calibrated on training data only.

**Quantization arms.** A: W8A8 post-training quantization. B: W4A6 quantization-aware training. C: mixed precision
(HAWQ sensitivity of the first seed's model, bit allocation by `flow.mixed` at a budget of 0.80, then W6A6-based QAT
with the derived bit widths, tag `hq0.80`). E: a low-rank body (`--filters 24 --layers s8.s16.s16.s16.f24.s16`) with
W4A6 QAT.

**HyRANK.** The configurations K1 to K8 and the comparisons Q1 to Q9 are defined in `spectral/hyrank_design.py`; the
factorization ranks were fixed by a mechanical rule on development seeds (`results/accuracy/hyrank_dev_selection.json`).
Development used seeds 0 and 1, confirmation used seeds 5 to 9, and Q4 (K5 against K2) is the primary comparison. Q8
and Q9 separate the effect of the factorized stem from the effect of the per-band 6-bit input. The protocol is in
`docs/protocols/HYRANK_PROTOCOL.md`.

**So2Sat.** The S1 comparison, the TB1 training-budget pilot, the TBC confirmation and the P0 budget pilot follow the
protocols in `docs/protocols/`. Their variants, arms and seeds appear in the job records (groups `s1.*`, `tb1.*`,
`tbc.*`, `p0.*`).

**EuroSAT-MS.** The jobs of the configuration family with a filter-SVD rank-8 stem and per-band 6-bit input
(`stfsvd8_mse6b6`, seed 5) are in `configs/jobs_eurosat_ms_cf1.json`.

**Synthetic.** The `v3.gen` jobs call `scripts/make_synthetic_cd.py` with the band count, size, stem and bit widths of
each hardware configuration. These networks have random weights.

## Job records

| File | Jobs | Content |
|---|---|---|
| `configs/jobs_v3.json` | 1,288 | So2Sat, HyRANK, synthetic generation, RTL and Quartus jobs |
| `configs/jobs_eurosat_ms_cf1.json` | 78 | Float training, PTQ, QAT and mixed-precision jobs of the EuroSAT-MS configurations |

Each record keeps `id`, `group`, `deps`, `gpu`, `cmd`, `state` (COMPLETED, FAILED or CANCELLED) and `rc`. Failed and
cancelled jobs are kept. Paths inside `cmd` use the tokens `V3/`, `CD/` and `SATX/` for the original work-tree roots
(see [configs/README.md](../configs/README.md)).

`scripts/job_command.py` prints the equivalent command for this repository:

```bash
python scripts/job_command.py configs/jobs_v3.json --list
python scripts/job_command.py configs/jobs_v3.json --group hyr.confirm.float
python scripts/job_command.py configs/jobs_eurosat_ms_cf1.json --group cf1.qat
```

Run the printed commands from the repository root, in dependency order (`deps`). Jobs whose code is not part of this
release are reported as such. These are jobs of RTL revisions before `m4g` (`m3`, `m4` to `m4f`), the queue tooling
(`enqueue_*.py`), the earlier co-design RTL checks (`cd rtl`) and a few one-off utilities. The released results of
those jobs are kept for completeness.

Hardware jobs recorded with revision `m4g` refer to `$SATX_V3_ROOT/00_Freeze_M4G/rtl/m4g/`. Create it with
`python scripts/make_m4g_reference.py`, which rebuilds `m4g` from `rtl/m4g_r1` and the recorded diff and checks the
hashes.

## Determinism

The synthetic networks are reproduced bit for bit on the CPU (the smoke test checks this). GPU training is not
expected to reproduce weights bit for bit, so retrained models can differ slightly from the recorded ones. The six
integer models used on the board are shipped in `models/exports/`, so the hardware steps can be repeated with exactly
those models.

## Differences from the code as it was run

The code was copied from the research workspace. The only edits are path settings that point to the release layout
instead of the workspace, and the corrections made after the first release; both are listed in
[RELEASE_CHANGES.md](RELEASE_CHANGES.md). RTL files are
byte-identical to the verified revision. Module docstrings still use the workspace names; the mapping is:

| Workspace path | Release path |
|---|---|
| `V3/02_Software/` | `spectral/` |
| `V3/03_RTL/m4g_r1/` | `rtl/m4g_r1/` |
| `V3/03_RTL/m4g/` | rebuilt by `scripts/make_m4g_reference.py` |
| `V3/03_RTL/m3/netgen_tile.py`, `CD/03_RTL/netgen_cd.py` | `rtl/packer/` |
| `V3/03_RTL/m4g_nout/` | `rtl/nout/` |
| `V3/03_RTL/quartus_timing.py` | `rtl/quartus_timing.py` |
| `V3/11_Board_Validation/rtl/`, `.../scripts/` | `hardware/board/rtl/`, `hardware/board/scripts/` |
| `SATX/02_Software/` | `software/` |
| `V3/scripts/`, `SATX/scripts/`, `CD/03_RTL/make_synthetic_cd.py` | `scripts/` |
| `ORIG/flow/` | `flow/` |
| `V3/01_Protocols/` | `docs/protocols/` |
| output folders (`04_Experiments`, `05_Checkpoints`, `06_Exports`, `06_Results`, `08_Datasets`, `03_RTL/sim`, ...) | same names under `$SATX_V3_ROOT`, `$SATX_CD_ROOT` or `$SATX_ROOT` |
