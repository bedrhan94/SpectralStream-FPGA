# Installation

## Software

The experiments ran on Ubuntu 24.04 (WSL 2) with:

| Component | Version used |
|---|---|
| Python | 3.12.3 |
| PyTorch | 2.7.1 (CUDA 12.8 build) |
| NumPy | 2.2.6 |
| cocotb | 2.1.0 |
| Verilator | 5.052 |
| h5py | 3.16.0 (So2Sat preparation) |
| tifffile | 2025.10.16 (HyRANK and EuroSAT-MS preparation) |

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt   # pick the PyTorch build for your CUDA version if you train on a GPU
```

Verilator must be on `PATH` (`verilator --version`). The RTL tests use cocotb's Python runner, which builds the
simulator itself.

Training used one NVIDIA GPU. RTL simulation, packing, evaluation of integer models and the smoke test run on the CPU.

## Environment

All drivers read a few environment variables. Source `env.sh` from the repository root:

```bash
source env.sh v3    # So2Sat, HyRANK, synthetic workloads, RTL, Quartus and board scripts (default)
source env.sh cd    # EuroSAT multispectral
```

| Variable | Default | Meaning |
|---|---|---|
| `SS_ROOT` | repository root | code location |
| `SS_WORK` | `$SS_ROOT/work` | work tree for everything generated; set it before sourcing to use another disk |
| `SATX_ROOT`, `SATX_CD_ROOT`, `SATX_V3_ROOT` | inside `$SS_WORK` | work-tree roots read by the drivers |
| `SATX_EXP_ROOT`, `SATX_CKPT_ROOT`, `SATX_EXPORT_ROOT` | per mode | experiment registry, checkpoints, integer exports |
| `SATX_PY` | `python3` on `PATH` | interpreter used for sub-processes |
| `SS_QBIN` | `$SS_WORK/qbin` | directory with the Quartus tool executables (hardware steps only) |
| `SS_M4_DIR` | `rtl/m4g_r1` | RTL directory used by `rtl/nout/` |

The variable names `SATX_*` and `ORIG_ROOT` come from the original experiment code and are kept so that the drivers
run unchanged. The work tree reproduces the layout the drivers expect (for example
`$SATX_V3_ROOT/03_RTL/sim/m4/<tag>/` for RTL runs and `$SATX_V3_ROOT/06_Exports/` for integer exports).

`./ss` runs the pipeline commands that appear in the job records (`./ss v3 py <script>`, `./ss train`, `./ss pipe`,
...); see the header of `ss` and [REPRODUCIBILITY.md](REPRODUCIBILITY.md).

## Hardware tools (optional)

- Quartus Prime Pro 26.3 with Agilex 3 device support, for the core-only compiles and the board builds.
- A Terasic DE23-Lite board and its USB-Blaster III driver, for the board experiments.

See [HARDWARE_SETUP.md](HARDWARE_SETUP.md).
