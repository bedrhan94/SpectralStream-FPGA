# SpectralStream-FPGA

Memory-bounded FPGA accelerator for multispectral and hyperspectral CNN inference using spectral streaming and
spatial tiling.

The accelerator runs a complete quantized ResNet-8-style classifier on chip, from the integer-coded input pixels to the
class index, on an Intel Agilex 3 FPGA (Terasic DE23-Lite, A3CZ135BB18AE7S). It never stores the input cube. Pixels arrive as a
band-interleaved stream, and a streaming unit computes the first convolution (the stem) from a few buffered image
rows while it accumulates the bands group by group. A shared, descriptor-driven convolution core runs the rest of the
network tile by tile and recomputes tile borders (halos) instead of keeping full-size feature maps. A small head does
the global pooling, the fully connected layer and the arg-max on chip.

This repository contains the final RTL revision (`m4g_r1`), the packer that turns an integer model into ROM images
and schedule tables, the integer reference model the RTL is checked against, the training and quantization code, the
Verilator/cocotb testbenches, the Quartus and board-validation scripts, the recorded job definitions, and compact
result records of the experiments.

## How it works

| Stage | Module | What it does |
|---|---|---|
| Stem (spectral streaming) | `rtl/m4g_r1/stream_conv_v4.sv` | Takes pixels as `ceil(C/8)` words of 8 bands, keeps `LB_ROWS` (4) rows in a line buffer, accumulates the 3x3 (or 1x1) taps over all band groups and requantizes once per output. Supports a runtime crop and output window, so it can compute one tile's stem with its halo. |
| Body | `rtl/m4g_r1/net_core_m4.sv` | One 8x8 multiply-accumulate engine executes the remaining layers from layer descriptors: convolution, projection shortcut and residual additions with integer requantization. Activations live in four region memories; the stem map is region S. |
| Tiling | `rtl/m4g_r1/m4_top.sv` + `rtl/m4g_r1/netgen_m4.py` | The final feature map is cut into `tf x tf` tiles. The packer derives each tile's input regions backwards through the layers, so overlapping halos are recomputed. In *tile* stem mode the stream unit writes each tile's stem into one half of S while the core works on the previous tile (double buffering). In *full* stem mode one pass writes the whole stem map and each tile reads its window. |
| Head | `rtl/m4g_r1/m4_head.sv` | Integer global pooling over all final-map positions of all tiles, the fully connected layer and the arg-max. |
| Frame control | `rtl/m4g_r1/m4_top.sv` | `start_frame` starts or restarts a frame at any time; per-frame cycle counters. `m4g_r1` gates the stem writer during a restart (see `rtl/m4g_r1/m4_top_r1.diff`). |

The arithmetic is defined by `flow/quant.py` (`int_forward`): per-channel symmetric integer weights, per-tensor
activation scales, requantization `y = (acc * M + 2^(sh-1)) >> sh` with clamping, and 16-bit residual paths. The RTL
is checked against it without tolerance. More detail: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Supported inputs

The same RTL is configured per network by the packer (number of bands, image size, stem type, bit widths, tiling).
The released experiments cover:

| Workload | Bands x size | Source |
|---|---|---|
| EuroSAT multispectral | 13 x 64 x 64 | Sentinel-2 (public dataset) |
| So2Sat LCZ42 | 10 x 32 x 32 | Sentinel-2 bands of the public dataset |
| HyRANK | 176 x 16 x 16 patches | Real hyperspectral scenes (public dataset) |
| Synthetic | 3, 13, 37, 202 bands x 32 to 128 | Random-weight networks for hardware evaluation only; they have no classification meaning |

Stem variants: dense 3x3, filter-SVD (`fsvd<r>`: 3x3 to `r` channels, then 1x1) and pointwise-first (`pw<r>`: 1x1 to
`r` channels, then 3x3). Input coding: 8-bit with a global range, or per-band ranges with 8 or 6 bits.

## Repository layout

| Path | Contents |
|---|---|
| `rtl/m4g_r1/` | Accelerator RTL, packer (`netgen_m4.py`), Verilator/cocotb runner and test, verification matrix, core-only Quartus compile |
| `rtl/packer/` | Base packing of weights, constants and layer plan (`netgen_cd.py`), tile geometry (`netgen_tile.py`) |
| `rtl/nout/` | Process-local widening of one descriptor field for 32-channel stems at 128 x 128 |
| `rtl/quartus_timing.py` | Strict Quartus timing-report parser |
| `hardware/board/` | DE23-Lite top level, board harness RTL, pin assignments, build / programming / System Console scripts |
| `flow/` | Integer quantization flow: PTQ, QAT, HAWQ sensitivity, mixed precision, `int_forward`, export |
| `software/` | Data loaders, `ResNet8Geo` model, training driver, pipeline driver, EuroSAT-MS preprocessing |
| `spectral/` | So2Sat and HyRANK preparation and loaders, HyRANK design, budget training, tiled reference model, block-memory and cycle models (`hw_memory_model.py`, `cycle_model.py`; `hw_cost_model.py` is the earlier cost model) |
| `scripts/` | Synthetic network generator, dataset download, evaluation and statistics scripts, helpers; `scripts/analysis/`: checks of the memory and cycle models, reproduction of the test statistics |
| `configs/` | Executed job definitions (`jobs_*.json`) and input-calibration parameters |
| `models/exports/` | Integer exports (weights and layer metadata) of the six board-validated configurations |
| `results/` | Result records (JSON) of accuracy, RTL, synthesis and board experiments |
| `validation_r4/` | Separately registered validation of the frozen models (prospective synthesis, schedule ablation, arrival patterns, real-input packs, tile enumeration, Dioni baselines): code as run, protocol, compact records, verification tools |
| `final_hardware_validation/` | Two registered hardware experiments: physical comparison of the single- and double-buffered stem schedules (EuroSAT-MS, 250 MHz) and a near-capacity test of the frozen memory model (NC1-NC8); protocols, compact records, scripts as run, re-derivation tool |
| `verification/` | Smoke test |
| `docs/` | Architecture, installation, datasets, reproduction, hardware, verification, results guide, protocols |

## Quick start

Requirements: Linux, Python 3.12, Verilator 5.x. Quartus Prime Pro and the board are only needed for the hardware
steps.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
verification/smoke_test.sh
```

The smoke test needs no dataset and no training. It regenerates a synthetic 3-band network, checks it against a
recorded digest, packs it and simulates the `m4g_r1` RTL against the integer reference in two configurations (full
stem map, and tile-aware streaming with nine tiles), with random input gaps, backpressure and a mid-frame restart.
It also compares the frame cycle counts with the recorded verification matrix, and it checks the tiled
software reference for image sizes that are not multiples of 4. See
[docs/VERIFICATION.md](docs/VERIFICATION.md).

Simulating one of the shipped real-data models:

```bash
source env.sh v3
python rtl/m4g_r1/run_m4.py --export models/exports/HyRANK/hys_F_dense_f16_s10_e075_w4a6 \
    --tf 4 --stem_mode full --n 2 --pattern random --tag demo
cat "$SATX_V3_ROOT/03_RTL/sim/m4/demo/hys_F_dense_f16_s10_e075_w4a6_full_tf4_random/summary.json"
```

## Documentation

- [docs/INSTALLATION.md](docs/INSTALLATION.md): software and tool dependencies, environment variables
- [docs/DATASETS.md](docs/DATASETS.md): official sources, licenses, download and preparation
- [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md): training, quantization, export, evaluation and the job records
- [docs/VERIFICATION.md](docs/VERIFICATION.md): what each verification mode checks
- [docs/HARDWARE_SETUP.md](docs/HARDWARE_SETUP.md): Quartus compiles, board build, programming and board experiments
- [docs/RESULTS_GUIDE.md](docs/RESULTS_GUIDE.md): data dictionary and provenance of `results/`
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): accelerator structure and schedule

## Known limitations

- **Accuracy.** Low-precision and factorized-stem configurations are compared with dense baselines in
  `results/accuracy/`. The records contain differences in both directions and wide intervals; nothing in this
  repository shows that the accelerator preserves the accuracy of a floating-point model. On HyRANK, accuracy on the
  second scene (cross-scene test) is far below the accuracy on the training scene.
- **Synthetic workloads.** The 202-band configurations use random-weight networks and synthetic inputs. They measure
  memory, timing and cycles only. Real 176-band HyRANK windows of 64 x 64 and 128 x 128 pixels were executed in RTL
  simulation and synthesis with trained weights (`validation_r4/`), but no accuracy is defined for them.
- **Timing.** Core-only compiles and board builds were made with Quartus Prime Pro 26.3 for one device. Board builds
  ran at 250 MHz, except the 202-band synthetic build, which ran at 225 MHz. The near-capacity compiles of
  `final_hardware_validation/` fit the device but were not timing-closed at a board clock and were not run on the board.
- **Energy.** Quartus power-analyzer values in `results/hardware/` are estimates. Physical electrical measurements
  are not released: their instrument documentation is incomplete, so they remain provisional.
- **Board correctness checks.** Most board frames were checked through a CRC-32 over all logits plus the class. A
  CRC match is not a direct comparison of every value; full logit read-back was done on subsets
  ([docs/VERIFICATION.md](docs/VERIFICATION.md)).
- **Restart.** Revision `m4g` could accept one stale word after a mid-frame restart. `m4g_r1` fixes this. The recorded
  restart tests after the fix cover only part of the possible restart cycles, so they bound the failure rate only under
  additional assumptions.
- **Configurations not built for the board.** Some configurations (for example HyRANK K8) were simulated and compiled
  core-only, but not built as board designs.
- **Retraining.** GPU training is not expected to reproduce the weights bit for bit. The shipped exports let the
  hardware steps be repeated with the exact models used on the board.
- **Corrections after the first release.** A size error of the tiled software reference was fixed, and a
  complete block-memory model replaces the memory part of the earlier cost model ([docs/RELEASE_CHANGES.md](docs/RELEASE_CHANGES.md)).

## Development notes

The software, RTL and documentation were written with substantial assistance from a generative AI coding assistant
(Claude, Anthropic, used through Claude Code). The experimental results in `results/` come from the recorded runs
listed in `configs/`.

## License

MIT, see [LICENSE](LICENSE). The datasets are not included and keep their own licenses
([docs/DATASETS.md](docs/DATASETS.md)). Quartus Prime and Intel/Altera IP are not included; the board build generates
the required IP cores with the vendor tools under their own license.
