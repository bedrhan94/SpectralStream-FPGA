# Changes relative to the code as it was run

The separately registered R4 validation (`validation_r4/`) documents its own path placeholders and literal
patches in [validation_r4/PROVENANCE.md](../validation_r4/PROVENANCE.md). The final hardware experiments
(`final_hardware_validation/`) do the same in
[final_hardware_validation/PROVENANCE.md](../final_hardware_validation/PROVENANCE.md).

The code in this repository was copied from the research workspace. The only edits are the path settings
below, which point code locations to the release layout (output locations stay in the work tree, see
[INSTALLATION.md](INSTALLATION.md)). Every other code file and every RTL file is byte-identical to the copy
that was run, except `spectral/tiled_ref.py`, which was corrected after the first release (last section).
The scripts added for the release (`env.sh`, `ss`, `scripts/job_command.py`,
`scripts/make_m4g_reference.py`, `scripts/make_export_vectors.py`, `hardware/make_qbin.sh`, `verification/`)
are new files.

## `hardware/board/scripts/bv_board.py`

```diff
- QBIN = BV / "tools/qbin"
+ QBIN = Path(os.environ["SS_QBIN"])  # release layout
```

```diff
- import json
+ import json
+ import os
```

## `hardware/board/scripts/bv_build.py`

```diff
- from bv_common import BV, CASES
+ from bv_common import BV, BV_SRC, CASES
```

```diff
- sys.path.insert(0, str(V3 / "03_RTL"))
+ sys.path.insert(0, str(BV_SRC.parents[1] / "rtl"))  # release layout
```

```diff
- QBIN = BV / "tools/qbin"
+ QBIN = Path(os.environ["SS_QBIN"])  # release layout
```

```diff
- ORIG_PINS = Path("ORIG/rtl/harness/de23_lite_pins.qsf")
+ ORIG_PINS = BV_SRC / "de23_lite_pins.qsf"  # release layout
```

```diff
- shutil.copy(BV / "rtl" / f, src / f)
+ shutil.copy(BV_SRC / "rtl" / f, src / f)
```

```diff
- import hashlib
+ import hashlib
+ import os
```

## `hardware/board/scripts/bv_common.py`

```diff
- R1_RTL = V3 / "03_RTL/m4g_r1"  # maintenance revision (restart fix), owner authorization 2026-12-02
+ R1_RTL = Path(os.environ["SS_ROOT"]) / "rtl/m4g_r1"  # maintenance revision (restart fix); release layout
+ BV_SRC = Path(os.environ["SS_ROOT"]) / "hardware/board"  # release layout: harness RTL, pins
```

## `hardware/board/scripts/bv_pack.py`

```diff
- PACK_HASHES = json.loads((V3 / "00_Freeze_M4G/sim/PACK_HASHES.json").read_text())
+ PACK_HASHES = json.loads((Path(os.environ["SS_ROOT"]) / "results/rtl/pack_hashes_m4g.json").read_text())  # release layout
```

```diff
- import json
+ import json
+ import os
```

## `hardware/board/scripts/bv_r1_campaign.py`

```diff
- cmd = ["V3/scripts/v3x", "py",
+ cmd = [os.environ["SATX_PY"],  # release layout
```

```diff
- import json
+ import json
+ import os
```

## `hardware/board/scripts/bv_sim.py`

```diff
- from bv_common import BV, CASES
+ from bv_common import BV, BV_SRC, CASES
```

```diff
- BV / "rtl/bv_harness.sv", BV / "rtl/bv_sim_top.sv"]
+ BV_SRC / "rtl/bv_harness.sv", BV_SRC / "rtl/bv_sim_top.sv"]
```

```diff
- [BV / "rtl/bv_wiring.svh", p / "bv_cfg.svh"]
+ [BV_SRC / "rtl/bv_wiring.svh", p / "bv_cfg.svh"]
```

```diff
- includes=[p, BV / "rtl"]
+ includes=[p, BV_SRC / "rtl"]
```

## `hardware/board/scripts/bv_vectors.py`

```diff
- sys.path[:0] = [str(SATX / "scripts"), str(Path(os.environ.get("SATX_V3_ROOT", "")) / "02_Software")]
+ sys.path[:0] = [str(Path(os.environ["SS_ROOT"]) / "scripts"), str(Path(os.environ["SS_ROOT"]) / "spectral")]  # release layout
```

## `rtl/m4g_r1/m4_matrix.py`

```diff
- V3 = HERE.parents[1]
+ V3 = Path(os.environ["SATX_V3_ROOT"])  # release layout: work tree
```

## `rtl/m4g_r1/netgen_m4.py`

```diff
- CF1_RTL = SATX / "10_Spectral_CoDesign" / "03_RTL"
+ CF1_RTL = Path(os.environ["SS_ROOT"]) / "rtl" / "packer"  # release layout: netgen_cd.py and netgen_tile.py
```

```diff
- sys.path[:0] = [str(HERE.parent / "m3"), str(ORIG), str(CF1_RTL)]
+ sys.path[:0] = [str(CF1_RTL), str(ORIG)]
```

## `rtl/m4g_r1/quartus_m4.py`

```diff
- V3 = HERE.parents[1]
+ V3 = Path(os.environ["SATX_V3_ROOT"])  # release layout: work tree
```

```diff
- BIN = V3 / "03_RTL/quartus/bin/quartus/bin"
+ BIN = Path(os.environ["SS_QBIN"])  # release layout: directory of Quartus tool executables
```

```diff
- sys.path.insert(0, str(HERE.parent))
+ sys.path.insert(0, str(Path(os.environ["SS_ROOT"]) / "rtl"))  # release layout: quartus_timing.py
```

## `rtl/nout/nout_patch.py`

```diff
- M4G = V3 / "03_RTL/m4g"
+ M4G = Path(os.environ.get("SS_M4_DIR") or Path(__file__).resolve().parents[1] / "m4g_r1")  # release layout
```

```diff
- CF1_RTL = Path(os.environ["SATX_ROOT"]) / "10_Spectral_CoDesign" / "03_RTL"
+ CF1_RTL = Path(__file__).resolve().parents[1] / "packer"  # release layout
```

```diff
- str(M4G.parent / "m3")
+ str(M4G.parent / "packer")
```

## `rtl/nout/test_nout.py`

```diff
- nout_patch.M4G.parent / "m3"
+ nout_patch.M4G.parent / "packer"
```

## `rtl/packer/netgen_tile.py`

```diff
- CF1_RTL = SATX / "10_Spectral_CoDesign" / "03_RTL"
+ CF1_RTL = Path(__file__).resolve().parent  # release layout: netgen_cd.py is in this directory
```

## `scripts/cf1_eval.py`

```diff
- sys.path.insert(0, str(SATX / "scripts"))
+ sys.path.insert(0, str(Path(os.environ["SS_ROOT"]) / "scripts"))
```

## `scripts/hyrank_eval.py`

```diff
- sys.path[:0] = [str(V3 / "02_Software"), str(SATX / "scripts")]
+ sys.path[:0] = [str(Path(os.environ["SS_ROOT"]) / "spectral"), str(Path(os.environ["SS_ROOT"]) / "scripts")]
```

## `scripts/hyrank_test_eval.py`

```diff
- sys.path[:0] = [str(V3 / "02_Software"), str(V3 / "scripts"), str(SATX / "scripts")]
+ sys.path[:0] = [str(Path(os.environ["SS_ROOT"]) / "spectral"), str(Path(os.environ["SS_ROOT"]) / "scripts")]
```

## `scripts/s1_eval.py`

```diff
- sys.path.insert(0, str(SATX / "scripts"))
+ sys.path.insert(0, str(Path(os.environ["SS_ROOT"]) / "scripts"))
```

## `scripts/so2sat_test_eval.py`

```diff
- sys.path[:0] = [str(SATX / "scripts"), str(V3 / "02_Software")]
+ sys.path[:0] = [str(Path(os.environ["SS_ROOT"]) / "scripts"), str(Path(os.environ["SS_ROOT"]) / "spectral")]
```

## `scripts/tb1_eval.py`

```diff
- sys.path.insert(0, str(SATX / "scripts"))
+ sys.path.insert(0, str(Path(os.environ["SS_ROOT"]) / "scripts"))
```

## `scripts/tbc_eval.py`

```diff
- sys.path.insert(0, str(SATX / "scripts"))
+ sys.path.insert(0, str(Path(os.environ["SS_ROOT"]) / "scripts"))
```

## `software/dataloaders/eurosat.py`

```diff
- v3 = str(SATX / "10_Spectral_CoDesign" / "V3" / "02_Software")
+ v3 = str(Path(os.environ["SS_ROOT"]) / "spectral")  # release layout
```

```diff
- allp = json.loads((SATX / "10_Spectral_CoDesign" / "01_Protocols" / "ms_input_params_cd.json")
+ allp = json.loads((Path(os.environ["SS_ROOT"]) / "configs" / "ms_input_params_cd.json")
```

## `software/preprocessing/ms_input_quant.py`

```diff
- PARAMS = SATX / "02_Software" / "preprocessing" / "ms_input_quant_params.json"
+ PARAMS = Path(__file__).resolve().parent / "ms_input_quant_params.json"  # release layout
```

## `spectral/hyrank_run.py`

```diff
- "pipe": satx / "02_Software/integer_reference/orig_pipeline.py"
+ "pipe": Path(os.environ["SS_ROOT"]) / "software/integer_reference/orig_pipeline.py"
```

## `spectral/prepare_hyrank.py`

```diff
- sys.path.insert(0, str(SATX / "02_Software"))
+ sys.path.insert(0, str(Path(os.environ["SS_ROOT"]) / "software"))
```

```diff
- PROTO = V3 / "01_Protocols/HYRANK_PROTOCOL.md"
+ PROTO = Path(os.environ["SS_ROOT"]) / "docs/protocols/HYRANK_PROTOCOL.md"  # release layout
```

```diff
- str(PROTO.relative_to(V3))
+ "01_Protocols/HYRANK_PROTOCOL.md"
```

## `spectral/prepare_so2sat.py`

```diff
- sys.path.insert(0, str(SATX / "02_Software"))
+ sys.path.insert(0, str(Path(os.environ["SS_ROOT"]) / "software"))
```

## `spectral/test_tiled_ref.py`

```diff
- str(CD / "03_RTL/make_synthetic_cd.py")
+ str(Path(os.environ["SS_ROOT"]) / "scripts/make_synthetic_cd.py")
```

```diff
- sys.path.insert(0, str(V3 / "02_Software"))
+ sys.path.insert(0, str(Path(os.environ["SS_ROOT"]) / "spectral"))
```

## `spectral/train_budget.py`

```diff
- sys.path.insert(0, str(SATX / "02_Software/training"))
+ sys.path.insert(0, str(Path(os.environ["SS_ROOT"]) / "software/training"))
```

Paths of the original workspace are shown with the tokens `V3/`, `CD/`, `SATX/` and `ORIG/`
([configs/README.md](../configs/README.md)).

## Corrections and additions after the first release

### `spectral/tiled_ref.py` (correction)

The tiled software reference set the size of the final feature map to `H // 4, W // 4`. The network has two stride-2
layers (k = 3, s = 2, p = 1), which give `ceil(ceil(H / 2) / 2)`. For an image whose height or width is not a multiple
of 4, the last row or column of the final map was therefore not computed, and the pooled sums and logits were wrong.
Every recorded experiment uses sizes in {16, 32, 64, 128}, where both values agree, so no recorded result is affected.
The packer (`rtl/m4g_r1/netgen_m4.py`) takes the size from the exported layer chain and was not affected. The size is
now propagated through the layer chain by the new function `final_hw`:

```diff
-    Hf, Wf = H // 4, W // 4
+    Hf, Wf = final_hw(q, (H, W))
```

The docstrings of the module and of `tiled_forward` were updated accordingly. On two real exports (So2Sat 10 x 32 x 32
and EuroSAT-MS 13 x 64 x 64), cropped to six sizes and run with three tilings, the earlier version was wrong in all 30
cases with a size not divisible by 4, and the corrected one was exact in all 36 cases
(`results/rtl/tiled_ref_sizes.json`). Step 5 of the smoke test runs the same check
(`verification/check_tiled_ref_sizes.py`).

### Earlier cost model and the new models

`spectral/hw_cost_model.py` is kept as it was run. Its block-memory estimate omits several small tables of the RTL and
places every memory below `MLAB_BITS` bits in logic. The default in the code is 1,280 bits; the value fitted by
`scripts/hw_model_validate.py` is 20,480 bits (`results/hardware/hw_model_validation.json`). On the 363 successful
core-only compiles of the m4g grid and the HyRANK candidates, the default over-predicted every compile, by up to 27
blocks, and the fitted value under-predicted 237 of them, by up to 20 blocks (`results/analysis/memory_model.json`,
`r1_1280` and `r1_fit`).

`spectral/hw_memory_model.py` replaces the memory part. It lists every array of the core and has one fitted parameter,
the depth from which a read-only table is placed in block memory. On the same compiles and on the seven board designs
it never predicted fewer M20K blocks than the fitter used. `spectral/cycle_model.py` is the analytical cycle model; its
constants are read off the RTL and none is fitted. It reproduced every recorded cycle count of runs without input gaps
or output stalls, and the board cycle counter (`results/analysis/cycle_model.json`).

### Added files

| Path | Content |
|---|---|
| `spectral/hw_memory_model.py`, `spectral/cycle_model.py` | The two models above |
| `scripts/hw_model_validate.py` | Calibration of the earlier cost model, as run (path setting below) |
| `scripts/analysis/memory_model_check.py`, `fitrpt.py`, `cycle_model_check.py` | Checks of the two models against the recorded compiles, simulations and board runs. They read records of the work tree (fitter reports, simulation summaries) that are not in this repository |
| `scripts/analysis/stats_reproduce.py` | Recomputes the HyRANK test statistics from the stored predictions, then runs post-hoc sensitivity analyses. Needs only this repository and numpy |
| `results/analysis/` | Outputs of the three analysis scripts |
| `results/accuracy/hyrank_test_preds/`, `results/accuracy/so2sat_test_preds/` | Stored test predictions |
| `results/board/builds/<case>/` | Build records of the seven board designs |
| `results/rtl/tiled_ref_sizes.json` | Check of the tiled reference for sizes not divisible by 4 |
| `results/freeze/V3_FREEZE_redacted.json` | Record written before the test splits were opened, with one free-text field withheld |
| `verification/check_tiled_ref_sizes.py` | Step 5 of the smoke test |

Path setting of `scripts/hw_model_validate.py`:

```diff
- sys.path.insert(0, str(V3 / "02_Software"))
+ sys.path.insert(0, str(Path(os.environ["SS_ROOT"]) / "spectral"))  # release layout
```

The two models and the analysis scripts were adapted to the release layout: module docstrings, import paths, the
output location (`$SS_ANALYSIS_OUT`), and, in `cycle_model_check.py`, the source of the board resource split, which is
now read from `results/board/builds/<case>/build.json`. Their outputs equal those of the scripts as they were run,
apart from file names, the key `cycles_by_input` and tokenized paths.
