# Changes relative to the code as it was run

The code in this repository was copied from the research workspace. The only edits are the path settings
below, which point code locations to the release layout (output locations stay in the work tree, see
[INSTALLATION.md](INSTALLATION.md)). Every other code file and every RTL file is byte-identical to the copy
that was run. The scripts added for the release (`env.sh`, `ss`, `scripts/job_command.py`,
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
