# Datasets

No dataset is included in this repository. Download each one from its official source and accept its license. All
prepared files go into the work tree (`$SS_WORK`, see [INSTALLATION.md](INSTALLATION.md)).

| Dataset | Official source | License | Used for |
|---|---|---|---|
| EuroSAT (multispectral, 13 bands, 64 x 64) | Zenodo record 7711810, doi:10.5281/zenodo.7711810 | MIT | EuroSAT-MS models |
| So2Sat LCZ42, version 4 | Hugging Face `zhu-xlab/So2Sat-LCZ42`, folder `v4` (linked from github.com/zhu-xlab/So2Sat-LCZ42) | CC BY 4.0 | So2Sat models (10 Sentinel-2 bands, 32 x 32) |
| HyRANK hyperspectral satellite dataset I | Zenodo record 1222202, doi:10.5281/zenodo.1222202 (`HyRANK_satellite.zip`) | CC BY 4.0 | HyRANK models (176 bands, 16 x 16 patches) |

The synthetic 202-band workloads need no data: `scripts/make_synthetic_cd.py` generates random-weight networks and
test inputs. They are for hardware evaluation only.

## EuroSAT multispectral

```bash
./ss cd fetch eurosat_ms --allow_large   # 2.1 GB archive and the published split lists, checksums verified
./ss cd prepare_ms                        # uint16 cache and split manifests
```

The split lists are those of Neumann et al. (2019) as distributed by TorchGeo at a pinned commit (see
`scripts/fetch_dataset.py` for URLs and checksums). The input calibration parameters were computed from the training
split only; they are shipped in `software/preprocessing/ms_input_quant_params.json` and
`configs/ms_input_params_cd.json`, and the loader converts the cache on the fly.

## So2Sat LCZ42

```bash
source env.sh v3
bash scripts/fetch_so2sat.sh            # training.h5.gz, testing.h5.gz and the geo files; sha256 verified
python spectral/prepare_so2sat.py       # caches, city-disjoint split, duplicate checks, input parameters
```

`validation.h5.gz` is not downloaded: its cities are the test cities. The validation split is formed from whole
training cities by a fixed rule (`docs/protocols/SO2SAT_DATA_PROTOCOL.md`). Only Sentinel-2 bands are read.

## HyRANK

Download `HyRANK_satellite.zip` from the Zenodo record (415,652,689 bytes; md5 `a940e79ffa65a6b28174b0d2b3ce8836`
as listed by Zenodo; sha256 `a929d0dd09fad59cb2750f89ca63308675dc3914c1c7999bfa3f3d2b082af10c`) and extract it so that
the TIFF files are in place:

```bash
source env.sh v3
D=$SATX_V3_ROOT/08_Datasets/HyRANK
mkdir -p "$D/raw" "$D/extracted" "$D/meta"
# place the downloaded HyRANK_satellite.zip in $D/raw, then:
unzip -q "$D/raw/HyRANK_satellite.zip" -d "$D/extracted"   # -> $D/extracted/HyRANK_satellite/TrainingSet/...
cp configs/hyrank_extracted_sha256.txt "$D/meta/extracted_sha256.txt"
python spectral/prepare_hyrank.py
```

`prepare_hyrank.py` checks the sha256 of the seven extracted TIFF files and of the protocol
(`docs/protocols/HYRANK_PROTOCOL.md`). It then splits the Dioni scene into spatially disjoint training and validation
blocks, keeps the Loukia scene as the test scene, runs the leakage checks (footprint disjointness, duplicate patches,
duplicate pixel spectra between the scenes) and computes the input calibration from training pixels only.

## Test splits

The So2Sat test split and the HyRANK Loukia scene are written to `sealed/` subdirectories with read-only permissions
and recorded hashes. The loaders (`spectral/so2sat.py`, `spectral/hyrank.py`) return them only when
`$SATX_V3_ROOT/06_Results/V3_FREEZE.json` exists and the environment variable `SATX_SEALED_EVAL` equals that file's
sha256, and they log every access. In the recorded experiments the freeze record fixed the methods, baselines,
metrics and analysis before the tests were opened. Create your own record before evaluating on the test splits.

## Preparation records

`results/datasets/` holds the preparation audits of the recorded runs: input hashes, split construction, duplicate
and leakage checks and output hashes. A new preparation can be compared with them.
