# Integer model exports

`exports/` contains the integer models of the six real-data configurations that were built and run on the board.
Each folder holds `model.json` (layer list, bit widths, scales, validation accuracy of the integer model) and
`model.npz` (integer weights, bias, requantization multipliers and shifts, classifier). They are the inputs of the
packer (`rtl/m4g_r1/netgen_m4.py`) and of `flow.quant.load_export` / `int_forward`.

| Folder | Board case | Configuration |
|---|---|---|
| `HyRANK/hys_F_dense_f16_s10_e075_w4a6` | `hyrank_K2` | HyRANK K2: global 8-bit input, dense stem, W4A6 QAT, seed 10 |
| `HyRANK/hys_F_dense_f16_s10_e075_w8a8` | `hyrank_K1` | HyRANK K1: global 8-bit input, dense stem, W8A8 PTQ, seed 10 |
| `HyRANK/hys_Xp_fsvd8_f16_s10_e075_w4a6` | `hyrank_K5` | HyRANK K5: per-band 6-bit input, filter-SVD rank-8 stem, W4A6 QAT, seed 10 |
| `HyRANK/hys_Xp_pw16_f16_s10_e075_w4a6` | `hyrank_K6` | HyRANK K6: per-band 6-bit input, pointwise-first 16 stem, W4A6 QAT, seed 10 |
| `So2Sat_LCZ42/s1_F_f16_s0_w4a6_qat` | `so2sat_F` | So2Sat: global 8-bit input, dense stem, W4A6 QAT, seed 0 |
| `EuroSAT_Multispectral/f24_Ls8.s16.s16.s16.f24.s16_stfsvd8_mse6b6_s5_w4a6_qat` | `eurosat_cf1` | EuroSAT-MS: per-band 6-bit input, filter-SVD rank-8 stem, low-rank body, W4A6 QAT, seed 5 |

The board cases were chosen by role (reference, stem variants, 8-bit representative, tiled schedule) before any
board result existed, not by accuracy.

The reference vectors (`vectors.npz`) of the original exports are not included because they contain dataset images.
`scripts/make_export_vectors.py` recreates them from the prepared validation split.

The models were trained on public datasets ([docs/DATASETS.md](../docs/DATASETS.md)): HyRANK and So2Sat LCZ42 under
CC BY 4.0, EuroSAT under the MIT license.
