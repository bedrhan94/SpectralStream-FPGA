| Seeds | Contrast | a − b mean (pts) | paired-t 95 % | sign-flip p | polygon boot | two-level boot | val-block boot | Holm p | established |
|---|---|---|---|---|---|---|---|---|---|
| 5–9 | quantization (INT - FP32-code, F input): F/dense/w8a8 − F/dense/fp32 | -0.22 | [-0.62, +0.17] | 0.250 | [-0.59, +0.15] | [-0.92, +0.36] | [-0.49, +0.09] | 0.577 | no |
| 5–9 | quantization (INT - FP32-code, F input): F/dense/w4a6 − F/dense/fp32 | +0.12 | [-0.95, +1.18] | 0.812 | [-1.20, +1.56] | [-1.43, +1.87] | [-1.29, +1.33] | 0.773 | no |
| 5–9 | quantization (INT - FP32-code, F input): F/fsvd8/w4a6 − F/fsvd8/fp32 | +0.45 | [-0.59, +1.50] | 0.312 | [-0.55, +1.53] | [-0.96, +1.77] | [-0.42, +1.48] | 0.594 | no |
| 5–9 | quantization (INT - FP32-code, F input): F/pw16/w4a6 − F/pw16/fp32 | +2.28 | [-0.61, +5.17] | 0.125 | [-0.01, +4.75] | [-0.93, +6.02] | [-0.63, +5.81] | 0.373 | no |
| 5–9 | input quantization (FP32-code F - FP32-native F): F/dense/fp32 − NF/dense/fp32 | +0.29 | [-2.42, +3.01] | 0.812 | [-0.47, +1.13] | [-2.24, +3.08] | [-0.69, +1.16] | 0.779 | no |
| 5–9 | input quantization (FP32-code F - FP32-native F): F/fsvd8/fp32 − NF/fsvd8/fp32 | +0.68 | [-0.72, +2.07] | 0.312 | [-0.72, +2.00] | [-1.60, +2.67] | [-0.67, +1.66] | 0.750 | no |
| 5–9 | input quantization (FP32-code F - FP32-native F): F/pw16/fp32 − NF/pw16/fp32 | -1.60 | [-5.80, +2.60] | 0.375 | [-3.44, +0.09] | [-5.43, +1.55] | [-4.00, +0.34] | 0.750 | no |
| 5–9 | stem within input F at w4a6: F/fsvd8/w4a6 − F/dense/w4a6 | +1.35 | [-0.14, +2.84] | 0.062 | [-1.49, +4.57] | [-2.19, +4.99] | [-0.80, +3.60] | 0.460 | no |
| 5–9 | stem within input F at w4a6: F/pw16/w4a6 − F/dense/w4a6 | +1.48 | [-2.83, +5.79] | 0.438 | [-2.18, +5.60] | [-3.22, +6.62] | [-0.45, +3.13] | 1.000 | no |
| 5–9 | stem within input F at fp32: F/fsvd8/fp32 − F/dense/fp32 | +1.02 | [-0.96, +2.99] | 0.250 | [-2.21, +4.81] | [-2.94, +5.11] | [-1.88, +4.27] | 1.000 | no |
| 5–9 | stem within input F at fp32: F/pw16/fp32 − F/dense/fp32 | -0.68 | [-4.37, +3.00] | 0.562 | [-4.81, +4.41] | [-5.98, +4.96] | [-3.59, +2.61] | 1.000 | no |
| 5–9 | stem within input Xp at w4a6: Xp/fsvd8/w4a6 − Xp/dense/w4a6 | -1.03 | [-4.32, +2.25] | 0.562 | [-3.62, +1.24] | [-5.37, +2.48] | [-2.63, +0.84] | 1.000 | no |
| 5–9 | stem within input Xp at w4a6: Xp/pw16/w4a6 − Xp/dense/w4a6 | -1.86 | [-4.72, +0.99] | 0.188 | [-4.27, +0.53] | [-5.83, +1.55] | [-3.39, +0.04] | 0.865 | no |
| 5–9 | stem within input Xp at fp32: Xp/fsvd8/fp32 − Xp/dense/fp32 | -0.35 | [-2.82, +2.12] | 0.812 | [-2.36, +1.72] | [-4.16, +3.06] | [-1.96, +1.12] | 1.000 | no |
| 5–9 | stem within input Xp at fp32: Xp/pw16/fp32 − Xp/dense/fp32 | -2.43 | [-3.92, -0.94] | 0.062 | [-4.94, +0.16] | [-5.96, +1.06] | [-4.10, -0.31] | 0.085 | no |
| 5–9 | input within stem (X' - F) at w4a6: Xp/dense/w4a6 − F/dense/w4a6 | +2.11 | [-0.43, +4.65] | 0.125 | [-0.40, +4.94] | [-1.76, +5.80] | [+0.85, +3.67] | 0.247 | no |
| 5–9 | input within stem (X' - F) at w4a6: Xp/fsvd8/w4a6 − F/fsvd8/w4a6 | -0.28 | [-3.43, +2.88] | 0.875 | [-4.60, +2.85] | [-5.60, +4.09] | [-3.82, +2.79] | 0.948 | no |
| 5–9 | input within stem (X' - F) at w4a6: Xp/pw16/w4a6 − F/pw16/w4a6 | -1.24 | [-5.59, +3.11] | 0.500 | [-5.83, +2.61] | [-6.82, +4.48] | [-3.60, +0.79] | 0.948 | no |
| 10–12 | quantization (INT - FP32-code, F input): ('F', 'dense', 'w8a8') − ('F', 'dense', 'fp32') | missing cells | | | | | | | |
| 10–12 | quantization (INT - FP32-code, F input): F/dense/w4a6 − F/dense/fp32 | -0.15 | [-1.71, +1.40] | 0.750 | [-1.59, +1.26] | [-1.90, +1.66] | [-0.64, +0.59] | 1.000 | no |
| 10–12 | quantization (INT - FP32-code, F input): F/fsvd8/w4a6 − F/fsvd8/fp32 | +0.55 | [-0.72, +1.82] | 0.250 | [-0.14, +1.21] | [-0.44, +1.66] | [-0.17, +1.41] | 0.613 | no |
| 10–12 | quantization (INT - FP32-code, F input): F/pw16/w4a6 − F/pw16/fp32 | -0.26 | [-2.09, +1.58] | 1.000 | [-3.29, +2.54] | [-4.00, +3.12] | [-3.80, +4.08] | 1.000 | no |
| 10–12 | input quantization (FP32-code F - FP32-native F): ('F', 'dense', 'fp32') − ('NF', 'dense', 'fp32') | missing cells | | | | | | | |
| 10–12 | input quantization (FP32-code F - FP32-native F): ('F', 'fsvd8', 'fp32') − ('NF', 'fsvd8', 'fp32') | missing cells | | | | | | | |
| 10–12 | input quantization (FP32-code F - FP32-native F): ('F', 'pw16', 'fp32') − ('NF', 'pw16', 'fp32') | missing cells | | | | | | | |
| 10–12 | stem within input F at w4a6: F/fsvd8/w4a6 − F/dense/w4a6 | -1.25 | [-11.02, +8.52] | 0.750 | [-3.47, +0.93] | [-6.85, +3.00] | [-3.36, +1.32] | 1.000 | no |
| 10–12 | stem within input F at w4a6: F/pw16/w4a6 − F/dense/w4a6 | +1.70 | [-6.39, +9.79] | 1.000 | [-1.26, +4.69] | [-2.76, +6.35] | [-1.59, +5.69] | 1.000 | no |
| 10–12 | stem within input F at fp32: F/fsvd8/fp32 − F/dense/fp32 | -1.95 | [-10.25, +6.35] | 0.500 | [-5.19, +1.17] | [-8.03, +2.43] | [-4.72, +0.97] | 1.000 | no |
| 10–12 | stem within input F at fp32: F/pw16/fp32 − F/dense/fp32 | +1.80 | [-5.51, +9.12] | 0.500 | [-0.70, +4.28] | [-2.22, +6.26] | [+0.37, +3.40] | 1.000 | no |
| 10–12 | stem within input Xp at w4a6: Xp/fsvd8/w4a6 − Xp/dense/w4a6 | +0.70 | [-4.85, +6.25] | 0.750 | [-1.40, +3.56] | [-3.05, +5.02] | [-1.23, +2.96] | 1.000 | no |
| 10–12 | stem within input Xp at w4a6: Xp/pw16/w4a6 − Xp/dense/w4a6 | +0.15 | [-7.68, +7.97] | 1.000 | [-2.41, +2.80] | [-4.13, +5.26] | [-2.19, +2.18] | 1.000 | no |
| 10–12 | stem within input Xp at fp32: Xp/fsvd8/fp32 − Xp/dense/fp32 | +0.06 | [-3.24, +3.36] | 1.000 | [-1.34, +1.48] | [-2.59, +2.27] | [-1.11, +1.39] | 1.000 | no |
| 10–12 | stem within input Xp at fp32: Xp/pw16/fp32 − Xp/dense/fp32 | +0.25 | [-1.66, +2.16] | 0.750 | [-2.51, +3.67] | [-3.48, +4.68] | [-2.25, +3.39] | 1.000 | no |
| 10–12 | input within stem (X' - F) at w4a6: Xp/dense/w4a6 − F/dense/w4a6 | +0.73 | [-0.10, +1.56] | 0.250 | [-1.58, +2.98] | [-2.22, +3.65] | [-1.01, +3.27] | 0.191 | no |
| 10–12 | input within stem (X' - F) at w4a6: Xp/fsvd8/w4a6 − F/fsvd8/w4a6 | +2.68 | [-3.92, +9.28] | 0.250 | [-0.90, +7.07] | [-1.77, +8.21] | [-0.07, +5.84] | 0.445 | no |
| 10–12 | input within stem (X' - F) at w4a6: Xp/pw16/w4a6 − F/pw16/w4a6 | -0.83 | [-6.47, +4.81] | 0.750 | [-4.59, +3.02] | [-6.08, +4.58] | [-2.83, +1.12] | 0.593 | no |
