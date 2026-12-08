| Workload | point | mode / tf / buffers | tiles | M20K pred (upper) | fitter M20K | L(rho 1) pred | measured | L(rho 0.25) pred | input words | reread | source storage (Mbit) | rho_5 % |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| real176x128_K2 | tf 8, E | tile / 8 / 2 | 16 | 128 (211) | 122 | 13870705 | 13870705 | 14009371 | 802582 | 2.23 | 9.55 | 0.10 |
| real176x128_K2 | tf 16, E | tile / 16 / 2 | 4 | 214 (320) |  | 9482137 |  | 9531307 | 488422 | 1.36 | 13.70 | 0.10 |
| real176x128_K2 | memory-min | tile / 3 / 1 | 121 | 80 (140) | 79 | 50961639 | 50961639 | 51673383 | 2498518 | 6.93 | 5.95 | 0.10 |
| real176x128_K2 | lat-min raster | full / 16 / 2 | 4 | 248 (368) | 248 | 10030742 | 10030742 | 10047638 | 360448 | 1.00 | 0.00 | 0.10 |
| real176x128_K2 | lat-min band | tile / 23 / 2 | 4 | 327 (488) | 320 | 8903769 | 8903769 | 8952939 | 488422 | 1.36 | 18.20 | 0.10 |
| real176x128_K6 | tf 8, E | tile / 8 / 2 | 16 | 131 (208) | 131 | 6050216 | 6050216 | 6125082 | 802582 | 2.23 | 7.16 | 0.20 |
| real176x128_K6 | tf 16, E | tile / 16 / 2 | 4 | 230 (342) | 230 | 4551164 | 4551164 | 4787246 | 488422 | 1.36 | 10.27 | 0.30 |
| real176x128_K6 | memory-min | tile / 5 / 1 | 49 | 85 (141) | 85 | 11925433 | 11925433 | 14780791 | 1408198 | 3.91 | 5.54 | 0.45 |
| real176x128_K6 | lat-min raster | full / 16 / 2 | 4 | 260 (390) |  | 5038794 |  | 5762506 | 360448 | 1.00 | 0.00 | 0.40 |
| syn_13x128_fsvd8 | tf 8, E | tile / 8 / 2 | 16 | 111 (198) |  | 3446421 |  | 3446913 | 72962 | 2.23 | 0.65 | 0.05 |
| syn_13x128_fsvd8 | tf 16, E | tile / 16 / 2 | 4 | 215 (333) |  | 2535857 |  | 2536733 | 44402 | 1.36 | 0.93 | 0.05 |
| syn_13x128_fsvd8 | memory-min | tile / 4 / 1 | 64 | 68 (127) |  | 7152789 |  | 7190739 | 151250 | 4.62 | 0.45 | 0.10 |
| syn_13x128_fsvd8 | lat-min raster | full / 16 / 2 | 4 | 225 (349) |  | 2737677 |  | 2739213 | 32768 | 1.00 | 0.00 | 0.10 |
| syn_202x128_dense_b8 | tf 8, E | tile / 8 / 2 | 16 | 148 (251) | 148 | 24268415 | 24268415 | 24432293 | 948506 | 2.23 | 11.29 | 0.05 |
| syn_202x128_dense_b8 | tf 16, E | tile / 16 / 2 | 4 | 264 (402) |  | 15801863 |  | 15859973 | 577226 | 1.36 | 16.19 | 0.05 |
| syn_202x128_dense_b8 | memory-min | tile / 4 / 1 | 64 | 88 (154) | 88 | 53693198 | 53693198 | 54186548 | 1966250 | 4.62 | 7.88 | 0.10 |
| syn_202x128_dense_b8 | balanced | tile / 8 / 1 | 16 | 128 (219) | 128 | 27395150 | 27395150 | 27559028 | 948506 | 2.23 | 11.29 | 0.05 |
| syn_202x128_dense_b8 | lat-min raster | full / 16 / 2 | 4 | 319 (481) |  | 13885538 |  | 13905506 | 425984 | 1.00 | 0.00 | 0.05 |
| syn_202x128_fsvd8_b8 | tf 8, E | tile / 8 / 2 | 16 | 137 (243) |  | 8256690 |  | 8420568 | 948506 | 2.23 | 11.29 | 0.15 |
| syn_202x128_fsvd8_b8 | tf 16, E | tile / 16 / 2 | 4 | 247 (386) |  | 5705754 |  | 5763864 | 577226 | 1.36 | 16.19 | 0.15 |
| syn_202x128_fsvd8_b8 | memory-min | tile / 4 / 1 | 64 | 87 (164) |  | 22018725 |  | 22512075 | 1966250 | 4.62 | 7.88 | 0.15 |
| syn_202x128_fsvd8_b8 | lat-min raster | full / 16 / 2 | 4 | 275 (422) |  | 6282765 |  | 6302733 | 425984 | 1.00 | 0.00 | 0.15 |
| syn_202x128_fsvd8_b8 | lat-min band | tile / 20 / 2 | 4 | 327 (504) |  | 5455818 |  | 5513928 | 577226 | 1.36 | 18.96 | 0.15 |
| syn_202x128_pw16 | tf 8, E | tile / 8 / 2 | 16 | 139 (239) | 139 | 5251410 | 5251410 | 5339888 | 948506 | 2.23 | 8.47 | 0.25 |
| syn_202x128_pw16 | tf 16, E | tile / 16 / 2 | 4 | 262 (408) |  | 3823318 |  | 4102324 | 577226 | 1.36 | 12.14 | 0.30 |
| syn_202x128_pw16 | memory-min | tile / 4 / 1 | 64 | 79 (141) | 79 | 13377832 | 13377832 | 17367532 | 1966250 | 4.62 | 5.91 | 0.45 |
| syn_202x128_pw16 | lat-min raster | full / 16 / 2 | 4 | 295 (460) |  | 4399608 |  | 5254904 | 425984 | 1.00 | 0.00 | 0.40 |

Refused by the packer (descriptor limits): real176x128_K2 full tf30, real176x128_K2 full tf31, real176x128_K2 full tf32, real176x128_K2 tile tf30, real176x128_K2 tile tf31, real176x128_K2 tile tf32, real176x128_K6 full tf30, real176x128_K6 full tf31, real176x128_K6 full tf32, real176x128_K6 tile tf30, real176x128_K6 tile tf31, real176x128_K6 tile tf32, syn_13x128_fsvd8 full tf30, syn_13x128_fsvd8 full tf31, syn_13x128_fsvd8 full tf32, syn_13x128_fsvd8 tile tf30, syn_13x128_fsvd8 tile tf31, syn_13x128_fsvd8 tile tf32, syn_202x128_dense_b8 full tf30, syn_202x128_dense_b8 full tf31, syn_202x128_dense_b8 full tf32, syn_202x128_dense_b8 tile tf30, syn_202x128_dense_b8 tile tf31, syn_202x128_dense_b8 tile tf32, syn_202x128_fsvd8_b8 full tf30, syn_202x128_fsvd8_b8 full tf31, syn_202x128_fsvd8_b8 full tf32, syn_202x128_fsvd8_b8 tile tf30, syn_202x128_fsvd8_b8 tile tf31, syn_202x128_fsvd8_b8 tile tf32, syn_202x128_pw16 full tf30, syn_202x128_pw16 full tf31, syn_202x128_pw16 full tf32, syn_202x128_pw16 tile tf30, syn_202x128_pw16 tile tf31, syn_202x128_pw16 tile tf32
