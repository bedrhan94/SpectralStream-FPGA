# R4 validation protocol (version 1)

Status: registered before any confirmatory R4 run. Frozen together with the case lists, predictions, model code and
evaluation scripts in `04_R4_FREEZE.json` (sha256 of every file). Changes after freezing are numbered amendments with a
date, a reason and their own hash; an amendment never changes a registered prediction, threshold or statistic.

Scope and authority: the owner's R4 instruction of 2026-12-08 (final validation campaign). Authorized: analysis of
existing records, protocols, frozen predictions, RTL simulation, prospective Quartus synthesis, controlled ablation,
training on the original Dioni train / val partition and on approved public data under this protocol, statistics,
packaging. Not authorized: reopening Loukia, So2Sat or EuroSAT test data; FPGA programming; electrical measurements;
global WSL changes; major toolchain installation; GitHub pushes; publication steps.

Evidence classes: ORIG (original pre-specified evidence, unchanged), POST (post-hoc analysis of existing records),
R4P (prospectively registered here), EXPL (exploratory; reported separately), NEW-IND (new independent evaluation).
Nothing in R4 is described as part of the original pre-specified campaign.

## 0. Common rules

- All R4 outputs go to `V3/18_R4_Final_Scientific_Validation/`. Frozen V3 records, RTL, protocols and data
  are read only (verified at start and at the end against `provenance/`).
- Hardware: RTL `03_RTL/m4g_r1` unchanged (each pack records the sha256 of its RTL copy and asserts identity). The
  single-buffer schedule is produced by the packer copy `code/netgen_m4_r4.py` (pass table only; with `buffers = 2` its
  output is byte-identical to the original packer, checked on the tool-test pack).
- Models: `code/frozen_models/` holds byte copies of the R2 memory model (`hw_cost_model_r2.py`), cycle model
  (`analytical_model.py`) and single-buffer recurrence (`r2_cycle_model.py`) as used before R4. No constant
  is refitted in R4. Predictions are computed by `code/predict_r4.py` and frozen before the corresponding simulation or
  synthesis.
- Data: Loukia is never read (no call to `hyrank.load_sealed_test`). So2Sat / EuroSAT data are not read; their
  exported models are used only as hardware workloads with their existing test vectors.
- Every job is recorded in `08_EXPERIMENT_LEDGER.csv`; failed or blocked jobs also in `09_FAILURE_LEDGER.csv`. No
  configuration is removed after its result is known. A job that fails for a tool reason (crash, licence, I/O) may be
  re-run once by an explicit `campaign.py reset` with a logged reason; a fitter resource failure is a result, not a
  tool failure.

## E1. Prospective M20K memory-model validation (R4P; RQ5)

Configurations: the 32 registered synthetic configurations of `protocol/cases_e1.json` (from `code/e1_configs.json`),
none in the 363 retrospective records, all registered before any E1 case was simulated or compiled. The first 24 were
chosen first; 7 of them (e1_13, 14, 15, 16, 22, 23, 24) were refused by the packer at packing time (descriptor field
limits: the 6-bit channel-group count when 8-bit inputs are split, 2 · ⌈C / 8⌉ ≤ 63, i.e. C ≤ 248; the 16-bit `n_out`
field with 32 stem channels at 128 × 128). They stay registered as configuration-space boundary results. e1_25 – e1_32
were added (pre-freeze amendment in `e1_configs.json`) to probe the same roles inside the supported space. The set
covers band counts 10–270, sizes 32–128, body widths f16 / f24e / f32, dense / fsvd4–16 / pw8–32 stems, w4a6 and w8a8,
6- and 8-bit inputs, 1–64 tiles, tile and full stem modes, two ROM-threshold pairs (stream weight ROM depth 126 vs 144
and 126 vs 135), and configurations near or beyond capacity. Weights are random with a fixed seed (hardware evidence
only). Secondary sets (same analysis, reported separately): E3 arm packs, E4 validation points, E5 real-input packs.

Procedure per case: pack → predictions frozen (`05_PREDICTIONS_PRE_SYNTHESIS.csv`, per-array file
`results/predictions/*.json`) → Verilator clean run (bit-exact against `int_forward`, restart check) → Quartus core-only
compile (`code/quartus_m4_r4.py`: Prime Pro 26.3, A3CZ135BB18AE7S, 2.5 ns, every port a virtual pin, fitter seed 1).
Fitter-seed subset: e1_03, e1_04, e1_12, e1_27, e1_29, e1_30 also with seeds 2 and 3 (placement and M20K count can
depend on the seed; this is checked, not assumed). A case whose clean run fails is not compiled and is reported as an
RTL failure.

Measured: fitter M20K (fit summary, core-only), per-array RAM placement and blocks (fit report, `fitrpt.py`), ALMs,
DSPs, restricted / reportable Fmax, timing sign-off, fit failure reason.

Metrics on seed-1 compiles: signed error (predicted − fitter), absolute error, MAE, RMSE, maximum absolute error, exact
rate, under- and over-prediction rates, feasibility classification (predicted point ≤ 353 vs fit success), failure
reasons. A fit failure for M20K / RAM resources counts as "fitter-infeasible" (no measured count); any other failure as a
tool failure.

Registered criteria (decided before compiling; justification in brackets):
- SUPPORTED if all hold: (a) no underprediction [the model's purpose is feasibility planning; an underprediction can
  certify a design that does not fit; the 363 retrospective records had none]; (b) MAE ≤ 1.0 block [≈ 0.3 % of the
  device; retrospective MAE 0.14]; (c) exact rate ≥ 80 % [retrospective 97.5 %; 80 % tolerates some loss from
  development-set overfitting while still supporting "predicts block counts"]; (d) no M20K-caused feasibility
  misclassification.
- PARTIALLY SUPPORTED if (a) fails for at most one case by at most 2 blocks, MAE ≤ 3 blocks and (d) holds.
- NOT SUPPORTED otherwise. A revised model would need a new, fresh configuration set (protocol amendment).

## E11. Conditional upper estimate (R4P; RQ6)

For every array the frozen model places in M20K, check b_fitter ≤ b_max. The R3 proposition states the conditions:
placement by the stated rule, no replication, storage in a single mode or in full 2K × 10 slices plus one remainder
slice. Each violation is analysed: which condition failed (mixed packing, replication, ROM placement, MLAB use,
multi-port). The 513 × 11 counterexample (3 blocks against b_max = 2 under mixed packing) is kept. One violation among
arrays that satisfy the conditions refutes the proposition as stated.

## E2. Cycle model under input-arrival patterns and output backpressure (R4P; RQ7)

Workloads (packs; `protocol/cases_e2.json`, plus `e3_hyK2_C`, `e3_eur_E`, `e5_r64K2_E`): HyRANK dense K2 (16², one tile),
HyRANK PW16 K6 (16²), So2Sat (32²), EuroSAT-MS CF1 (64², 4 tiles), synthetic 202 × 64² dense (4 tiles), real 176 × 64²
K2 (4 tiles).

Source model (`code/test_m4_r4.py`): word n becomes available at t_n; the FIFO head is offered and held until accepted.
Matrix per workload (48 runs, one image each, no restart):
- periodic, rho ∈ {0.10, 0.25, 0.50, 0.75, 1.00} (5 runs);
- Bernoulli, rho ∈ {0.10, 0.25, 0.50, 0.75}, seeds 1–3 (12);
- bursty on / off, mean burst 64 words, rho ∈ {0.10, 0.25, 0.50, 0.75}, seeds 1–3 (12);
- clustered (all words of a pass available at the end of its accumulation window), rho ∈ {0.10, 0.25, 0.50, 0.75} (4);
- output backpressure (dbg_stall), periodic arrivals rho ∈ {0.5, 1.0}: Bernoulli stall p = 0.2 seeds 1–3 (6), bursty
  stall p = 0.2 mean run 32 seeds 1–3 (6);
- combined: Bernoulli arrivals rho = 0.5 and Bernoulli stall 0.2, seeds 1–3 (3).
Reserved pattern set (used only to validate a revised, sequence-aware model, if one is developed): bursty with mean burst
256, rho ∈ {0.25, 0.5}, seeds 101–103, on the same workloads.

Prediction: frozen `analytical_model.model(rho = offered rate)` (the model has no stall term; its stall prediction is
the stall-free value). Recorded: offered and accepted rate, source FIFO maximum occupancy, starved and back-pressured
cycles, stall cycles, RTL counters (input stalls, core waits, stream waits), pass and tile intervals, total cycles,
signed and relative error, integer correctness.

Registered reading per pattern class (periodic, Bernoulli, bursty, clustered, stalls): ADEQUATE if max |relative error|
≤ 1 % over its runs [≈ 30 × the largest retrospective gapped error; small against fitter-seed Fmax variation, so no
reported latency comparison changes]; INADEQUATE if > 5 % [the size of the double-buffering effects being
compared]; APPROXIMATE in between. The mean rate is called sufficient only for ADEQUATE classes. Expected from the
derivation (stated before running): clustered arrivals at rho < 1 exceed the prediction whenever a pass is not input
bound, so the model is expected to be INADEQUATE for them; this expectation is tested, not assumed.

## E3. Controlled architectural ablation (R4P; RQ8, RQ11)

Arms on identical RTL (m4g_r1), weights, inputs, quantization, tile geometry, clock target and compile settings; only
the packer's schedule differs:
- E: streaming, tiling, double buffer (two halves of S; pass p waits for tile p − 2);
- D: streaming, tiling, single buffer (one S buffer; pass p waits for tile p − 1). S region halves;
- C: streaming, no tiling (full stem mode, one tile).
- A / B (no streaming): NOT CONSTRUCTED. m4g_r1 always computes the stem in the stream unit; storing the raw cube would
  need an identity stem whose 8-bit input codes do not fit the 6-bit activation words, i.e. different arithmetic. The
  earlier input-storing core (406 / 587 M20K at 202 bands) is a different generation and is cited only as such.
Workloads (`protocol/cases_e3.json`): synthetic 202 × 128² dense and PW16 (16 tiles), real 176 × 128² K2 (16 tiles),
real 176 × 64² K6 (4 tiles), EuroSAT-MS CF1 (4 tiles), HyRANK K2 16² (tf 2, 4 tiles); arm C where the packer accepts
it (the 128² single-tile pack is refused: descriptor address field h_in · stride < 2^14; reported as a fit boundary).
Runs: clean run per arm (bit-exact, restart, buffer-ownership monitor); periodic rho ∈ {0.5, 0.25} for D and E. Compiles:
every arm seed 1; r128K2 D and E also seeds 2, 3.
Predictions: frozen schedule recurrence with buffers = 2 (E) and buffers = 1 (D). Readings: cycle adequacy as E2; M20K
as E1; correctness must be exact with zero buffer-ownership violations. Physical board runs: Gate E (not executed).

## E4. Tile geometry and constrained optimisation (R4P model enumeration; RQ10)

Search space, objective, constraints and reference points as defined in `code/tile_enum_r4.py` (docstring) before the
enumeration: mode ∈ {tile, full}, tf ∈ {2, …, H_f}, buffers ∈ {1, 2}; minimise predicted latency subject to M20K point
≤ 353 and source storage ≤ S_max (0 = raster stream; unlimited = row band), at rho ∈ {1, 0.5, 0.25}; reference points
untiled, tf 8 / 16, memory-minimising, latency-minimising, balanced; Pareto frontier in (M20K, latency at rho = 1, input
words). Six workloads (synthetic 202 × 128² dense / PW16 / F-SVD8, 13 × 128² F-SVD8, real 176 × 128² K2 / K6).
Validation: the points of `protocol/cases_e4v.json` (memory-minimising and latency-minimising points not compiled
before) are packed, simulated (clean run) and compiled with the E1 procedure; readings as E1 and E2. No point is
called optimal outside the enumerated space.

## E5. Real-input hardware workloads (R4P; RQ2; Phase 2 fallback)

Trained HyRANK integer models K2 (F, dense, W4A6, seed 10) and K6 (X′, PW16, W4A6, seed 10) re-expressed for 64² and
128² inputs (`code/regeom_r4.py`: weights unchanged; only layer sizes and the fc accumulator width recomputed as the
exporter does). Inputs: Dioni windows (development scene) at (y0, x0) = (20, 100), (93, 500), (160, 900), (186, 1300)
for 64² and (0, 300), (122, 1000) for 128²; codes with the train-region calibration. The logits are not a calibrated
classifier at these sizes and no class output is interpreted. Packs: `e5_r64K2_E`, `e5_r128K6_E`, `e3_r128K2_{E,D,C}`,
`e3_r64K6_{E,D,C}`. Checks: bit-exact on every window, prediction readings as E1 / E2.

## E6. Large-window real-HSI classification feasibility (R4P; RQ1)

The accelerator classifies an image through global pooling. A defensible large-window task needs image-level labels
with many independent regions. Rules registered before any label file is read:
- Dataset examined: Chikusei (CC BY 3.0; 128 bands; 2517 × 2335; 19 classes). WHU-Hi is not used (academic-only terms
  conflict with the mirror's licence tag; single scenes). SpectralEarth (EnMAP 202 bands, 128 × 128, EnMAP-CORINE
  multi-label) is the best-matching data but needs a DLR account: owner decision.
- Window sizes s ∈ {64, 128}; non-overlapping windows on a regular grid with stride s.
- Labelling rules: L1 centre pixel (window label = label of the centre pixel, which must be labelled); L2 dominant class
  (labelled coverage ≥ 50 % of the window and purity ≥ 80 % among labelled pixels).
- Independent regions: 8-connected equal-label polygons of the reference map.
- A class is eligible if its qualifying windows involve ≥ 6 distinct polygons and number ≥ 6 [allows at least a
  4 / 1 / 1 region split]. The task is defensible for (rule, s) if ≥ 5 classes are eligible and ≥ 200 qualifying windows
  belong to eligible classes [a multi-class task with an OA confidence half-width near ±7 points under independence].
- If no (rule, s) passes: no classification experiment is run, 128 × 128 stays a hardware scalability workload, E5 is
  the real-input evidence, and SpectralEarth is put to the owner with a ready protocol outline. If one passes: a
  version-2 protocol (split, training, evaluation) is registered and frozen before any training.

## E7. Quantization, input coding and stem factorization on Dioni val (POST + R4P; RQ3)

Definitions:
- FP32-code: float32 network trained and evaluated on the integer input codes (F: 8-bit global-max; X′: 6-bit per-band
  MSE) cast to float. This is what every recorded "float" result is (`hyrank_eval.py`: `model(x.float())`). Inputs are
  quantized; weights and activations are not.
- FP32-native(F): float32 network trained and evaluated on the native 16-bit values mapped by exactly the F
  calibration (v − lo) · 255 / (hi − lo) with the train-region parameters, but WITHOUT rounding and clipping (no input
  quantization). The only difference from FP32-code(F) is the input quantization, so FP32-code(F) − FP32-native(F)
  isolates it. Variant `hyrank_nativeF_b16` through an R4-only loader hook (`code/r4_train.py`); augmentation, model,
  optimiser and budget identical.
- W8A8: PTQ of the FP32-code model (flow `pipe quant`); W4A6: QAT 30 epochs from the FP32-code model of the same seed.
Existing (POST): K1 (dense W8A8), K2 (dense W4A6), K8 (F-SVD8 W4A6), K5 (X′ F-SVD8), K6 (X′ PW16), their FP32-code
parents (seeds 5–9) from `06_Results/raw/hyrank_preds/confirm/`.
New (R4P), seeds 5–9, commands identical to the confirmation jobs (`train` 75 epochs, batch 128, snapshot 75;
`pipe qat --config w4a6 --epochs 30`): F-PW16 (FP32-code + W4A6), X′-dense (FP32-code + W4A6), FP32-native(F) dense,
F-SVD8, PW16 (15 float runs). New run names use the prefix `r4c` (no clash with existing runs).
Registered contrasts (paired by seed): weight / activation quantization INT − FP32-code for dense (W8A8, W4A6), F-SVD8,
PW16 under F; input quantization FP32-code(F) − FP32-native(F) for dense, F-SVD8, PW16; stem effect at fixed input and
precision (F-SVD8 − dense, PW16 − dense) at W4A6 and at FP32-code. Note: a new float run with a given seed is a new
training run; its seed is not the same random stream as an existing run with that seed when the code path differs
(native loader), so pairing is by seed label and spatial support, not by identical initial states.

## E8. Classical and alternative baselines on Dioni val (R4P; RQ13)

Same Dioni train / val partition, val never used for fitting or tuning. Hyperparameters are chosen by inner spatial
validation: the train anchors are split by their train block into 3 block-folds (blocks assigned round-robin in block
order); the setting with the best mean inner-fold OA is refitted on all train anchors; Dioni val is evaluated once.
- Majority: the most frequent class among train anchors (train-derived).
- SVM-RBF, spectral: anchor spectrum (176 DN values, standardised on train); C ∈ {1, 10, 100, 1000} × γ ∈ {0.1, 1, 10} /
  (176 · var).
- RF, spectral: 500 trees; max_features ∈ {sqrt, 0.3}; min_samples_leaf ∈ {1, 5}; random_state 0.
- PCA + SVM, spectral: PCA fitted on the standardised train-block pixels, k ∈ {10, 30} (k chosen by the same inner
  validation; both reported), SVM grid as above.
- PCA + SVM, spectral-spatial: [PCA30(anchor), PCA30(mean spectrum of the 16 × 16 patch)], SVM grid as above.
- PCA-CNN: PCA (30 components, train-block pixels) per pixel, then the same ResNet8Geo dense f16 float network and budget
  (75 epochs, batch 128, D4 augmentation), seeds 5–9, last epoch.
- Spectral-spatial 3D-2D CNN (HybridSN-style, on the PCA-30 patches): Conv3d 8 (7 × 3 × 3), 16 (5 × 3 × 3), 32
  (3 × 3 × 3), Conv2d 64 (3 × 3), global average pool, FC 256, dropout 0.4, FC; Adam lr 1e-3, 75 epochs, batch 128,
  D4 augmentation, seeds 5–9, last epoch. No architecture or budget search.
Metrics: OA over the 12 Dioni classes, AA, macro-F1, per-class precision / recall / F1, confusion. Spectral-only and
spectral-spatial models are reported separately. No causal claim about the Loukia domain shift is made from these.

## E9. Controlled stem × input matrix (POST + R4P; RQ4)

POST: the existing 2 × 3 matrix (F / X′ × dense / F-SVD8 / PW16, arm B, seeds 10–12, `hyrank_selector_confirm.json`
and its predictions), values verified directly. R4P: the same matrix at seeds 5–9 (four cells existing, two from E7).
The two seed sets are never pooled. Reported: per-seed OA, mean, SD, stem effect within input, input effect within stem,
interaction (difference of differences), with the small-sample caution of E10.

## E10. Statistics for E7–E9 (registered methods; all are reported, none selected afterwards)

- Units: the training seed (training variation) and the reference polygon (spatial sampling; 95 polygons in Dioni val).
  Patches are never treated as independent replicates.
- (i) paired seed-level t interval (95 %, df = n − 1); (ii) exact sign-flip randomisation over seeds (all 2^n sign
  assignments of the paired differences; with n = 5 the smallest two-sided p is 0.0625, so it cannot reach 0.05 and is
  descriptive); (iii) polygon-cluster bootstrap with seeds fixed (seed-mean OA per resample, 10,000 replicates,
  `default_rng(2026)`), isolating spatial sampling; (iv) two-level bootstrap (seeds × polygons, 10,000, `default_rng(5)`)
  as in the original protocol; (v) sensitivity: cluster bootstrap over the validation blocks instead of polygons.
- A difference is called established only if (i) and (iv) both exclude 0. Otherwise "no evidence of a difference";
  non-significance is never read as equivalence. No new equivalence margin is introduced.
- Multiplicity: Holm over the paired-t p-values within each registered family (E7 quantization, E7 input coding, E7 / E9
  stem, E9 input-within-stem).

## E12. Verification (R4P; RQ11)

Simulation evidence in every R4 run: bit-exact comparison of stem words, every body layer of every tile, final map,
logits and class; restart isolation (clean runs); a buffer-ownership monitor (a stem write into the S buffer of a tile the
core is still running); protocol-compliant source (valid and data held until accepted). Existing assertions and
regressions are inventoried. Formal verification: no formal tool is installed and installing one needs owner approval;
NOT EXECUTED. Simulation checks are not described as proofs.

## Gates

- A readiness: frozen files hashed; tools checked on a tool-test pack; resources in `06_CAMPAIGN_RESOURCE_PLAN.md`.
- B pilots: one pilot per new mechanism (single-buffer schedule, pattern driver, real input, R4 Quartus copy, native-input
  training, classical pipeline). Pilots never change a frozen prediction or threshold; a substantive change requires an
  amendment and fresh confirmation cases.
- C main: only registered cases.
- D Loukia: consolidated matrix prepared, NOT accessed without a separate owner-approved post-hoc protocol.
- E board: package prepared, NOT programmed without owner approval.
- F final evidence review: claim by claim.

## Budget and stopping rules

Aggregate estimate below 15 h of execution (resource plan). The Quartus queue runs at most 3 compiles at a time in one
chain. The runner starts no job while C: has less than 60 GB free. If three consecutive compiles fail for tool reasons,
the Quartus queue is stopped and the cause investigated. Failed jobs are never restarted automatically.
