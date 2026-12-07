# So2Sat training protocol: P0 budget pilot (pre-registered)

Status: **P0 frozen 2026-11-29 12:15 Europe/Istanbul, before any So2Sat training result.** The main campaign (S1)
is registered separately after P0. Amendments are appended. Data: `SO2SAT_DATA_PROTOCOL.md` (city-disjoint; test
sealed).

## Why a budget pilot

So2Sat has 290,034 training patches (18× EuroSAT). Measured throughput (`06_Results/so2sat_throughput.json`) with 4
concurrent jobs at batch 128:
- f16: 14.7 k images/s per job, about 20 s per epoch
- E (f24 + fsvd8): 7.9 k images/s per job, about 37 s per epoch

The EuroSAT recipe (500 epochs, batch 32) would take about 3–5 h per run and is not repeated. One bounded training
budget is chosen once on VAL and then applied identically to every method.

## P0 runs (seed 0, VAL only)

- **Input:** `so2sat_global_max_b8`, the frozen-style input (method-neutral).
- **Backbones:**
  - f16 dense: the A / B / C base.
  - E f24 `s8.s16.s16.s16.f24.s16`: the frozen MS ranks, dense stem.
- **Float:** `train_geo.py`, batch 128, Adam lr 1e-3, 40 epochs, val every 5 epochs, L2 1e-4.
  - Learning-rate decay per epoch d ∈ {0.99, 0.93}, giving 4 runs.
- **QAT w4a6** (`flow.qat`, defaults except epochs) of each final float model: epochs ∈ {2, 5}, giving 8 runs.

## Rule (applied once, to the P0 records only)

1. **d:** the value with the higher mean (over the two backbones) final float val accuracy.
2. **Float epochs E_f:** with that d, the smallest evaluated epoch (5, 10, …, 40) at which **both** backbones are
   within 0.3 points of their own best val accuracy of the run.
3. **QAT epochs E_q:** the smaller of {2, 5} whose mean val_qat_int (over the two backbones) is within 0.3 points of
   the larger one.
4. The budget (batch 128, lr 1e-3, d, E_f, E_q) is frozen for every So2Sat method. No method gets a different
   budget.

## P0 result (applied by scripts/p0_rule.py, 2026-11-29T10:34:47Z)

- **Mean final float val:**
  - d = 0.99: 62.76
  - d = 0.93: 63.62
  - **d = 0.93** is chosen.
- **E_f = 5 epochs.** It is the smallest evaluated epoch with both backbones within 0.3 points of their best
  (f16 best 65.99, E best 66.13).
- **QAT w4a6 mean val_qat_int:**
  - 2 epochs: 63.05
  - 5 epochs: 64.15
  - **E_q = 5** is chosen.
- **Frozen So2Sat budget:** batch 128, Adam lr 1e-3, decay 0.93 per epoch, 5 float epochs, 5 QAT epochs.
- **Caution (descriptive):** the val accuracy fluctuates by 5.66 (f16) and 6.94 (E) points
  across the evaluated epochs of one run (city-held-out val). Single-epoch maxima are noisy, and the rule's
  early-epoch pick reflects that. Five seeds and paired comparisons are therefore essential for So2Sat.
