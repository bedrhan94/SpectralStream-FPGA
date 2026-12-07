# Experiment protocols

These are the protocol records of the experiments, released unchanged. Each one was written and fixed before the runs
it governs; changes were appended as dated amendments. The sha256 of `HYRANK_PROTOCOL.md` is checked by
`spectral/prepare_hyrank.py`, which is why the files are not edited.

| File | Governs |
|---|---|
| `SO2SAT_DATA_PROTOCOL.md` | So2Sat LCZ42 source, bands, city-disjoint splits, duplicate checks |
| `SO2SAT_TRAINING_PROTOCOL.md` | P0 training-budget pilot and its result |
| `SO2SAT_S1_PROTOCOL.md` | S1 comparison of input variants and quantization arms |
| `SO2SAT_TB1_PROTOCOL.md` | TB1 budget and calibration pilot, rules, and the TBC confirmation design |
| `HYRANK_PROTOCOL.md` | HyRANK data, patch geometry, splits, calibration, development search, confirmation K1 to K8, statistics, test procedure |
| `SELECTOR_CONFIRMATION_PROTOCOL.md` | Confirmation of the accuracy and hardware selector on HyRANK (the confirmation failed; see `docs/RESULTS_GUIDE.md`) |
| `EUROSAT_MS_CF1_PROTOCOL.md` | EuroSAT-MS confirmation of the filter-SVD stem with per-band 6-bit input (its hardware section refers to an earlier core revision) |

Reading notes:

- "Registered" and "pre-registered" mean that the protocol was fixed, with its hash recorded, before the runs. The
  protocols were not filed with an external registry.
- "Sealed" test splits are locked by the loaders until a freeze record exists ([DATASETS.md](../DATASETS.md)).
- Paths in the protocols are paths of the original work tree (for example `02_Software/`, `06_Results/`); see the
  mapping in [REPRODUCIBILITY.md](../REPRODUCIBILITY.md). Some referenced documents (pilot protocols, summaries) are
  not part of this release.
