# Configurations and job records

| File | Content |
|---|---|
| `jobs_v3.json` | All 1,288 jobs of the So2Sat, HyRANK, synthetic-workload and hardware experiments, as executed |
| `jobs_eurosat_ms_cf1.json` | The 78 training, quantization and mixed-precision jobs of the EuroSAT-MS models |
| `ms_input_params_cd.json` | Per-band input ranges of the EuroSAT-MS 6-bit coding (from the training split) |
| `hyrank_extracted_sha256.txt` | sha256 of the seven TIFF files in the HyRANK archive (checked by `spectral/prepare_hyrank.py`) |

The experiment design itself is code: `spectral/hyrank_design.py` (HyRANK configurations K1 to K8, comparisons Q1 to
Q9, seeds), the protocols in `docs/protocols/`, and the recorded command lines in the job files.

## Job records

Each job has:

| Field | Meaning |
|---|---|
| `id` | unique job name; the prefix is the campaign (`hyr` HyRANK, `s1`/`tb1`/`tbc`/`p0` So2Sat, `v3` data, synthetic generation, RTL and Quartus, `cf1` EuroSAT-MS) |
| `group` | job group |
| `deps` | jobs that had to complete first |
| `gpu` | whether the job used the GPU |
| `cmd` | the command as executed by the queue (see below) |
| `state`, `rc` | final state (COMPLETED, FAILED, CANCELLED) and return code; failed and cancelled jobs are kept |

`cmd` starts with a dispatcher command (`v3 py <script>`, `pipe ...`, `train ...`); `./ss` accepts the same commands.
Paths inside `cmd` keep the original work-tree roots as tokens:

| Token | Original root | In this repository (after `source env.sh`) |
|---|---|---|
| `V3/` | experiment root of the So2Sat, HyRANK and hardware work | code: see the table in [docs/REPRODUCIBILITY.md](../docs/REPRODUCIBILITY.md); data and outputs: `$SATX_V3_ROOT/` |
| `CD/` | experiment root of the EuroSAT-MS work | `$SATX_CD_ROOT/` |
| `SATX/` | root of both | `$SATX_ROOT/` |
| `ORIG/` | root of the integer quantization flow | `$SS_ROOT/` |

`scripts/job_command.py` does this translation and reports jobs whose code is not part of the release.
