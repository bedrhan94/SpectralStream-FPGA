"""
The registered HyRANK design (01_Protocols/HYRANK_PROTOCOL.md v1 §5): one source for the job generator
(scripts/enqueue_hyrank.py) and the evaluation (scripts/hyrank_eval.py).
"""
import json
import os
from pathlib import Path

V3 = Path(os.environ.get("SATX_V3_ROOT") or Path(__file__).resolve().parents[1])
VARS = {"F": "hyrank_global_max_b8", "R8": "hyrank_perband_q9999_b8", "P8": "hyrank_perband_mse_b8",
        "Xp": "hyrank_perband_mse6_b6"}
LABEL = {"F": "F", "R8": "R8", "P8": "P8", "Xp": "X′"}
ARCH = {"f16": ["--filters", "16"], "f24e": ["--filters", "24", "--layers", "s8.s16.s16.s16.f24.s16"]}
# arm -> (architecture, QAT tag of flow.qat or None for w8a8 PTQ)
ARMS = {"A": ("f16", None), "B": ("f16", "w4a6"), "C": ("f16", "w6a6_hq0.80"), "E": ("f24e", "w4a6")}
E_QAT = 30
BATCH = 128
DEV_SEEDS = [0, 1]
CONF_SEEDS = [5, 6, 7, 8, 9]
FSVD_RANKS = [4, 8]
PW_RANKS = [8, 16, 32]
DEV = ([(v, s, "B") for v in ("F", "Xp") for s in ["dense"] + [f"fsvd{r}" for r in FSVD_RANKS] +
        [f"pw{r}" for r in PW_RANKS]]
       + [("R8", "dense", "B"), ("P8", "dense", "B")] + [("F", "dense", a) for a in ("A", "C", "E")])
assert len(DEV) == 17 and len(set(DEV)) == 17
# selector confirmation (01_Protocols/SELECTOR_CONFIRMATION_PROTOCOL.md): the 17 development configurations + the
# CF1 transfer configuration T; truth seeds 10-12; T also gets development seeds 0, 1
T_CF1 = ("Xp", "fsvd8", "E")
SC = {f"S{i:02d}": c for i, c in enumerate(DEV + [T_CF1], 1)}
SC_SEEDS = [10, 11, 12]


def e_float():
    return int(json.loads((V3 / "06_Results/statistics/hyrank_pilot.json").read_text())["E_star"])


def selection():
    return json.loads((V3 / "06_Results/statistics/hyrank_dev_selection.json").read_text())


def confirm_configs():
    s = selection()
    rf, rp = f"fsvd{s['r_fsvd']}", f"pw{s['r_pw']}"
    return {"K1": ("F", "dense", "A"), "K2": ("F", "dense", "B"), "K3": ("F", "dense", "C"), "K4": ("F", "dense", "E"),
            "K5": ("Xp", rf, "B"), "K6": ("Xp", rp, "B"), "K7": ("R8", "dense", "B"), "K8": ("F", rf, "B")}


COMPARISONS = [("Q1", "K2", "K1", "cost of uniform 4/6-bit precision"),
               ("Q2", "K3", "K2", "mixed vs uniform low precision"),
               ("Q3", "K4", "K2", "low-rank body vs dense body"),
               ("Q4", "K5", "K2", "spectral-adaptive vs dense low precision (primary)"),
               ("Q5", "K6", "K2", "pointwise-first vs dense"),
               ("Q6", "K6", "K5", "pointwise-first vs filter-SVD"),
               ("Q7", "K7", "K2", "robust vs original calibration"),
               ("Q8", "K8", "K2", "factorized stem alone"),
               ("Q9", "K5", "K8", "per-band 6-bit input given the factorized stem")]


def float_exp(prefix, v, stem, arch, k):
    return f"{prefix}_{v}_{stem}_{arch}_s{k}"


def float_run(prefix, v, stem, arch, k):
    return f"{float_exp(prefix, v, stem, arch, k)}_e{e_float():03d}"
