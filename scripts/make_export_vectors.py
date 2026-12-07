"""
Recreates the reference vectors (vectors.npz) of an integer export from the prepared validation split.

The export step of the pipeline (flow.quant.export) writes vectors.npz with the first n validation inputs and the
integer trace of every layer. The exports in models/exports/ omit this file because it contains dataset images. The
RTL jobs that built the board packs read it (run_m4.py --pattern export), so recreate it after preparing the dataset:

  source env.sh v3   (cd for EuroSAT-MS)
  python scripts/make_export_vectors.py --export <export dir> --dataset <dataset name> [--n 8]

The dataset name is the one of the export's training jobs, e.g. hyrank_global_max_b8, hyrank_perband_mse6_b6,
so2sat_global_max_b8 or eurosat_ms_perband_mse6_b6. The inputs are loaded with the same hooks as the board reference
vectors (hardware/board/scripts/bv_vectors.py); the trace is flow.quant.int_forward, as in flow.quant.export.
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "hardware" / "board" / "scripts"))
from bv_vectors import load_val  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--export", required=True)
    p.add_argument("--dataset", required=True)
    p.add_argument("--n", type=int, default=8)
    p.add_argument("--out", default="", help="output file (default: <export>/vectors.npz)")
    a = p.parse_args()
    env = "cdx" if os.environ.get("SS_MODE") == "cd" else "v3x"
    x = load_val(a.dataset, env)[:a.n]
    from flow.quant import int_forward, load_export
    q = load_export(a.export)
    trace = {}
    with torch.no_grad():
        int_forward(q, x, trace)
    out = Path(a.out) if a.out else Path(a.export) / "vectors.npz"
    np.savez(out, input=x.cpu().numpy(), **{k: v.cpu().numpy() for k, v in trace.items()})
    print(f"written {out}: {len(x)} inputs, {len(trace)} traced tensors")


if __name__ == "__main__":
    main()
