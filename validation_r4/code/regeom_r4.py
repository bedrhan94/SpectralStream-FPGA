"""
Real-input hardware workloads (R4 Phase 2 fallback, protocol section E5): an exported, TRAINED HyRANK integer model
re-expressed for a larger input window, plus test vectors from real 176-band Dioni windows.

  regeom_r4.py --export <trained export dir> --size 64|128 --dataset hyrank_global_max_b8|hyrank_perband_mse6_b6
               --windows y0,x0 [y0,x0 ...] --out <dir>

- Weights, biases, multipliers and shifts are copied unchanged (model.npz byte-identical). Only the per-layer input
  sizes (h_in, w_in) and the fc accumulator width change, recomputed exactly as flow.quant.export does it
  (acc_max = max_k sum_c |w_q[k,c]| * p_max + |b_q[k]|, p_max = H_f * W_f * (2^a - 1)).
- The network is fully convolutional up to the global sum pool, so the integer model at the new size is well defined.
  Its logits are NOT a calibrated classifier for windows of this size (the fc bias was quantized for the 4 x 4 map of
  16 x 16 patches) and no class output is interpreted: the workload is for bit-exactness, synthesis and timing only.
- Inputs: windows of the Dioni scene (development scene: training / validation blocks; Loukia is never read), converted
  to codes with hyrank.codes (train-region calibration parameters). Reference = flow.quant.int_forward trace.
"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch

import hyrank
from flow.quant import int_forward, load_export, signed_bits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", required=True)
    ap.add_argument("--size", type=int, required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--windows", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    src, out, s = Path(a.export), Path(a.out), a.size
    out.mkdir(parents=True, exist_ok=False)
    shutil.copy(src / "model.npz", out / "model.npz")
    info = json.loads((src / "model.json").read_text())
    scene = hyrank.codes(np.load(hyrank.C / "dioni_x.npy"), a.dataset)  # (250, 1376, 176) uint8, Dioni only
    H, W, _ = scene.shape
    wins = [tuple(int(v) for v in w.split(",")) for w in a.windows]
    for y0, x0 in wins:
        assert 0 <= y0 and y0 + s <= H and 0 <= x0 and x0 + s <= W, (y0, x0, s)
    x = np.stack([scene[y0:y0 + s, x0:x0 + s, :].transpose(2, 0, 1) for y0, x0 in wins]).astype(np.uint8)
    q = load_export(src)
    tr = {}
    int_forward(q, torch.zeros((1, x.shape[1], s, s), dtype=torch.int64), tr)
    for L in info["layers"]:
        L["h_in"], L["w_in"] = [int(v) for v in tr[f"{L['name']}.in"].shape[2:]]
    hw = int(tr["stack3.out"].shape[2] * tr["stack3.out"].shape[3])
    a_bits = info["a_bits"]["stack3"]
    p_max = hw * ((1 << a_bits) - 1)
    acc_max = (q["fc"]["w"].abs().sum(1) * p_max + q["fc"]["b"].abs()).max().item()
    old = info["fc"]["acc_bits"]
    info["fc"]["acc_bits"] = signed_bits(acc_max)
    info["regeom"] = {"source_export": str(src), "size": s, "dataset": a.dataset, "windows_y0x0": wins,
                      "scene": "Dioni (development scene)", "fc_acc_bits_source": old, "final_map": hw,
                      "note": "hardware workload only; logits are not a calibrated classifier at this size"}
    info["n_vectors"] = len(wins)
    (out / "model.json").write_text(json.dumps(info, indent=2))
    q2 = load_export(out)
    tr = {}
    int_forward(q2, torch.from_numpy(x.astype(np.int64)), tr)
    np.savez(out / "vectors.npz", input=x, **{k: v.cpu().numpy() for k, v in tr.items()})
    print(json.dumps({"out": str(out), "size": s, "fc_acc_bits": [old, info["fc"]["acc_bits"]], "windows": wins,
                      "input_mean_code": float(x.mean()), "logits_distinct": int(len(np.unique(tr["fc.out"].numpy())))}))


if __name__ == "__main__":
    main()
