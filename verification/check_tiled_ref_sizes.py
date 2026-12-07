"""
Tiled software reference for image sizes that are not multiples of 4.

  python verification/check_tiled_ref_sizes.py <export dir>

Crops the stored input vectors of an integer export (`vectors.npz`) to several sizes, some of them not divisible by
the network stride of 4, and compares spectral/tiled_ref.tiled_forward with the untiled flow.quant.int_forward for
several tile sizes and for one tile covering the whole image. Logits and pooled sums must be bit-identical.
"""
import os
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(os.environ["SS_ROOT"]) / "spectral"))
from flow.quant import int_forward, load_export  # noqa: E402
from tiled_ref import final_hw, tiled_forward  # noqa: E402

SIZES = [(32, 32), (18, 18), (17, 23), (30, 30), (13, 13), (21, 16)]
TILES = [8, 16, None]  # None: one tile covering the whole image


def main():
    exp = Path(sys.argv[1])
    q = load_export(exp)
    z = torch.from_numpy(np.load(exp / "vectors.npz")["input"])[:2]
    n = bad = 0
    for h, w in SIZES:
        if h > z.shape[2] or w > z.shape[3]:
            continue
        x = z[:, :, :h, :w].contiguous()
        tr = {}
        ref = int_forward(q, x, tr)
        for T in TILES:
            t = T or max(h, w) + 4 - max(h, w) % 4
            logits, pooled, st = tiled_forward(q, x, t)
            ok = bool(torch.equal(logits, ref) and torch.equal(pooled, tr["pool.out"]))
            n += 1
            bad += not ok
            print(f"{h}x{w} tile {t}: final map {final_hw(q, (h, w))}, {st['tiles']} tiles, exact {ok}")
    print(f"{n - bad} of {n} exact")
    return 0 if n and not bad else 1


if __name__ == "__main__":
    sys.exit(main())
