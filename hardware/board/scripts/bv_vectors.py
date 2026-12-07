"""
Reference vectors for the board runs (bit-exactness only; no labels are written, no accuracy is computed).

Inputs come from the VALIDATION split only (the sealed test splits are not touched): the first --n patches of the
split in loader order, integer-quantized exactly as the export's dataset variant. The integer reference is
flow.quant.int_forward on the pack's own export (model.npz), the same reference the RTL checks used. Checks before
saving: the export's vectors.npz inputs equal the first val patches, and int_forward reproduces the export's fc.out.
PATTERN-mode references (on-chip diagnostic images, bv_common.pattern_image) are computed for --keys.

  v3x py 11_Board_Validation/scripts/bv_vectors.py --cases hyrank_K2 hyrank_K1      (one dataset per process)
  cdx py 11_Board_Validation/scripts/bv_vectors.py --cases eurosat_cf1
-> packs/<case>/vectors_val.npz (x uint8, logits int64, cls, stem tensors of the first 8), vectors_pattern.npz
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bv_common import CASES, first_argmax, load_pack, pack_dir, pattern_image, pattern_tables  # noqa: E402

KEYS = [0x0, 0x5A5A_A5A5_0F0F_F0F0, 0x1234_5678_9ABC_DEF0, 0xFFFF_FFFF_FFFF_FFFF]


def load_val(ds, env):
    import torch
    SATX = Path(os.environ["SATX_ROOT"])
    sys.path[:0] = [str(Path(os.environ["SS_ROOT"]) / "scripts"), str(Path(os.environ["SS_ROOT"]) / "spectral")]  # release layout
    if ds.startswith("hyrank"):
        import hyrank_run
        hyrank_run.install()  # process-local HyRANK hooks: must precede the pipeline imports
    from integer_reference.orig_pipeline import install
    if ds.startswith("hyrank"):
        install(ds)
        import hyrank
        data = hyrank.load(ds, "cpu")
    elif ds.startswith("so2sat"):
        install(ds)
        import so2sat
        data = so2sat.load(ds, "cpu")
    else:
        assert env == "cdx" and os.environ.get("SATX_EXP_ROOT", "").endswith("10_Spectral_CoDesign/04_Experiments")
        install(ds)
        from dataloaders.eurosat import load
        data = load(ds, "cpu")
    x = data["val"][0]
    return x if isinstance(x, torch.Tensor) else torch.as_tensor(x)


def reference(export, x, keep_trace=8, stem="conv0"):
    import torch
    from flow.quant import int_forward, load_export
    q = load_export(export)  # CPU, exact integer arithmetic
    logits, stems = [], []
    with torch.no_grad():
        for i in range(0, len(x), 256):
            tr = {}
            xb = torch.as_tensor(x[i:i + 256]).to(torch.int64)
            lg = int_forward(q, xb, tr if i < keep_trace else None)
            logits.append(lg.cpu().numpy())
            if i < keep_trace:
                stems.append(tr[f"{stem}.out"][:keep_trace].cpu().numpy())
    return np.concatenate(logits).astype(np.int64), np.concatenate(stems)[:keep_trace]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", nargs="+", required=True)
    ap.add_argument("--n", type=int, default=5000)
    ap.add_argument("--skip_val", action="store_true")
    a = ap.parse_args()
    dss = {CASES[c]["dataset"] for c in a.cases if CASES[c]["dataset"]}
    assert len(dss) <= 1, "one dataset per process"
    x_val = None
    if dss and not a.skip_val:
        ds = dss.pop()
        t0 = time.time()
        x_val = load_val(ds, CASES[a.cases[0]]["env"])
        print(f"{ds}: val {tuple(x_val.shape)} {x_val.dtype} loaded in {time.time() - t0:.0f}s", flush=True)
    for case in a.cases:
        info, mj = load_pack(case)
        export = Path(info["export"])
        stem = mj["stem"]
        vec = np.load(export / "vectors.npz")
        out = pack_dir(case)
        rep = {"case": case, "export": str(export), "stem": stem}
        if x_val is not None and CASES[case]["dataset"]:
            n = min(a.n, len(x_val))
            x = x_val[:n].numpy().astype(np.int64)
            nv = len(vec["input"])
            rep["export_vectors_equal_val_0_n"] = bool(np.array_equal(vec["input"], x[:nv]))
            assert rep["export_vectors_equal_val_0_n"], f"{case}: export vectors are not the first val patches"
            assert x.min() >= 0 and x.max() < (1 << info["params"]["IN_W"]), "input outside the unsigned IN_W range"
            t0 = time.time()
            lg, st = reference(export, x, stem=stem)
            rep["int_forward_equals_export_fc_out"] = bool(np.array_equal(lg[:nv], vec["fc.out"].astype(np.int64)))
            assert rep["int_forward_equals_export_fc_out"], f"{case}: int_forward != export fc.out"
            cls = np.array([first_argmax(r) for r in lg])
            np.savez_compressed(out / "vectors_val.npz", x=x.astype(np.uint8), logits=lg, cls=cls, stem=st)
            rep.update(n_val=n, val_shape=list(x.shape), logits_range=[int(lg.min()), int(lg.max())],
                       ref_seconds=round(time.time() - t0, 1), class_hist=np.bincount(cls).tolist())
        # PATTERN references (and the export's own vectors for cases without a dataset)
        C, H, W = mj["input_shape"]
        in_w = info["params"]["IN_W"]
        t = pattern_tables(case, C, H, W, in_w)
        xs = np.stack([pattern_image(t, k, C, H, W, in_w) for k in KEYS])
        t0 = time.time()
        lg, st = reference(export, xs, keep_trace=len(KEYS), stem=stem)
        np.savez_compressed(out / "vectors_pattern.npz", keys=np.array(KEYS, dtype=np.uint64), x=xs.astype(np.uint8),
                            logits=lg, cls=np.array([first_argmax(r) for r in lg]), stem=st)
        rep.update(pattern_keys=[f"{k:016x}" for k in KEYS], pattern_cls=[first_argmax(r) for r in lg],
                   pattern_ref_seconds=round(time.time() - t0, 1))
        if not CASES[case]["dataset"]:
            nv = len(vec["input"])
            lg2, st2 = reference(export, vec["input"].astype(np.int64), keep_trace=nv, stem=stem)
            rep["int_forward_equals_export_fc_out"] = bool(np.array_equal(lg2, vec["fc.out"].astype(np.int64)))
            assert rep["int_forward_equals_export_fc_out"]
            np.savez_compressed(out / "vectors_export.npz", x=vec["input"].astype(np.uint8), logits=lg2,
                                cls=np.array([first_argmax(r) for r in lg2]), stem=st2)
        (out / "vectors.json").write_text(json.dumps(rep, indent=1))
        print(json.dumps(rep), flush=True)


if __name__ == "__main__":
    main()
