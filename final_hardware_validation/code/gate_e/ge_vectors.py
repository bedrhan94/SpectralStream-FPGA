"""
Gate E reference vectors. Only the eight existing permitted reference inputs are used: the export's own vectors.npz
(model.json "split": "val", n_vectors 8 = the first eight VALIDATION patches). No dataset is loaded, no test split is
opened, no label is read and no accuracy is computed.

The integer reference is flow.quant.int_forward on the export (model.npz), the reference every RTL check used. Checks:
  - model.json split == "val" and n_vectors == 8;
  - int_forward reproduces the export's stored fc.out exactly (all 8 frames);
  - cross-check (read-only): the first 8 entries of the earlier board campaign's eurosat_cf1 vectors_val.npz
    (11_Board_Validation/packs/eurosat_cf1) are the same inputs and logits;
  - both arms use the same export, hence identical references.
PATTERN-mode references (on-chip diagnostic images; the tables depend on the case name) are computed as in
bv_vectors.py.

  v3x py 20_Final_Hardware_Validation/gate_e/scripts/ge_vectors.py
-> packs/<case>/vectors_val.npz (x uint8 [8,13,64,64], logits int64, cls, stem traces), vectors_pattern.npz,
   vectors.json
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bv_common import ORDER, V3, first_argmax, load_pack, pack_dir, pattern_image, pattern_tables, sha  # noqa: E402
from bv_vectors import KEYS, reference  # noqa: E402

OLD = V3 / "11_Board_Validation/packs/eurosat_cf1/vectors_val.npz"


def main():
    exports = {load_pack(c)[0]["export"] for c in ORDER}
    assert len(exports) == 1, "the two arms must use the same export"
    export = Path(exports.pop())
    meta = json.loads((export / "model.json").read_text())
    assert meta["split"] == "val" and meta["n_vectors"] == 8, "export vectors are not the 8 validation vectors"
    vec = np.load(export / "vectors.npz")
    x = vec["input"].astype(np.int64)
    assert x.shape[0] == 8
    rep_common = {"export": str(export), "export_model_json_sha256": sha(export / "model.json"),
                  "export_model_npz_sha256": sha(export / "model.npz"),
                  "export_vectors_npz_sha256": sha(export / "vectors.npz"), "split": meta["split"],
                  "n_reference_inputs": int(x.shape[0]), "input_shape": list(x.shape[1:]),
                  "input_range": [int(x.min()), int(x.max())]}
    for case in ORDER:
        info, mj = load_pack(case)
        assert x.max() < (1 << info["params"]["IN_W"]) and x.min() >= 0
        stem = mj["stem"]
        lg, st = reference(export, x, stem=stem)
        eq = bool(np.array_equal(lg, vec["fc.out"].astype(np.int64)))
        assert eq, f"{case}: int_forward != export fc.out"
        cls = np.array([first_argmax(r) for r in lg])
        out = pack_dir(case)
        np.savez_compressed(out / "vectors_val.npz", x=x.astype(np.uint8), logits=lg, cls=cls, stem=st)
        rep = dict(rep_common, case=case, stem=stem, int_forward_equals_export_fc_out=eq,
                   logits_range=[int(lg.min()), int(lg.max())], cls=cls.tolist(),
                   note="cls = argmax of the integer logits of each reference input (no label is used)")
        if OLD.exists():
            with np.load(OLD) as z:
                rep["cross_check_earlier_board_vectors_first8"] = {
                    "file": str(OLD), "x_equal": bool(np.array_equal(z["x"][:8].astype(np.int64), x)),
                    "logits_equal": bool(np.array_equal(z["logits"][:8], lg))}
        C, Hh, W = mj["input_shape"]
        in_w = info["params"]["IN_W"]
        t = pattern_tables(case, C, Hh, W, in_w)
        xs = np.stack([pattern_image(t, k, C, Hh, W, in_w) for k in KEYS])
        lgp, stp = reference(export, xs, keep_trace=len(KEYS), stem=stem)
        np.savez_compressed(out / "vectors_pattern.npz", keys=np.array(KEYS, dtype=np.uint64), x=xs.astype(np.uint8),
                            logits=lgp, cls=np.array([first_argmax(r) for r in lgp]), stem=stp)
        rep.update(pattern_keys=[f"{k:016x}" for k in KEYS], pattern_cls=[first_argmax(r) for r in lgp],
                   vectors_val_sha256=sha(out / "vectors_val.npz"), vectors_pattern_sha256=sha(out / "vectors_pattern.npz"))
        (out / "vectors.json").write_text(json.dumps(rep, indent=1))
        print(json.dumps(rep))
    a, b = (np.load(pack_dir(c) / "vectors_val.npz") for c in ORDER)
    assert all(np.array_equal(a[k], b[k]) for k in ("x", "logits", "cls", "stem")), "arm references differ"
    print("arms share identical reference inputs and logits")


if __name__ == "__main__":
    main()
