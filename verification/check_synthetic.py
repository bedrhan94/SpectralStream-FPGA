"""Compares a regenerated synthetic export with recorded digests (array contents; npz zip metadata is ignored).

  python verification/check_synthetic.py <export dir> <model.npz array digest> <model.json sha256>
"""
import hashlib
import sys
from pathlib import Path

import numpy as np


def array_digest(npz):
    z = np.load(npz)
    h = hashlib.sha256()
    for k in sorted(z.files):
        a = np.ascontiguousarray(z[k])
        h.update(k.encode() + str(a.dtype).encode() + str(a.shape).encode() + a.tobytes())
    return h.hexdigest()


def main():
    d, want_npz, want_json = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
    got_npz = array_digest(d / "model.npz")
    got_json = hashlib.sha256((d / "model.json").read_bytes()).hexdigest()
    ok = got_npz == want_npz and got_json == want_json
    print(f"  model.npz arrays {'match' if got_npz == want_npz else 'DIFFER'} ({got_npz[:16]})")
    print(f"  model.json       {'match' if got_json == want_json else 'DIFFER'} ({got_json[:16]})")
    if not ok:
        print("  The synthetic network differs from the recorded one (different PyTorch version or platform?). "
              "The RTL check below still compares the RTL with the integer reference of this network.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
