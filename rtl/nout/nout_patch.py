"""
Process-local widening of ONE field of the base (CF1) descriptor packing, for the final M4 revision (03_RTL/m4g).

netgen_m4.build_m4 first packs an export with the frozen CF1 packer (netgen_cd.build) to obtain weights, constants
and the layer plan. That packer asserts n_out = h_out * w_out * ceil(c_out / 8) < 2^16. A 202x128^2 export whose stem
has 32 output channels (fsvd32, pw32) has n_out = 128 * 128 * 4 = 65,536 at the stem and fails that assertion.
M4 does not use the base n_out: the stem runs in the stream unit, and the M4 descriptors recompute n_out per tile with
their own field list (netgen_m4: `e["n_out"] = ...`, `fields_t`). netgen_m4 already widens h_in / w_in / h_out / w_out
of the base packing the same way (its `wide_fields`).

apply() replaces netgen_cd.desc_fields in this process only, so that n_out gets NOUT_BITS bits. Neither the CF1-frozen
netgen_cd.py nor any file of 03_RTL/m4g is modified. check_equiv.py shows that every file build_m4 writes outside
base/ is byte-identical with and without the patch.
"""
import hashlib
import os
import sys
from pathlib import Path

NOUT_BITS = 20  # 2^20 > 128 * 128 * ceil(64 / 8); the CF1 width is 16
HERE = Path(__file__).resolve().parent
V3 = Path(os.environ["SATX_V3_ROOT"])
M4G = Path(os.environ.get("SS_M4_DIR") or Path(__file__).resolve().parents[1] / "m4g_r1")  # release layout
CF1_RTL = Path(__file__).resolve().parents[1] / "packer"  # release layout


def apply():
    """Wrap netgen_cd.build so that n_out is widened only DURING the base packing call.

    netgen_cd.desc_fields itself stays the CF1 function: netgen_tile binds it by name at import (`from netgen_cd import
    desc_fields`) and derives the M4 descriptor fields from it (fields_t), which must stay as in m4g. Must run before
    netgen_m4 / netgen_tile are imported (netgen_m4 binds `build` by name at import)."""
    assert "netgen_m4" not in sys.modules and "netgen_tile" not in sys.modules, "apply() must run before netgen_m4"
    # the same search path netgen_m4 builds, so that its later `import netgen_cd` finds this (patched) module
    sys.path[:0] = [str(M4G), str(M4G.parent / "packer"), os.environ["ORIG_ROOT"], str(CF1_RTL)]
    import netgen_cd
    if getattr(netgen_cd.build, "_nout_patch", False):
        return netgen_cd
    orig_build = netgen_cd.build

    def build(*a, **k):
        cur = netgen_cd.desc_fields  # netgen_m4's wide_fields (h / w 8 bits) at this point

        def widened(*x):
            return [(n, NOUT_BITS) if n == "n_out" else (n, w) for n, w in cur(*x)]
        netgen_cd.desc_fields = widened
        try:
            return orig_build(*a, **k)
        finally:
            netgen_cd.desc_fields = cur
    build._nout_patch = True
    netgen_cd.build = build
    return netgen_cd


def provenance(netgen_cd):
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()  # noqa: E731
    return {"nout_bits": NOUT_BITS, "netgen_cd": str(Path(netgen_cd.__file__).resolve()),
            "netgen_cd_sha256": sha(netgen_cd.__file__), "nout_patch_sha256": sha(__file__),
            "m4g_netgen_m4_sha256": sha(M4G / "netgen_m4.py"), "m4g_run_m4_sha256": sha(M4G / "run_m4.py")}
