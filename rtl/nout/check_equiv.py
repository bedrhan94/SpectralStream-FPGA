"""
Equivalence of the n_out widening (nout_patch.py): pack exports that fit the CF1 16-bit field twice with m4g's
build_m4, once as is and once with the patch, and compare the sha256 of every file written outside base/. Also compares
them with the pack the m4g campaign already holds (03_RTL/sim/m4/m4g/<case>/), where that exists.

  check_equiv.py --scratch <empty dir> --case <export dir>:<mode>:<tf> [...]
-> 03_RTL/m4g_nout/equiv_check.json
"""
import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import nout_patch  # noqa: E402

CHILD = """
import sys, json
sys.path.insert(0, {here!r})
import nout_patch
if {patched}:
    nout_patch.apply()
else:
    sys.path[:0] = [str(nout_patch.M4G)]
from netgen_m4 import build_m4
build_m4({export!r}, {out!r}, {tf}, {mode!r})
"""


def digest(root, names=None):
    """sha256 per file outside base/; m4_pack.sv holds absolute ROM paths, so its pack directory is normalized."""
    root = Path(root).resolve()
    out = {}
    for p in sorted(root.rglob("*")):
        rel = p.relative_to(root)
        if not p.is_file() or rel.parts[0] == "base" or (names is not None and str(rel) not in names):
            continue
        b = p.read_bytes()
        if p.name == "m4_pack.sv":
            b = b.replace(str(root).encode(), b"<PACK>")
        out[str(rel)] = hashlib.sha256(b).hexdigest()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scratch", required=True)
    ap.add_argument("--case", nargs="+", required=True)
    a = ap.parse_args()
    scratch = Path(a.scratch)
    res = []
    for c in a.case:
        export, mode, tf = c.split(":")
        export = Path(export).resolve()
        name = f"{export.name}_{mode}_tf{tf}"
        dg = {}
        for patched in (False, True):
            out = scratch / f"{name}_{'patched' if patched else 'plain'}"
            if out.exists():
                shutil.rmtree(out)
            out.mkdir(parents=True)
            code = CHILD.format(here=str(HERE), patched=patched, export=str(export), out=str(out), tf=int(tf), mode=mode)
            subprocess.run([sys.executable, "-c", code], check=True)  # a fresh process each, so no patch leaks
            dg[patched] = digest(out)
        camp = nout_patch.V3 / "03_RTL/sim/m4/m4g" / name
        camp_eq = None
        if camp.exists():
            camp_eq = digest(camp, set(dg[False])) == dg[False]
        r = {"case": name, "files": len(dg[False]), "patched_equals_plain": dg[True] == dg[False],
             "differing": sorted(f for f in set(dg[True]) | set(dg[False]) if dg[True].get(f) != dg[False].get(f)),
             "plain_equals_campaign_pack": camp_eq}
        print(json.dumps(r))
        res.append(r)
    (HERE / "equiv_check.json").write_text(json.dumps({"provenance": nout_patch.provenance(nout_patch.apply()),
                                                       "cases": res}, indent=1) + "\n")
    sys.exit(0 if all(r["patched_equals_plain"] and r["plain_equals_campaign_pack"] is not False for r in res) else 1)


if __name__ == "__main__":
    main()
