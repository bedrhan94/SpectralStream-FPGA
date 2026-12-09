"""
R4 reproduction runner, version 2 (R5). Re-runs the R4 analyses inside an extracted copy of the private R4 validation archive and
compares every output with the archived reference using compare_outputs.py (exact structure and identifiers,
documented floating-point tolerance, explicit decision checks, every non-zero difference reported).

Differences from version 1 (run_r4_reproduction.py, preserved unchanged in the package and the R4 archive):
- version 1 compared floating-point JSON values with exact equality, which failed in another Python / NumPy / SciPy
  environment although the results agreed to about 1e-10;
- version 1 copied each output to <name>.recorded before re-running, so a second run would have compared new outputs
  with outputs of the first run. Version 2 first verifies every reference file against the archive's SHA256SUMS.txt,
  copies the verified references once into _reference_v2/, and never overwrites them.

Usage (from the extracted package directory, Python with numpy, scipy, tifffile):
  python run_r4_reproduction_v2.py [--libdir <extra site-packages>] [--report reproduction_report_v2.json]
Exit code 0 only if every output passes and no file outside the package was opened.
"""
import argparse
import hashlib
import json
import os
import platform
import runpy
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import compare_outputs as CO  # noqa: E402

PKG = Path.cwd()
PROJ = PKG / "project"
V3 = PROJ / "Satellite_Extension/10_Spectral_CoDesign/V3"
R4 = V3 / "18_R4_Final_Scientific_Validation"
OUTPUTS = ["results/memory/memory_eval.json", "results/memory/per_compile.csv", "results/memory/per_array.csv",
           "results/cycles/cycles_eval.json", "results/cycles/runs.csv", "results/cycles/summary.md",
           "results/ml/stats_r4.json", "results/ml/stats_r4.md", "results/independent_checks.json",
           "results/e6/feasibility_chikusei.json", "results/e4/summary.md", "results/e4/summary.json"]
# structured outputs from which each Markdown report is generated (companion values for rounding-flip checks)
COMPANIONS = {"results/cycles/summary.md": ["results/cycles/cycles_eval.json", "results/cycles/runs.csv"],
              "results/ml/stats_r4.md": ["results/ml/stats_r4.json"],
              "results/e4/summary.md": ["results/e4/summary.json"]}
GT = R4 / "data/chikusei_gt/HyperspecVNIR_Chikusei_20140729_Ground_Truth"
STEPS = [("code/eval_memory.py", []), ("code/eval_cycles.py", []), ("code/summ_cycles.py", []), ("code/stats_r4.py", []),
         ("code/indep_check_r4.py", []), ("code/summ_tiles.py", []),
         ("code/e6_feasibility.py", ["--gt", str(GT) + ".bsq", "--hdr", str(GT) + ".hdr",
                                     "--out", str(R4 / "results/e6/feasibility_chikusei.json")])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--libdir", action="append", default=[])
    ap.add_argument("--report", default="reproduction_report_v2.json")
    a = ap.parse_args()
    sums = {}
    for line in (PKG / "SHA256SUMS.txt").read_text().splitlines():
        h, p = line.split("  ", 1)
        sums[p] = h
    refdir = PKG / "_reference_v2"
    for o in OUTPUTS:
        arc = "project/" + str((R4 / o).relative_to(PROJ))
        ref = refdir / o
        if not ref.exists():
            src = R4 / o
            if hashlib.sha256(src.read_bytes()).hexdigest() != sums[arc]:
                sys.exit(f"refusing: {o} differs from the archived file (SHA256SUMS); extract the package again")
            ref.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(src, ref)
        if hashlib.sha256(ref.read_bytes()).hexdigest() != sums[arc]:
            sys.exit(f"refusing: reference copy {ref} does not match the archive")
    allowed = [str(PKG), sys.prefix, sys.base_prefix, "/proc", "/dev", "/sys", "/etc", "/usr", "/tmp", str(HERE)] + \
        a.libdir + [p for p in sys.path if "site-packages" in p or "dist-packages" in p]
    outside = set()

    def hook(event, args):
        if event == "open" and args and isinstance(args[0], (str, bytes, os.PathLike)):
            p = os.path.abspath(os.fsdecode(args[0]))
            if not any(p.startswith(x) for x in allowed):
                outside.add(p)
    os.environ.update(R4_ROOT=str(R4), SATX_V3_ROOT=str(V3), SATX_ROOT=str(PROJ / "Satellite_Extension"))
    sys.path[:0] = [str(R4 / "code"), str(V3 / "02_Software"), str(V3 / "scripts")] + a.libdir
    sys.addaudithook(hook)
    for script, args in STEPS:
        sys.argv = [str(R4 / script)] + args
        print(f"== {script}", flush=True)
        runpy.run_path(str(R4 / script), run_name="__main__")
    reps = []
    for o in OUTPUTS:
        comp = []
        for c in COMPANIONS.get(o, []):          # structured sources of a Markdown report, reference and regenerated
            comp += CO.structured_values(c, (refdir / c).read_bytes()) + CO.structured_values(c, (R4 / c).read_bytes())
        reps.append(CO.compare_file(o, (refdir / o).read_bytes(), (R4 / o).read_bytes(), comp))
    import numpy
    import scipy
    env = {"python": platform.python_version(), "numpy": numpy.__version__, "scipy": scipy.__version__,
           "platform": platform.platform()}
    res = {"environment": env, "tolerance": {"abs": CO.ABS_TOL, "rel": CO.REL_TOL, "alpha": CO.ALPHA},
           "comparator": "compare_outputs.py revision 2 (2026-12-09)",
           "files": [r.as_dict() for r in reps],
           "all_pass": all(r.ok() for r in reps) and not outside,
           "byte_identical": sum(r.exact_identical for r in reps), "n_files": len(reps),
           "max_abs_diff": CO._jsonable(max(r.max_abs for r in reps)),
           "max_rel_diff": CO._jsonable(max(r.max_rel for r in reps)),
           "nan_mismatches": sum(r.nan_mismatches for r in reps),
           "decision_changes": sum(len(r.decision_changes) for r in reps),
           "files_opened_outside_package": sorted(outside)}
    Path(a.report).write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps({k: v for k, v in res.items() if k != "files"}, indent=1, default=str))
    for r in reps:
        print(f"{'PASS' if r.ok() else 'FAIL'}  {'identical' if r.exact_identical else 'within tolerance' if r.ok() else ''}"
              f"  {r.name}  nonzero diffs {len(r.diffs)}  max |d| {r.max_abs:.3g}")
    sys.exit(0 if res["all_pass"] else 1)


if __name__ == "__main__":
    main()
