"""
R4 reproduction runner, version 2 (R5; revision 3 of 2026-12-09). Re-runs the R4 analyses inside an extracted copy of the private
R4 validation archive and compares every output with the archived reference using compare_outputs.py (exact
structure and identifiers, documented floating-point tolerance for JSON / CSV, exact bytes for Markdown, explicit
decision checks, every numerical difference and non-finite mismatch reported).

Differences from version 1 (run_r4_reproduction.py, preserved unchanged in the package and the R4 archive):
- version 1 compared floating-point JSON values with exact equality, which failed in another Python / NumPy / SciPy
  environment although the results agreed to about 1e-10;
- version 1 copied each output to <name>.recorded before re-running, so a second run would have compared new outputs
  with outputs of the first run. Version 2 first verifies every reference file against the archive's SHA256SUMS.txt,
  copies the verified references once into _reference_v2/, and never overwrites them.

Safety and completeness rules (revision 3):
- The current directory must be a disposable extraction of the archive. Every file listed in SHA256SUMS.txt other than
  the designated outputs is verified before the run (unmodified code, inputs and records).
- With --archive <zip>, the archive is only read. Its sha256 is recorded before and after the run and must be
  unchanged, and the working copy's SHA256SUMS.txt must be byte-identical to the archive member.
- References: each designated output is verified against SHA256SUMS.txt and copied once into _reference_v2/. Existing
  reference copies are re-verified and never overwritten.
- Only the designated outputs (OUTPUTS) are then removed from the working copy, so that an archived file left in place
  cannot be mistaken for a regenerated one.
- Each script must write its own designated outputs (STEP_OUTPUTS). A script that returns, or exits with status 0,
  without writing every one of them fails the run, as does a non-zero exit or an exception.
- After all steps, every designated output must exist and must have been written during this run.

Usage (from the extracted package directory, Python with numpy, scipy, tifffile):
  python run_r4_reproduction_v2.py [--archive <private R4 validation archive .zip>] [--libdir <extra site-packages>]
                                   [--report reproduction_report_v2.json]
Exit code 0 only if every step generated its outputs, every output passes, the archive is unchanged and no file
outside the package was opened.
"""
import argparse
import hashlib
import json
import os
import platform
import runpy
import shutil
import sys
import time
import traceback
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import compare_outputs as CO  # noqa: E402

PKG = Path.cwd()
PROJ = PKG / "project"
V3 = PROJ / "Satellite_Extension/10_Spectral_CoDesign/V3"
R4 = V3 / "18_R4_Final_Scientific_Validation"
GT = R4 / "data/chikusei_gt/HyperspecVNIR_Chikusei_20140729_Ground_Truth"
STEPS = [("code/eval_memory.py", []), ("code/eval_cycles.py", []), ("code/summ_cycles.py", []), ("code/stats_r4.py", []),
         ("code/indep_check_r4.py", []), ("code/summ_tiles.py", []),
         ("code/e6_feasibility.py", ["--gt", str(GT) + ".bsq", "--hdr", str(GT) + ".hdr",
                                     "--out", str(R4 / "results/e6/feasibility_chikusei.json")])]
# the designated outputs each script must write (a later script may read an earlier script's outputs)
STEP_OUTPUTS = {
    "code/eval_memory.py": ["results/memory/memory_eval.json", "results/memory/per_compile.csv",
                            "results/memory/per_array.csv"],
    "code/eval_cycles.py": ["results/cycles/cycles_eval.json", "results/cycles/runs.csv"],
    "code/summ_cycles.py": ["results/cycles/summary.md"],
    "code/stats_r4.py": ["results/ml/stats_r4.json", "results/ml/stats_r4.md"],
    "code/indep_check_r4.py": ["results/independent_checks.json"],
    "code/summ_tiles.py": ["results/e4/summary.md", "results/e4/summary.json"],
    "code/e6_feasibility.py": ["results/e6/feasibility_chikusei.json"],
}
OUTPUTS = [o for s, _ in STEPS for o in STEP_OUTPUTS[s]]
assert len(OUTPUTS) == len(set(OUTPUTS)) == 12


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_sums(pkg):
    sums = {}
    for line in (pkg / "SHA256SUMS.txt").read_text().splitlines():
        h, p = line.split("  ", 1)
        sums[p] = h
    return sums


def arc_name(proj, r4, o):
    return "project/" + str((r4 / o).relative_to(proj))


def verify_working_copy(pkg, sums, skip):
    """files listed in SHA256SUMS.txt that are missing or modified in the working copy (designated outputs skipped)"""
    return [p for p, h in sums.items() if p not in skip and (not (pkg / p).is_file() or sha(pkg / p) != h)]


def prepare_references(proj, r4, sums, refdir, outputs):
    """verify each designated output against the archive sums and copy it once into refdir; never overwrite"""
    for o in outputs:
        arc, ref = arc_name(proj, r4, o), refdir / o
        if not ref.exists():
            src = r4 / o
            if not src.is_file() or sha(src) != sums[arc]:
                raise SystemExit(f"refusing: {o} is missing or differs from the archived file; extract the package again")
            ref.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, ref)
        if sha(ref) != sums[arc]:
            raise SystemExit(f"refusing: reference copy {ref} does not match the archive")


def remove_designated(r4, outputs):
    """remove only the designated output files from the working copy (never directories, never other files)"""
    removed = []
    for o in outputs:
        p = r4 / o
        if p.is_file() or p.is_symlink():
            p.unlink()
            removed.append(o)
    return removed


def run_script(r4):
    def run(script, args):
        sys.argv = [str(r4 / script)] + args
        try:
            runpy.run_path(str(r4 / script), run_name="__main__")
        except SystemExit as e:
            return 0 if e.code in (None, 0) else (e.code if isinstance(e.code, int) else 1), None
        except Exception:                       # noqa: BLE001 - recorded as a failed step
            return 1, traceback.format_exc(limit=5)
        return 0, None
    return run


def execute_steps(r4, steps, step_outputs, run):
    """run the steps in order; stop at the first step that fails or does not write all of its designated outputs"""
    log = []
    for script, args in steps:
        t0 = time.time()
        print(f"== {script}", flush=True)
        status, err = run(script, args)
        missing = [o for o in step_outputs[script] if not (r4 / o).is_file()]
        old = [o for o in step_outputs[script] if (r4 / o).is_file() and (r4 / o).stat().st_mtime < t0 - 1.0]
        ok = status == 0 and not missing and not old
        log.append({"script": script, "exit_status": status, "error": err, "missing_outputs": missing,
                    "outputs_not_written_by_this_step": old, "seconds": round(time.time() - t0, 2), "ok": ok})
        if not ok:
            return False, log
    return True, log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--libdir", action="append", default=[])
    ap.add_argument("--report", default="reproduction_report_v2.json")
    ap.add_argument("--archive", default=None, help="the archive this working copy was extracted from (read only)")
    a = ap.parse_args()
    if not (PKG / "SHA256SUMS.txt").is_file() or not R4.is_dir():
        sys.exit("refusing: run from the directory of an extracted R4 validation archive")
    archive = Path(a.archive).resolve() if a.archive else None
    arch = {"checked": archive is not None}
    if archive:
        if PKG.resolve() in archive.parents:
            sys.exit("refusing: the working copy must not contain the archive")
        arch["sha256_before"] = sha(archive)
        with zipfile.ZipFile(archive) as z:
            member = next(n for n in z.namelist() if n.rstrip("/").endswith("SHA256SUMS.txt") and n.count("/") <= 1)
            arch["sums_match_working_copy"] = z.read(member) == (PKG / "SHA256SUMS.txt").read_bytes()
        if not arch["sums_match_working_copy"]:
            sys.exit("refusing: the working copy was not extracted from this archive")
    sums = load_sums(PKG)
    out_arc = {arc_name(PROJ, R4, o) for o in OUTPUTS}
    refdir = PKG / "_reference_v2"
    bad = verify_working_copy(PKG, sums, out_arc)
    if bad:
        sys.exit(f"refusing: {len(bad)} archived files are missing or modified in the working copy, e.g. {bad[:3]}")
    prepare_references(PROJ, R4, sums, refdir, OUTPUTS)
    removed = remove_designated(R4, OUTPUTS)
    allowed = [str(PKG), sys.prefix, sys.base_prefix, "/proc", "/dev", "/sys", "/etc", "/usr", "/tmp", str(HERE)] + \
        a.libdir + [p for p in sys.path if "site-packages" in p or "dist-packages" in p] + ([str(archive)] if archive else [])
    outside = set()

    def hook(event, args):
        if event == "open" and args and isinstance(args[0], (str, bytes, os.PathLike)):
            p = os.path.abspath(os.fsdecode(args[0]))
            if not any(p.startswith(x) for x in allowed):
                outside.add(p)
    os.environ.update(R4_ROOT=str(R4), SATX_V3_ROOT=str(V3), SATX_ROOT=str(PROJ / "Satellite_Extension"))
    sys.path[:0] = [str(R4 / "code"), str(V3 / "02_Software"), str(V3 / "scripts")] + a.libdir
    sys.addaudithook(hook)
    t_run = time.time()
    steps_ok, steplog = execute_steps(R4, STEPS, STEP_OUTPUTS, run_script(R4))
    fresh = {o: (R4 / o).is_file() and (R4 / o).stat().st_mtime >= t_run - 1.0 for o in OUTPUTS}
    reps = []
    if steps_ok and all(fresh.values()):
        reps = [CO.compare_file(o, (refdir / o).read_bytes(), (R4 / o).read_bytes()) for o in OUTPUTS]
    if archive:
        arch["sha256_after"] = sha(archive)
        arch["unchanged"] = arch["sha256_after"] == arch["sha256_before"]
    import numpy
    import scipy
    env = {"python": platform.python_version(), "numpy": numpy.__version__, "scipy": scipy.__version__,
           "platform": platform.platform()}
    res = {"environment": env, "tolerance": {"abs": CO.ABS_TOL, "rel": CO.REL_TOL, "alpha": CO.ALPHA,
                                             "markdown": "exact bytes"},
           "comparator": "compare_outputs.py revision 3 (2026-12-09)", "runner": "run_r4_reproduction_v2.py revision 3",
           "archive": arch, "removed_before_run": removed, "steps": steplog, "all_steps_generated_outputs": steps_ok,
           "outputs_newly_generated": fresh, "files": [r.as_dict() for r in reps],
           "all_pass": steps_ok and all(fresh.values()) and len(reps) == len(OUTPUTS) and all(r.ok() for r in reps)
           and not outside and arch.get("unchanged", True),
           "byte_identical": sum(r.exact_identical for r in reps), "n_files": len(OUTPUTS),
           "max_abs_diff": CO._jsonable(max([r.max_abs for r in reps], default=0.0)),
           "max_rel_diff": CO._jsonable(max([r.max_rel for r in reps], default=0.0)),
           "nan_mismatches": sum(r.nan_mismatches for r in reps),
           "nonzero_numeric_diffs": sum(len(r.diffs) for r in reps),
           "decision_changes": sum(len(r.decision_changes) for r in reps),
           "files_opened_outside_package": sorted(outside)}
    Path(a.report).write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps({k: v for k, v in res.items() if k not in ("files", "steps")}, indent=1, default=str))
    for s in steplog:
        print(f"{'OK  ' if s['ok'] else 'FAIL'}  {s['script']}  exit {s['exit_status']}  {s['seconds']} s"
              + (f"  missing {s['missing_outputs']}" if s["missing_outputs"] else ""))
    for r in reps:
        print(f"{'PASS' if r.ok() else 'FAIL'}  {'identical' if r.exact_identical else 'within tolerance' if r.ok() else ''}"
              f"  {r.name}  nonzero diffs {len(r.diffs)}  max |d| {r.max_abs:.3g}  NaN mismatches {r.nan_mismatches}")
    sys.exit(0 if res["all_pass"] else 1)


if __name__ == "__main__":
    main()
