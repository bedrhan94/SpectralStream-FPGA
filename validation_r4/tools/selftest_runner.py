"""
Self-test of the safety and completeness logic of run_r4_reproduction_v2.py (revision 3) on a synthetic, disposable
tree in a temporary directory. No R4 file is read or written.

Cases: only designated outputs are removed; a script that writes its outputs passes; a script that exits with status 0
without writing them, one that returns without writing them, one that leaves a pre-existing (stale) output untouched,
one that raises and one that exits with status 3 all fail; working-copy verification finds modified and missing files
and skips the designated outputs; references are verified and never overwritten.

Usage: python selftest_runner.py      Exit 0 if every case behaves as expected.
"""
import hashlib
import json
import os
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_r4_reproduction_v2 as RR  # noqa: E402

RR.print = lambda *a, **k: None   # keep the JSON report of this self-test clean (step progress lines)

cases = []


def case(name, ok):
    cases.append({"case": name, "as_expected": bool(ok)})


def h(b):
    return hashlib.sha256(b).hexdigest()


with tempfile.TemporaryDirectory() as td:
    root = Path(td)
    r4 = root / "r4"
    (r4 / "code").mkdir(parents=True)
    (r4 / "results/x").mkdir(parents=True)
    scripts = {
        "good.py": "from pathlib import Path\nPath(__file__).parent.parent.joinpath('results/x/a.json').write_text('{}')\n",
        "exit0.py": "import sys\nsys.exit(0)\n",
        "noop.py": "x = 1\n",
        "raises.py": "raise RuntimeError('boom')\n",
        "exit3.py": "import sys\nsys.exit(3)\n",
    }
    for n, src in scripts.items():
        (r4 / "code" / n).write_text(src)
    run = RR.run_script(r4)

    # removal of designated outputs only
    (r4 / "results/x/a.json").write_text("archived")
    (r4 / "results/x/keep.json").write_text("input")
    removed = RR.remove_designated(r4, ["results/x/a.json", "results/x/absent.json"])
    case("only the designated output is removed; inputs and directories stay",
         removed == ["results/x/a.json"] and not (r4 / "results/x/a.json").exists()
         and (r4 / "results/x/keep.json").read_text() == "input" and (r4 / "results/x").is_dir())

    so = {f"code/{n}": ["results/x/a.json"] for n in scripts}
    ok, log = RR.execute_steps(r4, [("code/good.py", [])], so, run)
    case("a script that writes its designated output passes", ok and log[0]["ok"])
    for n, why in (("exit0.py", "exits with status 0 without writing its output"),
                   ("noop.py", "returns without writing its output")):
        (r4 / "results/x/a.json").unlink(missing_ok=True)
        ok, log = RR.execute_steps(r4, [(f"code/{n}", [])], so, run)
        case(f"a script that {why} fails", not ok and log[-1]["missing_outputs"] == ["results/x/a.json"]
             and log[-1]["exit_status"] == 0)
    # stale output: present before the step, not written by it
    (r4 / "results/x/a.json").write_text("stale")
    old = time.time() - 100
    os.utime(r4 / "results/x/a.json", (old, old))
    ok, log = RR.execute_steps(r4, [("code/noop.py", [])], so, run)
    case("an output left over from before the step is not accepted as newly generated",
         not ok and log[-1]["outputs_not_written_by_this_step"] == ["results/x/a.json"])
    ok, log = RR.execute_steps(r4, [("code/raises.py", [])], so, run)
    case("a script that raises fails, with the error recorded", not ok and log[-1]["exit_status"] == 1
         and "boom" in (log[-1]["error"] or ""))
    ok, log = RR.execute_steps(r4, [("code/exit3.py", [])], so, run)
    case("a script that exits with status 3 fails", not ok and log[-1]["exit_status"] == 3)
    ok, log = RR.execute_steps(r4, [("code/good.py", []), ("code/noop.py", []), ("code/good.py", [])],
                               {"code/good.py": ["results/x/a.json"], "code/noop.py": ["results/x/b.json"]}, run)
    case("the run stops at the first step that does not generate its output", not ok and len(log) == 2)

    # working-copy verification and references
    pkg = root / "pkg"
    proj = pkg / "project"
    r4p = proj / "R4"
    (r4p / "results").mkdir(parents=True)
    (r4p / "code").mkdir()
    files = {"project/R4/code/s.py": b"print(1)\n", "project/R4/results/out.json": b'{"a": 1}',
             "project/R4/data.bin": b"\x00\x01"}
    for p, b in files.items():
        (pkg / p).write_bytes(b)
    sums = {p: h(b) for p, b in files.items()}
    skip = {"project/R4/results/out.json"}
    case("an unmodified working copy verifies", RR.verify_working_copy(pkg, sums, skip) == [])
    (pkg / "project/R4/results/out.json").write_bytes(b"changed output")
    case("a changed designated output is skipped by the working-copy check", RR.verify_working_copy(pkg, sums, skip) == [])
    (pkg / "project/R4/code/s.py").write_bytes(b"print(2)\n")
    (pkg / "project/R4/data.bin").unlink()
    bad = RR.verify_working_copy(pkg, sums, skip)
    case("a modified script and a missing input are found", sorted(bad) == ["project/R4/code/s.py", "project/R4/data.bin"])
    refdir = pkg / "_reference_v2"
    try:
        RR.prepare_references(proj, r4p, sums, refdir, ["results/out.json"])
        refused = False
    except SystemExit:
        refused = True
    case("a designated output that differs from the archive is refused as a reference", refused and not refdir.exists())
    (pkg / "project/R4/results/out.json").write_bytes(files["project/R4/results/out.json"])
    RR.prepare_references(proj, r4p, sums, refdir, ["results/out.json"])
    (pkg / "project/R4/results/out.json").write_bytes(b"regenerated, different")
    RR.prepare_references(proj, r4p, sums, refdir, ["results/out.json"])
    case("an existing verified reference is never overwritten",
         (refdir / "results/out.json").read_bytes() == files["project/R4/results/out.json"])
    (refdir / "results/out.json").write_bytes(b"tampered")
    try:
        RR.prepare_references(proj, r4p, sums, refdir, ["results/out.json"])
        refused = False
    except SystemExit:
        refused = True
    case("a tampered reference copy is refused", refused)

ok = all(c["as_expected"] for c in cases)
print(json.dumps({"all_as_expected": ok, "n_cases": len(cases), "cases": cases}, indent=1))
sys.exit(0 if ok else 1)
