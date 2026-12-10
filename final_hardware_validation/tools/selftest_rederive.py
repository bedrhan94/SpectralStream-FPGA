#!/usr/bin/env python3
"""Self-test of rederive_final_hw.py on disposable copies of the records (the released files are never modified).

Case 0 must pass: the unmodified records reproduce tools/expected_final_hw.json.
Cases 1-12 each change one recorded value or remove one file; every one must be detected (non-zero result or an
error). A tolerance or rule that let any of them through would fail this self-test.

  python3 tools/selftest_rederive.py        Exit 0 if every case behaves as expected; prints a JSON report.
"""
import contextlib
import csv
import io
import json
import re
import shutil
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import rederive_final_hw as RD  # noqa: E402


def sub(path, old, new, count=1):
    t = path.read_text()
    assert t.count(old) >= 1, (path, old)
    path.write_text(t.replace(old, new, count))


def jedit(path, fn):
    d = json.loads(path.read_text())
    fn(d)
    path.write_text(json.dumps(d))


def edit_entity(path, full_name, column, value):
    """replace one cell of the row whose Full Hierarchy Name is full_name in the verbatim entity table"""
    lines = path.read_text().splitlines()
    h = next(i for i, l in enumerate(lines) if l.startswith("; Compilation Hierarchy Node"))
    cols = [c.strip() for c in lines[h].strip().strip(";").split(";")]
    fi, ci = cols.index("Full Hierarchy Name"), cols.index(column)
    for i in range(h + 1, len(lines)):
        cells = lines[i].strip().strip(";").split(";")
        if len(cells) > fi and cells[fi].strip() == full_name:
            cells[ci] = " " + value + " "
            lines[i] = ";" + ";".join(cells) + ";"
            path.write_text("\n".join(lines) + "\n")
            return
    raise KeyError(full_name)


def set_csv(path, row, column, value):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    fields = list(rows[0].keys())
    rows[row][column] = value
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fields)
        w.writeheader()
        w.writerows(rows)


E, D = "records/gate_e/board/eurosat_cf1_E", "records/gate_e/board/eurosat_cf1_D"
QE = "records/gate_e/quartus/eurosat_cf1_E"
NCQ = "records/near_capacity/quartus"
CASES = [
    ("unmodified records", None, True),
    ("one idle-start cycle count changed (full8)", lambda r: jedit(r / E / "full8.json",
        lambda d: d.__setitem__("cyc_frame_values", [d["cyc_frame_values"][0] + 1])), False),
    ("board M20K total changed", lambda r: sub(r / QE / "board.fit.summary", "Total RAM Blocks : 136 /", "Total RAM Blocks : 137 /"), False),
    ("accelerator M20K changed in the entity table", lambda r: edit_entity(r / QE / "board_entity_extract.txt", "u_m4", "M20Ks", "86 (0)"), False),
    ("hold slack made negative", lambda r: sub(r / "records/gate_e/quartus/eurosat_cf1_D/board_timing_extract.txt",
        "; u_pll|core_pll_outclk0 ; 0.000 ;", "; u_pll|core_pll_outclk0 ; -0.001 ;"), False),
    ("sustained REPLAY rate changed", lambda r: jedit(r / D / "sustain.json",
        lambda d: [l.__setitem__("frames_per_s", l["frames_per_s"] * 1.001) for l in d["loops"] if l["source"] == "REPLAY"]), False),
    ("one CRC-checked frame removed (sustain8)", lambda r: jedit(r / E / "sustain8.json",
        lambda d: d.__setitem__("frames_checked", d["frames_checked"] - 1)), False),
    ("one mismatch inserted (rs_sweep)", lambda r: jedit(r / D / "rs_sweep.json",
        lambda d: d.__setitem__("mismatching_events", 1)), False),
    ("required count of NC5 changed", lambda r: sub(r / NCQ / "NC5/fit_error_extract.txt", "requires 354 M20K", "requires 355 M20K"), False),
    ("registered prediction of NC1 changed", lambda r: jedit(r / "protocol/NEAR_CAPACITY_PREREGISTRATION.json",
        lambda d: d["configurations"][0].__setitem__("m20k_point", d["configurations"][0]["m20k_point"] - 1)), False),
    ("one per-array upper-estimate violation inserted", lambda r: set_csv(r / "records/near_capacity/NEAR_CAPACITY_PER_ARRAY_CHECK.csv",
        0, "upper_violation", "True"), False),
    ("fit summary of NC6 changed", lambda r: sub(r / NCQ / "NC6/layer.fit.summary", "Total RAM Blocks : 349 /", "Total RAM Blocks : 350 /"), False),
    ("error extract of NC7 removed", lambda r: (r / NCQ / "NC7/fit_error_extract.txt").unlink(), False),
]


def run_case(fn):
    with tempfile.TemporaryDirectory() as td:
        root = Path(td) / "final_hardware_validation"
        shutil.copytree(ROOT, root, ignore=shutil.ignore_patterns("__pycache__"))
        if fn:
            fn(root)
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                rc = RD.main(["--root", str(root), "--expected", str(HERE / "expected_final_hw.json")])
        except SystemExit as e:
            return False, f"stopped: {e}"
        except Exception as e:  # missing file, unparsable record
            return False, f"error: {type(e).__name__}: {e}"
        rep = json.loads(buf.getvalue())
        return rc == 0, f"{len(rep['mismatches'])} mismatches"


def main():
    res, ok_all = [], True
    for name, fn, expect_pass in CASES:
        passed, detail = run_case(fn)
        ok = passed == expect_pass
        ok_all &= ok
        res.append({"case": name, "expected": "pass" if expect_pass else "detected", "passed": passed, "as_expected": ok,
                    "detail": detail})
    print(json.dumps({"all_as_expected": ok_all, "n_cases": len(res), "cases": res}, indent=1))
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
