"""
Strict Quartus Prime Pro timing-report parser (V3, 2026-11-30; replaces every slack-only Fmax reading in V3).

parse_sta(report, clock=None) reads a `*.sta.rpt` (Timing Analyzer, multi-corner) and returns, for ONE clock:
  - the SDC period, the Fmax Summary row (Fmax, Restricted Fmax, note, worst corner);
  - setup / hold / recovery / removal / minimum-pulse-width summary rows (slack, TNS, failing end points, corner);
  - the delay models each summary covers, the Unconstrained Paths Summary;
  - derived: setup-only Fmax 1 / (period - setup slack), cross-checked against the report's own Fmax column;
    slacks re-referenced to the Restricted-Fmax period, and the sign-off verdict at that clock and at any target.
It raises TimingParseError instead of guessing when a section is missing, a clock row is missing or duplicated, a number
does not parse, a note is unknown, the delay models are incomplete, or the report is internally inconsistent.

The reportable clock rate of a design is `reportable_fmax_mhz` = min(Restricted Fmax, setup-slack Fmax, recovery-slack
Fmax) (`06_Results/FMAX_CORRECTION_20261130.md`, `06_Results/TIMING_METHOD_V2.md`), valid only if
`signoff_at_reportable["ok"]` (hold and removal >= 0, no illegal or unconstrained clock). Re-referencing slacks to another period assumes single-clock, single-cycle paths
(true for every V3 core-only compile: one base clock `clk`).
"""
import re
from pathlib import Path

KNOWN_NOTES = {"", "limit due to minimum pulse width restriction", "limit due to low minimum pulse width restriction",
               "limit due to high minimum pulse width restriction"}
EXPECTED_MODELS = {"Slow fix6 100C Model", "Slow fix6 0C Model", "Slow fix6a 0C Model", "Fast fix6 0C Model"}
FMAX_TOL_MHZ = 0.15  # report rounding: Fmax to 0.01 MHz, slack to 0.001 ns (0.001 ns ~ 0.09 MHz at 300 MHz)
SLACK_TOL_NS = 0.002


class TimingParseError(ValueError):
    pass


def _cells(line):
    return [c.strip() for c in line.strip().strip(";").split(";")]


def _num(s, what):
    m = re.fullmatch(r"(-?\d+(?:\.\d+)?)(?:\s*MHz)?", s.strip())
    if not m:
        raise TimingParseError(f"{what}: cannot parse number {s!r}")
    return float(m.group(1))


def _table(lines, title):
    """Rows (dicts) of the report table titled `title`, [] for 'No paths to report.', and its delay-model list."""
    pat = re.compile(r"^;\s*" + re.escape(title) + r"\s*;\s*$")
    hits = [i for i, ln in enumerate(lines) if pat.match(ln)]
    if not hits:
        raise TimingParseError(f"missing table '{title}'")
    if len(hits) > 1:
        raise TimingParseError(f"ambiguous: {len(hits)} tables titled '{title}'")
    i = hits[0] + 1
    if i < len(lines) and re.fullmatch(r"-+", lines[i].strip()):  # boxed title without a table
        if i + 1 < len(lines) and lines[i + 1].strip() == "No paths to report.":
            return [], None
        raise TimingParseError(f"'{title}': title box without table or 'No paths to report.'")
    if i >= len(lines) or not lines[i].startswith("+"):
        raise TimingParseError(f"'{title}': unexpected layout at line {i + 1}")
    header = _cells(lines[i + 1])
    if not lines[i + 2].startswith("+"):
        raise TimingParseError(f"'{title}': header not followed by a rule")
    rows, j = [], i + 3
    while j < len(lines) and lines[j].startswith(";"):
        c = _cells(lines[j])
        if len(c) != len(header):
            raise TimingParseError(f"'{title}': row with {len(c)} cells, header has {len(header)}")
        rows.append(dict(zip(header, c)))
        j += 1
    if j >= len(lines) or not lines[j].startswith("+"):
        raise TimingParseError(f"'{title}': table not closed")
    models, k = None, j + 1
    while k < len(lines) and k <= j + 3 and lines[k].strip() and lines[k].strip() != "Delay Models:":
        k += 1
    if k < len(lines) and lines[k].strip() == "Delay Models:":
        models, k = [], k + 1
        while k < len(lines) and lines[k].strip():
            models.append(lines[k].strip())
            k += 1
    return rows, models


def _one(rows, key, clock, title, required=True):
    hit = [r for r in rows if r.get(key) == clock]
    if len(hit) > 1:
        raise TimingParseError(f"'{title}': {len(hit)} rows for clock {clock!r}")
    if not hit:
        if required:
            raise TimingParseError(f"'{title}': no row for clock {clock!r}")
        return None
    return hit[0]


def _slack_row(r, title):
    if r is None:
        return None
    out = {"slack_ns": _num(r["Slack"], f"{title} slack"), "tns_ns": _num(r["End Point TNS"], f"{title} TNS"),
           "failing_endpoints": int(_num(r["Failing End Points"], f"{title} failing")),
           "corner": r["Worst-Case Operating Conditions"]}
    if "Type" in r:
        out["type"] = r["Type"]
    return out


def parse_sta(report, clock=None):
    text = Path(report).read_text(errors="replace") if not isinstance(report, str) or "\n" not in report else report
    lines = text.splitlines()
    clocks, _ = _table(lines, "Clocks")
    names = [r["Clock Name"] for r in clocks]
    if len(set(names)) != len(names):
        raise TimingParseError(f"duplicate clock names {names}")
    if clock is None:
        user = [n for n in names if n != "altera_reserved_tck"]
        if len(user) != 1:
            raise TimingParseError(f"clock must be named: report has {names}")
        clock = user[0]
    crow = _one(clocks, "Clock Name", clock, "Clocks")
    period = _num(crow["Period"], "period")
    fm_rows, fm_models = _table(lines, "Fmax Summary")
    fm = _one(fm_rows, "Clock Name", clock, "Fmax Summary")
    note = fm["Note"]
    if note not in KNOWN_NOTES:
        raise TimingParseError(f"unknown Fmax note {note!r}")
    out = {"clock": clock, "period_ns": period, "fmax_mhz": _num(fm["Fmax"], "Fmax"),
           "restricted_fmax_mhz": _num(fm["Restricted Fmax"], "Restricted Fmax"), "fmax_note": note,
           "fmax_corner": fm["Worst-Case Operating Conditions"], "delay_models": {}}
    for title, key, req in (("Setup Summary", "setup", True), ("Hold Summary", "hold", True),
                            ("Recovery Summary", "recovery", False), ("Removal Summary", "removal", False),
                            ("Minimum Pulse Width Summary", "mpw", True)):
        rows, models = _table(lines, title)
        r = _one(rows, "Clock", clock, title, required=req)
        out[key] = _slack_row(r, title)
        if rows:
            if models is None or set(models) != EXPECTED_MODELS:
                raise TimingParseError(f"'{title}': delay models {models}, expected {sorted(EXPECTED_MODELS)}")
            out["delay_models"][key] = models
    if fm_models is None or set(fm_models) != EXPECTED_MODELS:
        raise TimingParseError(f"'Fmax Summary': delay models {fm_models}")
    un_rows, _ = _table(lines, "Unconstrained Paths Summary")
    un = {r["Property"]: (int(_num(r["Setup"], "unconstrained")), int(_num(r["Hold"], "unconstrained"))) for r in un_rows}
    for k in ("Illegal Clocks", "Unconstrained Clocks"):
        if k not in un:
            raise TimingParseError(f"Unconstrained Paths Summary lacks '{k}'")
    out["unconstrained"] = {k: list(v) for k, v in un.items()}
    # derived quantities and consistency
    s = out["setup"]["slack_ns"]
    if period - s <= 0:
        raise TimingParseError(f"setup slack {s} >= period {period}")
    out["setup_only_fmax_mhz"] = 1000.0 / (period - s)
    # The Fmax column is usually 1 / (period - worst setup slack). In ~4 % of the corpus it is higher by up to 1.5 MHz
    # (worst setup path into a fitter-created MLAB cell). The column is then not a sign-off value: the reportable clock
    # is min(Restricted Fmax, setup-slack Fmax). A column BELOW the slack figure, or a gap > 3 MHz, is rejected.
    gap = out["fmax_mhz"] - out["setup_only_fmax_mhz"]
    out["fmax_column_minus_slack_mhz"] = gap
    if gap < -FMAX_TOL_MHZ or gap > 3.0:
        raise TimingParseError(f"Fmax column {out['fmax_mhz']} vs 1/(period - setup slack) {out['setup_only_fmax_mhz']:.2f}")
    if out["restricted_fmax_mhz"] > out["fmax_mhz"] + 0.01:
        raise TimingParseError("Restricted Fmax above Fmax")
    limited = out["restricted_fmax_mhz"] < out["fmax_mhz"] - 0.005
    if limited != bool(note):
        raise TimingParseError(f"note {note!r} inconsistent with Fmax {out['fmax_mhz']} / restricted {out['restricted_fmax_mhz']}")
    out["limit"] = "mpw" if note else "setup"
    # Restricted Fmax covers setup (its Fmax column) and minimum pulse width, NOT recovery (asynchronous reset release):
    # the recovery limit 1 / (period - recovery slack) is applied separately. Hold / removal do not scale with period.
    cands = {"restricted": out["restricted_fmax_mhz"], "setup-slack": out["setup_only_fmax_mhz"]}
    if out["recovery"]:
        out["recovery_only_fmax_mhz"] = 1000.0 / (period - out["recovery"]["slack_ns"])
        cands["recovery"] = out["recovery_only_fmax_mhz"]
    out["reportable_fmax_mhz"] = min(cands.values())
    if out["reportable_fmax_mhz"] < out["restricted_fmax_mhz"] - 0.005:
        out["limit"] = min(cands, key=cands.get)  # setup-slack (Fmax column overstated) or recovery
    out["signoff_at_constraint"] = signoff(out, 1000.0 / period)
    out["signoff_at_restricted"] = signoff(out, out["restricted_fmax_mhz"])
    out["signoff_at_reportable"] = signoff(out, out["reportable_fmax_mhz"])
    if not out["signoff_at_reportable"]["ok"] and out["signoff_at_reportable"]["clocks_ok"]:
        out["not_signable"] = "hold or removal violated: no clock rate is valid on this netlist"
    return out


def signoff(t, f_mhz):
    """Slacks of the parsed clock re-referenced to frequency f (single-clock, single-cycle paths); ok = all >= 0."""
    d = 1000.0 / f_mhz - t["period_ns"]
    r = {"f_mhz": f_mhz, "setup_ns": t["setup"]["slack_ns"] + d, "hold_ns": t["hold"]["slack_ns"]}
    mpw = t["mpw"]
    r["mpw_ns"] = mpw["slack_ns"] + (d if mpw.get("type") == "Min Period" else d / 2)
    if t["recovery"]:
        r["recovery_ns"] = t["recovery"]["slack_ns"] + d
    if t["removal"]:
        r["removal_ns"] = t["removal"]["slack_ns"]
    un = t["unconstrained"]
    r["clocks_ok"] = un["Illegal Clocks"] == [0, 0] and un["Unconstrained Clocks"] == [0, 0]
    r["ok"] = r["clocks_ok"] and all(v >= -SLACK_TOL_NS for k, v in r.items() if k.endswith("_ns"))
    return r


def fit_summary(path):
    """Resources from layer.fit.summary; raises if a field is missing (no silent zero)."""
    t = Path(path).read_text(errors="replace")
    keys = {"alms": "Logic utilization (in ALMs)", "registers": "Total dedicated logic registers",
            "dsps": "Total DSP Blocks", "m20ks": "Total RAM Blocks", "block_mem_bits": "Total block memory bits",
            "status": "Fitter Status"}
    out = {}
    for k, label in keys.items():
        m = re.search(rf"^{re.escape(label)}\s*:\s*(.+)$", t, re.M)
        if not m:
            raise TimingParseError(f"{path}: fit summary lacks '{label}'")
        v = m.group(1).strip()
        out[k] = v.split(" - ")[0] if k == "status" else int(v.split("/")[0].replace(",", "").strip())
    if out["status"] != "Successful":
        raise TimingParseError(f"{path}: fitter status {out['status']!r}")
    return out
