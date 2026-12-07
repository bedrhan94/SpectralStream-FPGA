"""
Read-only parser for the RAM sections of Quartus fitter reports (*.fit.rpt): the "Fitter RAM Summary" (one row per
logical memory: type M20K / MLAB, depth, width) and the "Fitter Physical RAM Information" (one row per physical block
with the logical memory it holds). Used by memory_model_check.py.
"""
import re
from collections import Counter

_GEN = re.compile(r"\|auto_generated\|.*$")


def _table(lines, title):
    """rows (list of cell lists) of the report table whose title line is '; <title>'"""
    for i, ln in enumerate(lines):
        if ln.startswith("; " + title + " ") or ln.rstrip().rstrip(";").strip() == "; " + title:
            break
    else:
        return None, []
    # title, rule, header, rule, rows..., rule
    j = i + 1
    while j < len(lines) and not lines[j].startswith("; "):
        j += 1
    header = [c.strip() for c in lines[j].strip().strip(";").split(";")]
    rows = []
    j += 2
    while j < len(lines) and lines[j].startswith("; "):
        rows.append([c.strip() for c in lines[j].strip().strip(";").split(";")])
        j += 1
    return header, rows


def logical_name(full):
    """'u_m4|u_core|wmem_rtl_0|auto_generated|...' -> 'u_m4|u_core|wmem'"""
    n = _GEN.sub("", full)
    n = re.sub(r"(_rtl)+_\d+$", "", n)
    return n


def ram_inventory(path):
    """list of dicts {name, type, depth, width, bits, blocks}; blocks = physical M20K blocks of that memory
    (0 for MLAB). Returns (rams, n_physical_m20k)."""
    lines = open(path, errors="replace").read().splitlines()
    h, rows = _table(lines, "Fitter RAM Summary")
    rams = []
    if h is None:
        return rams, 0
    ix = {k: h.index(k) for k in ("Name", "Type", "Port A Depth", "Port A Width", "Port B Depth", "Port B Width",
                                  "Logical Size")}
    hp, prow = _table(lines, "Fitter Physical RAM Information")
    phys = Counter()
    if hp is not None:
        il, iname = hp.index("Physical RAM Location"), hp.index("Logical RAM Name")
        for r in prow:
            if r[il].startswith("M20K"):
                phys[logical_name(r[iname])] += 1
    for r in rows:
        name = logical_name(r[ix["Name"]])
        da, wa = int(r[ix["Port A Depth"]]), int(r[ix["Port A Width"]])
        rams.append({"name": name, "type": r[ix["Type"]], "depth": da, "width": wa,
                     "bits": int(r[ix["Logical Size"]]), "blocks": phys.get(name, 0)})
    return rams, sum(phys.values())
