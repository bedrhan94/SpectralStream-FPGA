"""
Rebuilds revision m4g (before the restart fix) from rtl/m4g_r1 by reverse-applying rtl/m4g_r1/m4_top_r1.diff.

m4g is the revision that was compiled for the hardware grid and used in the first board campaign; m4g_r1 differs from it
only in m4_top.sv (one gated ready signal plus comments). The packs of the recorded hardware and board jobs were built
with m4g, and the board scripts compare packs against it, so they expect it at $SATX_V3_ROOT/00_Freeze_M4G/rtl/m4g/.
The RTL output is checked against the recorded sha256 values. The packing, simulation and compile scripts are copied
next to it (they are the same for both revisions), so `python $SATX_V3_ROOT/00_Freeze_M4G/rtl/m4g/run_m4.py ...`
builds packs whose RTL snapshot is m4g, as in the recorded jobs.

  source env.sh && python scripts/make_m4g_reference.py
"""
import hashlib
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R1 = ROOT / "rtl" / "m4g_r1"
OUT = Path(os.environ["SATX_V3_ROOT"]) / "00_Freeze_M4G" / "rtl" / "m4g"
M4G_SHA256 = {
    "m4_top.sv": "8f6ebacc14dbe025c43bc7f345ee477821ce8ec3a28e290f611bb29a43190f60",
    "stream_conv_v4.sv": "68aa70ab681bbf33b17e6d7094a623abe352cb81dc1ab74a1335a1935dfd97e7",
    "net_core_m4.sv": "c8414e5f5af643889c26b37427100f569a0fee666e638775b442f2157b01035f",
    "m4_head.sv": "fd172aa180b87c235ddeb04ff58e9b026c8979a0bfdad24948657c89bf70349f",
    "m4_tb.sv": "eb62b41c28f6e43dcdd061d337b1eb0e0b743dcc6155152e4a633466ed63260f",
}
TOOLS = ["netgen_m4.py", "run_m4.py", "test_m4.py", "m4_matrix.py", "quartus_m4.py"]


def reverse_patch(new_lines, diff_text):
    """apply a single-file unified diff in reverse (new -> old)"""
    hunks, cur = [], None
    for line in diff_text.splitlines(keepends=True):
        m = re.match(r"@@ -(\d+)(?:,\d+)? \+(\d+)(?:,\d+)? @@", line)
        if m:
            cur = {"new_start": int(m.group(2)), "old": [], "new": []}
            hunks.append(cur)
        elif cur is not None and line[:1] in (" ", "-", "+"):
            body = line[1:]
            if line[0] in (" ", "-"):
                cur["old"].append(body)
            if line[0] in (" ", "+"):
                cur["new"].append(body)
    out = list(new_lines)
    for h in reversed(hunks):
        i = h["new_start"] - 1
        assert out[i:i + len(h["new"])] == h["new"], "diff does not match rtl/m4g_r1/m4_top.sv"
        out[i:i + len(h["new"])] = h["old"]
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for f in M4G_SHA256:
        data = (R1 / f).read_bytes()
        if f == "m4_top.sv":
            lines = reverse_patch(data.decode().splitlines(keepends=True), (R1 / "m4_top_r1.diff").read_text())
            data = "".join(lines).encode()
        got = hashlib.sha256(data).hexdigest()
        assert got == M4G_SHA256[f], f"{f}: sha256 {got} != recorded {M4G_SHA256[f]}"
        (OUT / f).write_bytes(data)
    for f in TOOLS:
        (OUT / f).write_bytes((R1 / f).read_bytes())
    print(f"m4g reference written to {OUT} (RTL sha256 verified; tools: {', '.join(TOOLS)})")


if __name__ == "__main__":
    main()
