"""Checks run_m4.py results: every case must pass; frame cycles are compared with the recorded matrix values.

  python verification/check_rtl.py <sim dir> <case>=<cycles,cycles> ...
"""
import json
import sys
from pathlib import Path


def main():
    sim = Path(sys.argv[1])
    bad = 0
    for arg in sys.argv[2:]:
        case, want = arg.split("=")
        want = [int(x) for x in want.split(",")]
        p = sim / case / "summary.json"
        if not p.exists():
            print(f"  {case}: FAIL (no summary.json; see the run log in $SS_WORK/smoke)")
            bad += 1
            continue
        s = json.loads(p.read_text())
        cyc = s.get("cycles")
        same = cyc == want
        print(f"  {case}: {'pass' if s.get('pass') else 'FAIL'}; frame cycles {cyc} "
              f"({'equal to' if same else 'different from'} the recorded {want})")
        bad += 0 if s.get("pass") else 1
    if bad:
        print(f"{bad} RTL case(s) failed")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
