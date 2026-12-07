"""
03_RTL/m4g/run_m4.py (unchanged, run in this process) with the base-packing n_out widening of nout_patch.py.
Only for exports whose stem n_out does not fit the CF1 16-bit field (202x128^2 fsvd32 / pw32).

  run_m4_nout.py <the run_m4.py arguments>
-> exactly what run_m4.py writes (V3/03_RTL/sim/m4/<tag>/<export>_<mode>_tf<k>/), plus nout_wrapper.json there
"""
import argparse
import json
import runpy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nout_patch  # noqa: E402

p = argparse.ArgumentParser(add_help=False)
p.add_argument("--export", required=True)
p.add_argument("--tf", type=int, required=True)
p.add_argument("--stem_mode", default="tile")
p.add_argument("--tag", default="m4")
p.add_argument("--pattern", default="export")
a, _ = p.parse_known_args()
case = f"{Path(a.export).resolve().name}_{a.stem_mode}_tf{a.tf}" + (f"_{a.pattern}" if a.pattern != "export" else "")
pack = nout_patch.V3 / "03_RTL/sim/m4" / a.tag / case

cd = nout_patch.apply()
prov = nout_patch.provenance(cd)
sys.argv = [str(nout_patch.M4G / "run_m4.py")] + sys.argv[1:]
code = 0
try:
    runpy.run_path(str(nout_patch.M4G / "run_m4.py"), run_name="__main__")
except SystemExit as e:
    code = e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
if pack.exists():
    (pack / "nout_wrapper.json").write_text(json.dumps(dict(prov, run_m4_exit=code), indent=1) + "\n")
sys.exit(code)
