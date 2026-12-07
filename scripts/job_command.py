"""
Translates recorded jobs (configs/jobs_*.json) into commands for this repository.

  python scripts/job_command.py configs/jobs_v3.json <job id> [<job id> ...]
  python scripts/job_command.py configs/jobs_v3.json --group hyr.confirm      (every job whose group starts so)
  python scripts/job_command.py configs/jobs_v3.json --match run_m4.py --match=s1_F_f16_s0_w4a6_qat
                                                                              (command line contains every text)
  python scripts/job_command.py configs/jobs_v3.json --list                   (groups and job counts)

The records keep the original workspace paths as tokens: V3/, CD/, SATX/ (see configs/README.md). Script paths are
mapped to the release layout; data and output paths become $SATX_V3_ROOT, $SATX_CD_ROOT and $SATX_ROOT, which env.sh
points into $SS_WORK. Jobs whose code is not part of this release (superseded RTL revisions, queue tooling) are
reported as such instead of being translated.
"""
import argparse
import collections
import json
import re
import shlex
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CODE = [("V3/02_Software/", "spectral/"), ("V3/03_RTL/m4g_r1/", "rtl/m4g_r1/"),
        ("V3/03_RTL/m4g/", "$SATX_V3_ROOT/00_Freeze_M4G/rtl/m4g/"),
        ("V3/03_RTL/m4g_nout/", "rtl/nout/"), ("V3/scripts/", "scripts/"),
        ("CD/03_RTL/make_synthetic_cd.py", "scripts/make_synthetic_cd.py")]
M4G_NOTE = ("recorded with revision m4g: run scripts/make_m4g_reference.py first (it rebuilds m4g from rtl/m4g_r1); "
            "for rtl/m4g_r1 use the same script under rtl/m4g_r1/")
DATA = {"V3": "$SATX_V3_ROOT", "CD": "$SATX_CD_ROOT", "SATX": "$SATX_ROOT", "ORIG": "$SS_ROOT"}
PIPE_CMDS = {"train", "pipe", "fetch", "prepare_ms", "msq", "eval", "arms"}


def map_script(path):
    for old, new in CODE:
        if path.startswith(old):
            name = path[len(old):]
            if old == "V3/03_RTL/m4g/":  # rebuilt by scripts/make_m4g_reference.py from rtl/m4g_r1
                return (new + name, True) if (ROOT / "rtl/m4g_r1" / name).exists() else (None, False)
            rel = new + name
            return (rel, False) if (ROOT / rel).exists() else (None, False)
    return None, False


def map_data(arg):
    return re.sub(r"(?<![\w$/.-])(V3|CD|SATX|ORIG)/", lambda m: DATA[m.group(1)] + "/", arg)


def quote(a):
    return a if re.fullmatch(r"\$[A-Z_0-9]+/[\w./=+,:@%-]*", a) else shlex.quote(a)


def translate(job, mode):
    cmd = list(job["cmd"])
    note = ""
    if cmd[0] in ("v3", "cd") and len(cmd) > 2 and cmd[1] == "py":
        script, m4g = map_script(cmd[2])
        if script is None:
            return None, f"not part of this release: {cmd[2]}"
        if m4g:
            note = M4G_NOTE
        out = ["./ss", cmd[0], "py", script] + [map_data(a) for a in cmd[3:]]
    elif cmd[0] in PIPE_CMDS:
        out = [f"SS_MODE={mode}", "./ss"] + [map_data(a) for a in cmd]
    else:
        return None, f"not part of this release: {' '.join(cmd[:3])}"
    return " ".join(quote(a) if i else a for i, a in enumerate(out)), note


def main():
    p = argparse.ArgumentParser()
    p.add_argument("jobs")
    p.add_argument("ids", nargs="*")
    p.add_argument("--group", default="")
    p.add_argument("--match", action="append", default=[],
                   help="select jobs whose command line contains this text (repeatable; use --match='--tf 4')")
    p.add_argument("--list", action="store_true")
    a = p.parse_args()
    d = json.loads(Path(a.jobs).read_text())
    mode = "cd" if "eurosat" in Path(a.jobs).name else "v3"
    jobs = {j["id"]: j for j in d["jobs"]}
    if a.list:
        c = collections.Counter(".".join((j["group"] or "").split(".")[:2]) for j in d["jobs"])
        for g, n in sorted(c.items()):
            print(f"{n:5d}  {g}")
        return 0
    if a.ids:
        sel = [jobs[i] for i in a.ids]
    else:
        sel = [j for j in d["jobs"] if (a.group or a.match) and (j["group"] or "").startswith(a.group)
               and all(m in " ".join(j["cmd"]) for m in a.match)]
    if not sel:
        print("no job selected", file=sys.stderr)
        return 2
    for j in sel:
        line, note = translate(j, mode)
        print(f"# {j['id']}  (group {j['group']}, recorded state {j['state']}, deps {len(j['deps'] or [])})")
        print(line if line else f"# {note}")
        if line and note:
            print(f"# note: {note}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
