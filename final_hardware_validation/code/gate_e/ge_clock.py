"""
Gate E common-clock rule (owner instruction 3.3): both arms are built at 250 MHz with seed 1; if either fails strict
timing sign-off there, BOTH are rebuilt at 225 MHz (the failed 250 MHz builds are kept). Physical compute latency is
compared only at one common clock. If either arm also fails at 225 MHz, no common clock exists: exit 3 (the board
sessions are then blocked and the result is reported).

  v3x py 20_Final_Hardware_Validation/gate_e/scripts/ge_clock.py
-> results_r1/CLOCK_DECISION.json
"""
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from bv_common import BV, ORDER  # noqa: E402

sys.path.insert(0, str(BV.parent / "00_control"))
import hwv  # noqa: E402

V3X = "$V3/scripts/v3x"


def build_json(case, mhz):
    p = BV / "quartus" / case / f"r1_{mhz:g}MHz_s1" / "build.json"
    return json.loads(p.read_text()) if p.exists() else None


def brief(b):
    if not b:
        return None
    return {k: b.get(k) for k in ("tag", "compile_ok", "compile_sec", "restricted_fmax_mhz", "reportable_fmax_mhz",
                                  "timing_limit", "signoff_ok", "sof_sha256")} | {
        "worst_slack_ns": (b.get("timing_all_clocks") or {}).get("worst_slack_ns")}


def main():
    dec = {"rule": "250 MHz for both; if either fails strict sign-off, both at 225 MHz; compare only at a common clock",
           "attempts": {}}
    b250 = {c: build_json(c, 250) for c in ORDER}
    dec["attempts"]["250"] = {c: brief(b) for c, b in b250.items()}
    if all(b and b.get("signoff_ok") for b in b250.values()):
        dec.update(common_clock_mhz=250.0, tag="r1_250MHz_s1")
    else:
        for c in ORDER:  # rebuild both at 225 MHz, sequentially, inside the single Quartus chain
            t0 = time.time()
            st = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            log = BV.parent / "00_control/logs" / f"GE.build225.{c}.log"
            with open(log, "w") as fh:
                r = subprocess.run([V3X, "py", str(HERE / "ge_build_job.py"), "--case", c, "--core_mhz", "225"],
                                   stdout=fh, stderr=subprocess.STDOUT)
            hwv.ledger({"job_id": f"GE.build225.{c}", "phase": "gate_e_build", "configuration": f"{c} 225 MHz seed 1",
                        "queue": "quartus", "attempt": 1, "start_utc": st,
                        "finish_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                        "status": "done" if r.returncode == 0 else "failed", "exit_code": r.returncode,
                        "elapsed_s": round(time.time() - t0), "outputs": f"gate_e/quartus/{c}/r1_225MHz_s1",
                        "log": str(log), "failure_reason": "" if r.returncode == 0 else "225 MHz build tool failure"})
        b225 = {c: build_json(c, 225) for c in ORDER}
        dec["attempts"]["225"] = {c: brief(b) for c, b in b225.items()}
        if all(b and b.get("signoff_ok") for b in b225.values()):
            dec.update(common_clock_mhz=225.0, tag="r1_225MHz_s1")
        else:
            dec.update(common_clock_mhz=None, tag=None)
    dec["utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    out = BV / "results_r1/CLOCK_DECISION.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dec, indent=1))
    print(json.dumps(dec, indent=1))
    sys.exit(0 if dec["common_clock_mhz"] else 3)


if __name__ == "__main__":
    main()
