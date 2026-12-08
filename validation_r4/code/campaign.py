"""
R4 campaign runner: resumable job queues with ledgers (all state under 18_/status).

  campaign.py add <jobs.json>            register jobs [{"id", "queue", "cmd": [..], "deps": [..], "est_sec", "group"}]
  campaign.py run --queue Q --par N      run the queue's ready jobs, at most N at a time, until none is left
  campaign.py status                     counts per queue / state, running jobs, resources
  campaign.py stop [--queue Q]           safe stop: no new job starts; running jobs finish (status/STOP[_Q])
  campaign.py resume [--queue Q]         remove the STOP file (then start `run` again; done jobs are skipped)
  campaign.py reset <id> --reason "..."  make a failed / blocked job pending again (logged in the failure ledger)
  campaign.py monitor                    append one resource line per minute to status/resources.csv

Rules: a job whose dependency failed is BLOCKED, never run. Failed jobs are never restarted automatically. No job
starts while C: has less than 60 GB free (the runner waits and logs). Every finished job is appended to
08_EXPERIMENT_LEDGER.csv; failed and blocked jobs also to 09_FAILURE_LEDGER.csv.
"""
import argparse
import csv
import fcntl
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

R4 = Path(os.environ["R4_ROOT"])
ST = R4 / "status"
JOBS, STATE = ST / "jobs.json", ST / "state.json"
LEDGER, FAILS = R4 / "08_EXPERIMENT_LEDGER.csv", R4 / "09_FAILURE_LEDGER.csv"
MIN_C_FREE_GB = 60


def now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class Lock:
    def __enter__(self):
        ST.mkdir(exist_ok=True)
        self.f = open(ST / ".lock", "w")
        fcntl.flock(self.f, fcntl.LOCK_EX)

    def __exit__(self, *a):
        fcntl.flock(self.f, fcntl.LOCK_UN)
        self.f.close()


def load(p, default):
    return json.loads(p.read_text()) if p.exists() else default


def save(p, obj):
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    tmp.replace(p)


def append_csv(path, row, header):
    new = not path.exists()
    with open(path, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(header)
        w.writerow([row.get(h, "") for h in header])


LH = ["id", "queue", "group", "state", "rc", "start_utc", "end_utc", "seconds", "est_sec", "log"]
FH = ["id", "queue", "group", "state", "rc", "time_utc", "reason", "log"]


def c_free_gb():
    return shutil.disk_usage("/mnt/c").free / 1e9


def cmd_add(path):
    new = json.loads(Path(path).read_text())
    with Lock():
        jobs = load(JOBS, [])
        ids = {j["id"] for j in jobs}
        dup = [j["id"] for j in new if j["id"] in ids]
        assert not dup, f"duplicate job ids refused: {dup[:5]}"
        for j in new:
            j.setdefault("deps", [])
            j.setdefault("group", "")
            j.setdefault("est_sec", 0)
            j["added_utc"] = now()
        save(JOBS, jobs + new)
    print(f"added {len(new)} jobs")


def finish(j, st, rc, t0, log):
    rec = {"id": j["id"], "queue": j["queue"], "group": j["group"], "state": st, "rc": rc,
           "start_utc": datetime.fromtimestamp(t0, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ") if t0 else "",
           "end_utc": now(), "seconds": round(time.time() - t0) if t0 else 0, "est_sec": j.get("est_sec", 0),
           "log": str(log.relative_to(R4)) if log else ""}
    append_csv(LEDGER, rec, LH)
    if st != "done":
        append_csv(FAILS, {**rec, "time_utc": rec["end_utc"], "reason": "rc != 0" if st == "failed" else "dependency failed"}, FH)
    return rec


def cmd_run(queue, par):
    running = {}
    waited = False
    while True:
        with Lock():
            jobs, state = load(JOBS, []), load(STATE, {})
            stop = (ST / "STOP").exists() or (ST / f"STOP_{queue}").exists()
            # reap
            for jid, (proc, t0, log) in list(running.items()):
                rc = proc.poll()
                if rc is not None:
                    st = "done" if rc == 0 else "failed"
                    j = next(x for x in jobs if x["id"] == jid)
                    state[jid] = {"state": st, "rc": rc, "end_utc": now(), "start_utc": state[jid]["start_utc"]}
                    finish(j, st, rc, t0, log)
                    del running[jid]
            # block jobs whose dependency failed / was blocked
            for j in jobs:
                if j["queue"] == queue and state.get(j["id"], {}).get("state", "pending") == "pending":
                    if any(state.get(d, {}).get("state") in ("failed", "blocked") for d in j["deps"]):
                        state[j["id"]] = {"state": "blocked", "end_utc": now()}
                        finish(j, "blocked", None, None, None)
            pend = [j for j in jobs if j["queue"] == queue and state.get(j["id"], {}).get("state", "pending") == "pending"]
            ready = [j for j in pend if all(state.get(d, {}).get("state") == "done" for d in j["deps"])]
            cfree = c_free_gb()
            if not stop and cfree >= MIN_C_FREE_GB:
                for j in ready[:max(0, par - len(running))]:
                    log = R4 / "logs" / f"{j['id']}.log"
                    log.parent.mkdir(exist_ok=True)
                    fh = open(log, "w")
                    proc = subprocess.Popen(j["cmd"], cwd=R4, stdout=fh, stderr=subprocess.STDOUT)
                    running[j["id"]] = (proc, time.time(), log)
                    state[j["id"]] = {"state": "running", "start_utc": now(), "pid": proc.pid}
            elif cfree < MIN_C_FREE_GB and not waited:
                append_csv(FAILS, {"id": "-", "queue": queue, "state": "waiting", "time_utc": now(),
                                   "reason": f"C: free {cfree:.1f} GB < {MIN_C_FREE_GB} GB, no new job started"}, FH)
                waited = True
            save(STATE, state)
        waiting_on_others = any(state.get(d, {}).get("state", "pending") in ("pending", "running")
                                for j in pend for d in j["deps"])
        if not running and (stop or not pend or (not ready and not waiting_on_others)):
            break
        time.sleep(5)
    print(f"queue {queue}: runner exits ({'stop requested' if stop else 'nothing left to run'})")


def cmd_status():
    jobs, state = load(JOBS, []), load(STATE, {})
    by = {}
    for j in jobs:
        s = state.get(j["id"], {}).get("state", "pending")
        by.setdefault(j["queue"], {}).setdefault(s, 0)
        by[j["queue"]][s] += 1
    print("time", now())
    for q, d in sorted(by.items()):
        print(f"  {q:10s} " + "  ".join(f"{k}={v}" for k, v in sorted(d.items())))
    for j in jobs:
        s = state.get(j["id"], {})
        if s.get("state") == "running":
            print(f"  RUNNING {j['id']} since {s['start_utc']}")
    print(f"  C: free {c_free_gb():.1f} GB; STOP files: {[p.name for p in ST.glob('STOP*')]}")
    try:
        print("  " + subprocess.run(["free", "-g"], capture_output=True, text=True).stdout.split("\n")[1])
        print("  GPU " + subprocess.run(["nvidia-smi", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader"],
                                       capture_output=True, text=True).stdout.strip())
    except Exception as e:  # noqa: BLE001
        print("  resource query failed", e)


def cmd_reset(jid, reason, force=False):
    with Lock():
        state = load(STATE, {})
        old = state.get(jid, {}).get("state")
        assert old in ("failed", "blocked") or (force and old == "done"),             f"{jid}: state {old}; only failed / blocked jobs (or, with --force, a done job whose result is a tool failure)"
        state.pop(jid)
        save(STATE, state)
        append_csv(FAILS, {"id": jid, "state": f"reset from {old}", "time_utc": now(), "reason": reason}, FH)
    print(f"{jid}: reset ({reason})")


def cmd_monitor():
    path = ST / "resources.csv"
    while not (ST / "STOP_MONITOR").exists():
        try:
            mem = subprocess.run(["free", "-m"], capture_output=True, text=True).stdout.split("\n")[1].split()
            gpu = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True).stdout.strip().split(",")
            load1 = os.getloadavg()[0]
            append_csv(path, {"utc": now(), "c_free_gb": round(c_free_gb(), 1),
                              "wsl_mem_used_mb": mem[2], "wsl_mem_avail_mb": mem[6], "gpu_mem_mb": gpu[0].strip(),
                              "gpu_util": gpu[1].strip() if len(gpu) > 1 else "", "load1": round(load1, 1)},
                       ["utc", "c_free_gb", "wsl_mem_used_mb", "wsl_mem_avail_mb", "gpu_mem_mb", "gpu_util", "load1"])
        except Exception:  # noqa: BLE001
            pass
        time.sleep(60)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sp = p.add_subparsers(dest="c", required=True)
    sp.add_parser("add").add_argument("jobs")
    r = sp.add_parser("run")
    r.add_argument("--queue", required=True)
    r.add_argument("--par", type=int, default=1)
    sp.add_parser("status")
    s = sp.add_parser("stop")
    s.add_argument("--queue")
    s = sp.add_parser("resume")
    s.add_argument("--queue")
    s = sp.add_parser("reset")
    s.add_argument("id")
    s.add_argument("--reason", required=True)
    s.add_argument("--force", action="store_true")
    sp.add_parser("monitor")
    a = p.parse_args()
    if a.c == "add":
        cmd_add(a.jobs)
    elif a.c == "run":
        cmd_run(a.queue, a.par)
    elif a.c == "status":
        cmd_status()
    elif a.c == "stop":
        (ST / (f"STOP_{a.queue}" if a.queue else "STOP")).touch()
        print("stop requested")
    elif a.c == "resume":
        f = ST / (f"STOP_{a.queue}" if a.queue else "STOP")
        if f.exists():
            f.unlink()
        print("stop file removed; start `run` again")
    elif a.c == "reset":
        cmd_reset(a.id, a.reason, a.force)
    elif a.c == "monitor":
        cmd_monitor()
