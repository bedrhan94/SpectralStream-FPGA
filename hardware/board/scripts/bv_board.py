"""
Physical board runs on the DE23-Lite (owner authorization 2026-12-02: volatile JTAG programming only).

  v3x py 11_Board_Validation/scripts/bv_board.py program --case hyrank_K2 [--tag 250MHz_s1]
  v3x py 11_Board_Validation/scripts/bv_board.py link    --case hyrank_K2     identity, clock, JTAG bandwidth
  v3x py 11_Board_Validation/scripts/bv_board.py replay  --case hyrank_K2     line-rate frames, repeats, regions
  v3x py 11_Board_Validation/scripts/bv_board.py e2e     --case hyrank_K2 --n 100   STREAM end-to-end latency
  v3x py 11_Board_Validation/scripts/bv_board.py sweep   --case hyrank_K2 --n 4562  STREAM bit-exact sweep (AUTO)
  v3x py 11_Board_Validation/scripts/bv_board.py sustain --case hyrank_K2 --seconds 30
  v3x py 11_Board_Validation/scripts/bv_board.py restart --case hyrank_K2 --n 200
  v3x py 11_Board_Validation/scripts/bv_board.py faults  --case hyrank_K2      malformed transactions, injection

Every experiment generates a Tcl script (scripts/bv_lib.tcl + body) and its data files in board/<case>/<exp>/, runs
one System Console session there (tools/qbin/system-console), and parses res.txt into
results/board/<case>/<exp>.json. Reference values: packs/<case>/vectors_*.npz (int_forward), sim/<case>/dump.npz
(RTL region contents). Comparisons are exact (+-0 LSB).
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from bv_common import (BV, CASES, CSR, CTRL_CLR, CTRL_CONT, CTRL_FLUSH, CTRL_REF_CLR, CTRL_RST_CORE,  # noqa
                       CTRL_START, CTRL_STOP, DATA_BASE, HARNESS_ID, IBUF_BASE, MODE_PATTERN, MODE_REPLAY, MODE_STREAM,
                       PAR, REGION_BASE, REGION_STRIDE, RING_BASE, SNAP_BASE, BAD, input_words, load_pack, logit_crc,
                       mode_word, pack_dir, pack_lanes, region_words, sha, words_to_u32)

QBIN = Path(os.environ["SS_QBIN"])  # release layout
SESS = BV / "board"
REV = "m4g"
PART = 1 << 20  # bytes per data file (the data window is 1 MiB)
RES = BV / "results/board"  # original m4g + harness v1 (kept); set_rev() switches to results_r1/


def set_rev(rev):
    """m4g_r1 (harness v2) -> results_r1/board/, board/r1/; m4g with harness v2 -> results_r1/board_m4gv2/,
    board/m4gv2/; 'legacy' = the original m4g + harness v1 runs (results/board/, board/)"""
    global RES, SESS, REV
    REV = rev
    if rev == "m4g_r1":
        RES, SESS = BV / "results_r1/board", BV / "board/r1"
    elif rev == "m4g":
        RES, SESS = BV / "results_r1/board_m4gv2", BV / "board/m4gv2"
A = {k: 4 * v for k, v in CSR.items()}  # byte addresses


def hx(v):
    return f"0x{v:08x}"


# ---------------------------------------------------------------- System Console session
def session(case, exp, body, files=None, timeout=7200):
    d = SESS / case / exp
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    for name, data in (files or {}).items():
        (d / name).write_bytes(data)
    (d / "run.tcl").write_text((HERE / "bv_lib.tcl").read_text() + "\n" + body + "\nclose $RES\nclose_service master $m\n")
    t0 = time.time()
    r = subprocess.run([str(QBIN / "system-console"), "--script=run.tcl"], cwd=d, capture_output=True, text=True,
                       timeout=timeout)
    (d / "console.log").write_text(r.stdout[-200000:] + "\n--- stderr\n" + r.stderr[-50000:])
    res = {}
    if (d / "res.txt").exists():
        for ln in (d / "res.txt").read_text().splitlines():
            k, *v = ln.split()
            res.setdefault(k, []).append(v)
    return {"rc": r.returncode, "seconds": round(time.time() - t0, 2), "res": res, "dir": str(d)}


def save(case, exp, obj):
    (RES / case).mkdir(parents=True, exist_ok=True)
    obj = {"case": case, "experiment": exp, "rev": REV, "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           **obj}
    (RES / case / f"{exp}.json").write_text(json.dumps(obj, indent=1, default=str))
    return obj


def stats(xs):
    x = np.asarray(xs, float)
    if len(x) == 0:
        return None
    return {"n": int(len(x)), "min": float(x.min()), "median": float(np.median(x)), "mean": float(x.mean()),
            "std": float(x.std(ddof=1)) if len(x) > 1 else 0.0, "p95": float(np.percentile(x, 95)),
            "max": float(x.max())}


def signed64(lo, hi):
    v = int(lo) | (int(hi) << 32)
    return v - (1 << 64) if v >> 63 else v


def logits_from(vals, k):
    return [signed64(vals[2 * i], vals[2 * i + 1]) for i in range(k)]


def refs(case):
    d = pack_dir(case)
    def load(f):  # NpzFile decompresses a member on EVERY access: load each array once
        with np.load(f) as z:
            return {k: z[k] for k in z.files}
    out = {"pattern": load(d / "vectors_pattern.npz")}
    for n in ("val", "export"):
        f = d / f"vectors_{n}.npz"
        if f.exists():
            out[n] = load(f)
    return out


def u32bytes(words):
    return words_to_u32(words).astype("<u4").tobytes()


def build_info(case, tag):
    return json.loads((BV / "quartus" / case / tag / "build.json").read_text())


# ---------------------------------------------------------------- program (volatile JTAG configuration)
def program(case, tag):
    b = build_info(case, tag)
    assert b.get("signoff_ok"), f"{case}/{tag}: build did not sign off; not programmed"
    d = SESS / case / "program"
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    shutil.copy(b["sof"], d / "board.sof")
    assert sha(d / "board.sof") == b["sof_sha256"]
    t0 = time.time()
    j0 = subprocess.run([str(QBIN / "jtagconfig"), "-n"], cwd=d, capture_output=True, text=True)
    r = subprocess.run([str(QBIN / "quartus_pgm"), "-m", "JTAG", "-o", "p;board.sof"], cwd=d, capture_output=True,
                       text=True)
    t1 = time.time()
    j1 = subprocess.run([str(QBIN / "jtagconfig"), "-n"], cwd=d, capture_output=True, text=True)
    (d / "pgm.log").write_text(r.stdout + "\n--- stderr\n" + r.stderr)
    return save(case, "program", {"tag": tag, "sof_sha256": b["sof_sha256"], "rc": r.returncode,
                                  "program_seconds": round(t1 - t0, 2), "jtagconfig_before": j0.stdout.strip(),
                                  "jtagconfig_after": j1.stdout.strip(), "pgm_tail": r.stdout[-1500:],
                                  "mode": "volatile SRAM configuration through JTAG (quartus_pgm -m JTAG -o p;sof)"})


# ---------------------------------------------------------------- link: identity, clock, bandwidth
def link(case, tag):
    info, mj = load_pack(case)
    b = build_info(case, tag)
    depth = info["ibuf_words"]
    sizes = [s for s in (256, 1024, 4096, 16384) if s <= depth] + ([depth] if depth not in (256, 1024, 4096, 16384) else [])
    rng = np.random.default_rng(1)
    files, body = {}, []
    body += [f'out ID [rd {hx(A["ID"])}] [rd {hx(A["BUILD_ID"])}] [rd {hx(A["WORDS_PER_FRAME"])}] '
             f'[rd {hx(A["IBUF_DEPTH"])}] [rd {hx(A["GEOM0"])}] [rd {hx(A["GEOM1"])}]',
             f'wr {hx(A["SCRATCH"])} 0x5A5AA5A5', f'out SCRATCH [rd {hx(A["SCRATCH"])}]',
             f'out ERR [rdn {hx(A["ERR_PROTO"])} 5]',
             # core clock against the host clock: two timebase readings 3 s apart (each bracketed by host time)
             "set h0 [now]; set c0 [tb]; set h0b [now]", "after 3000", "set h1 [now]; set c1 [tb]; set h1b [now]",
             "out CLOCK $h0 $h0b $c0 $h1 $h1b $c1",
             # JTAG round trip: single 32-bit reads / writes
             "set t0 [now]", f"for {{set i 0}} {{$i < 200}} {{incr i}} {{ rd {hx(A['SCRATCH'])} }}", "set t1 [now]",
             f"for {{set i 0}} {{$i < 200}} {{incr i}} {{ wr {hx(A['SCRATCH'])} $i }}", "set t2 [now]",
             "out RTT $t0 $t1 $t2 200",
             f'wr {hx(A["MODE"])} {mode_word(MODE_REPLAY)}']
    for s in sizes:
        w = rng.integers(0, 1 << 62, s, dtype=np.uint64) & np.uint64((1 << (PAR * info["params"]["IN_W"])) - 1)
        files[f"bw_{s}.bin"] = u32bytes(w)
        files[f"bw_{s}.npy"] = b""
        np.save(BV / "board" / ".tmp.npy", w) if False else None
        body += [f"set v [loadu32 bw_{s}.bin]"]
        for rep in range(3):
            body += [f'wr {hx(A["MODE"])} {mode_word(MODE_REPLAY)}',
                     "set t0 [now]", "wrn 0x100000 $v", "set t1 [now]",
                     f"set rb [rdn 0x400000 {2 * s}]", "set t2 [now]",
                     f"out BWLIST {s} {rep} $t0 $t1 $t2 [expr {{$rb eq $v}}] [rd {hx(A['WPTR'])}]"]
        for rep in range(3):
            body += [f'wr {hx(A["MODE"])} {mode_word(MODE_REPLAY)}',
                     "set t0 [now]",
                     f"set e [catch {{master_write_from_file $m bw_{s}.bin 0x100000}} msg]", "set t1 [now]",
                     f"set e2 [catch {{master_read_to_file $m rb_{s}.bin 0x400000 {8 * s}}} msg2]", "set t2 [now]",
                     f"out BWFILE {s} {rep} $t0 $t1 $t2 $e $e2 [rd {hx(A['WPTR'])}]",
                     "if {$e} { out BWFILE_ERR [string map {\" \" _} $msg] }",
                     "if {$e2} { out BWFILE_ERR2 [string map {\" \" _} $msg2] }"]
    files = {k: v for k, v in files.items() if not k.endswith(".npy")}
    s = session(case, "link", "\n".join(body), files)
    r = s["res"]
    out = {"tag": tag, "session_seconds": s["seconds"], "rc": s["rc"]}
    if "ID" not in r:
        out["error"] = "no answer from the board (see console.log)"
        return save(case, "link", out)
    idv = [int(x) for x in r["ID"][0]]
    out.update(id=hx(idv[0]), id_ok=idv[0] == HARNESS_ID, build_id_ok=idv[1] == info["build_id"],
               words_per_frame=idv[2], ibuf_depth=idv[3], scratch_ok=int(r["SCRATCH"][0][0]) == 0x5A5AA5A5,
               errors_at_start=[int(x) for x in r["ERR"][0]])
    h0, h0b, c0, h1, h1b, c1 = (int(x) for x in r["CLOCK"][0])
    dt_us = ((h1 + h1b) - (h0 + h0b)) / 2
    out["clock"] = {"host_interval_s": dt_us / 1e6, "cycles": c1 - c0, "f_mhz": (c1 - c0) / dt_us,
                    "uncertainty_mhz": (c1 - c0) / dt_us * ((h0b - h0) + (h1b - h1)) / 2 / dt_us,
                    "target_mhz": b["core_mhz_target"]}
    t0, t1, t2, n = (int(x) for x in r["RTT"][0])
    out["jtag_single_read_us"] = (t1 - t0) / n
    out["jtag_single_write_us"] = (t2 - t1) / n
    bw = []
    for key in ("BWLIST", "BWFILE"):
        for row in r.get(key, []):
            sz, rep, a0, a1, a2 = (int(x) for x in row[:5])
            nbytes = 8 * sz
            ok = row[5] == "1" if key == "BWLIST" else (row[5] == "0")
            e = {"method": "master_write_32 list" if key == "BWLIST" else "master_write_from_file / read_to_file",
                 "words": sz, "bytes": nbytes, "rep": rep, "write_s": (a1 - a0) / 1e6, "read_s": (a2 - a1) / 1e6,
                 "write_MBps": nbytes / (a1 - a0), "read_MBps": nbytes / (a2 - a1), "wptr": int(row[-1])}
            if key == "BWLIST":
                e["readback_equal"] = ok
            else:
                e["write_error"], e["read_error"] = row[5] != "0", row[6] != "0"
                f = Path(s["dir"]) / f"rb_{sz}.bin"
                if f.exists():
                    e["readback_equal"] = f.read_bytes() == files[f"bw_{sz}.bin"]
            bw.append(e)
    out["bandwidth"] = bw
    out["file_errors"] = r.get("BWFILE_ERR", []) + r.get("BWFILE_ERR2", [])
    return save(case, "link", out)


# ---------------------------------------------------------------- REPLAY: line rate, repeats, regions
def replay(case, tag, repeats=200, n_patches=20):
    info, mj = load_pack(case)
    rf = refs(case)
    src = "val" if "val" in rf else "export"
    z = rf[src]
    k = info["params"]["K_CLS"]
    in_w = info["params"]["IN_W"]
    n_patches = min(n_patches, len(z["x"]))
    files, body = {}, []
    words = [input_words(z["x"][i], mj["passes"], in_w) for i in range(n_patches)]
    for i, w in enumerate(words):
        files[f"p{i}.bin"] = u32bytes(w)
    ctr = hx(A["LAST_CLS"])
    body += [f'wr {hx(A["CTRL"])} {CTRL_CLR}', f'wr {hx(A["MODE"])} {mode_word(MODE_REPLAY)}',
             "send_file p0.bin", f'wr {hx(A["REPLAY_LEN"])} {info["words_per_frame"]}',
             f'out WPTR [rd {hx(A["WPTR"])}]']
    # repeated line-rate frames of patch 0
    body += [f"for {{set r 0}} {{$r < {repeats}}} {{incr r}} {{",
             "  set t0 [now]", f'  wr {hx(A["CTRL"])} {CTRL_START}', "  set ok [wait_done [expr {$r + 1}] 20000]",
             "  set t1 [now]", f"  set c [rdn {ctr} 14]",
             f"  if {{$r % 50 == 0}} {{ out RL $r [rdn {hx(SNAP_BASE)} {2 * k}] }}",
             "  out RR $r $ok $t0 $t1 {*}$c", "}"]
    # region read-back after patch 0 (regions hold this frame's tensors)
    for reg in range(4):
        n = mj["region_words"][reg]
        if n:
            body += [f"read_file reg{reg}.bin {hx(REGION_BASE + REGION_STRIDE * reg)} {8 * n}", f"out REG {reg} {n}"]
    # different patches through REPLAY
    body += [f"for {{set i 0}} {{$i < {n_patches}}} {{incr i}} {{",
             f'  wr {hx(A["MODE"])} {mode_word(MODE_REPLAY)}', "  send_file p$i.bin",
             f"  set n0 [rd {hx(A['FRAMES_DONE'])}]",
             f'  wr {hx(A["CTRL"])} {CTRL_START}', "  set ok [wait_done [expr {$n0 + 1}] 20000]",
             f"  out RP $i $ok [rdn {ctr} 14] [rdn {hx(SNAP_BASE)} {2 * k}]", "}",
             f'out ERR [rdn {hx(A["ERR_PROTO"])} 5]']
    s = session(case, "replay", "\n".join(body), files)
    r = s["res"]
    out = {"tag": tag, "source": src, "session_seconds": s["seconds"], "rc": s["rc"], "repeats": repeats}
    if "RR" not in r:
        out["error"] = "no results (see console.log)"
        return save(case, "replay", out)
    lg0 = [int(v) for v in z["logits"][0]]
    cls0, crc0 = int(z["cls"][0]), logit_crc(lg0)
    names = ["last_cls", "last_crc", "run_cyc", "starve", "cyc_frame", "cyc_stream", "cyc_core", "cyc_overlap",
             "cyc_core_wait", "cyc_stream_wait", "cyc_fc", "in_words", "in_stall", "stem_words"]
    rows = [dict(zip(["r", "ok", "t0", "t1"] + names, map(int, row))) for row in r["RR"]]
    out["frames"] = len(rows)
    out["all_done"] = all(x["ok"] == 1 for x in rows)
    out["cls_crc_equal_all"] = all(x["last_cls"] == cls0 and x["last_crc"] == crc0 for x in rows)
    out["full_logits_checked"] = [{"r": int(row[0]), "equal": logits_from(list(map(int, row[1:])), k) == lg0}
                                  for row in r.get("RL", [])]
    for nm in ("cyc_frame", "run_cyc", "cyc_stream", "cyc_core", "cyc_fc", "starve", "in_words", "stem_words"):
        out[nm] = sorted(set(x[nm] for x in rows))
    out["rtl_cycles_clean"] = info.get("rtl_cycles_clean")
    simd = BV / "sim" / (f"{case}_m4g_r1" if REV == "m4g_r1" else case)
    sim = json.loads((simd / "report.json").read_text())
    simc = [c for c in sim["checks"] if c["name"] == "replay_frame0"]
    out["sim_replay_cyc_frame"] = simc[0]["cyc_frame"] if simc else None
    out["host_frame_us"] = stats([(x["t1"] - x["t0"]) for x in rows])
    # regions: S against int_forward, every region against the RTL simulation dump
    dump = np.load(simd / "dump.npz") if (simd / "dump.npz").exists() else {}
    regs = {}
    for row in r.get("REG", []):
        reg = int(row[0])
        v = np.frombuffer((Path(s["dir"]) / f"reg{reg}.bin").read_bytes(), "<u4").astype(np.uint64)
        got = [int(x) for x in (v[0::2] | (v[1::2] << np.uint64(32)))]
        e = {"words": len(got)}
        key = f"val0_region{reg}"
        if src == "val" and key in dump:
            e["equal_rtl_sim"] = got == [int(x) for x in dump[key]]
        if reg == 3 and "stem" in z:
            passes = mj["passes"] if mj["stem_mode"] == "tile" else mj["passes"][:1]
            sel = passes[-2:] if len(passes) > 1 else passes
            aw = info["params"]["AW"]
            bad = n = 0
            for p in sel:
                exp = [pack_lanes(w_, aw) for w_ in region_words(z["stem"][0], p["window"])]
                g = got[p["s_base"]:p["s_base"] + len(exp)]
                bad += sum(a != b_ for a, b_ in zip(g, exp)) + abs(len(g) - len(exp))
                n += len(exp)
            e["stem_vs_int_forward"] = {"words": n, "mismatches": bad}
        regs[reg] = e
    out["regions"] = regs
    pr = []
    for row in r.get("RP", []):
        i, ok = int(row[0]), int(row[1])
        c = list(map(int, row[2:16]))
        lg = logits_from(list(map(int, row[16:])), k)
        ref = [int(v) for v in z["logits"][i]]
        pr.append({"i": i, "done": ok == 1, "logits_equal": lg == ref, "cls_equal": c[0] == int(z["cls"][i]),
                   "crc_equal": c[1] == logit_crc(ref), "cyc_frame": c[4]})
    out["patches"] = pr
    out["patches_all_exact"] = bool(pr) and all(p["done"] and p["logits_equal"] and p["cls_equal"] and p["crc_equal"]
                                                for p in pr)
    out["errors_end"] = [int(x) for x in r["ERR"][0]] if "ERR" in r else None
    out["pass"] = bool(out["all_done"] and out["cls_crc_equal_all"] and all(x["equal"] for x in out["full_logits_checked"])
                       and out["patches_all_exact"] and len(out["cyc_frame"]) == 1
                       and all(v.get("equal_rtl_sim", True) and v.get("stem_vs_int_forward", {"mismatches": 0})["mismatches"] == 0
                               for v in regs.values()))
    return save(case, "replay", out)


# ---------------------------------------------------------------- STREAM end-to-end latency (one frame at a time)
def e2e(case, tag, n=100):
    info, mj = load_pack(case)
    rf = refs(case)
    src = "val" if "val" in rf else "export"
    z = rf[src]
    k = info["params"]["K_CLS"]
    in_w = info["params"]["IN_W"]
    n = min(n, len(z["x"]))
    files, prep = {}, []
    for i in range(n):
        t0 = time.perf_counter()
        w = input_words(z["x"][i], mj["passes"], in_w)
        b = u32bytes(w)
        prep.append(time.perf_counter() - t0)
        for j, o in enumerate(range(0, len(b), PART)):  # the data window is 1 MiB: larger frames go in parts
            files[f"f{i}_{j}.bin"] = b[o:o + PART]
        nparts = -(-len(b) // PART)
        frame_bytes = len(b)
    body = [f'wr {hx(A["CTRL"])} {CTRL_CLR}', f'wr {hx(A["MODE"])} {mode_word(MODE_STREAM)}',
            f"for {{set i 0}} {{$i < {n}}} {{incr i}} {{",
            "  set tl0 [now]", "  set tl1 [now]",
            "  set t0 [now]", f'  wr {hx(A["CTRL"])} {CTRL_START}', "  set t1 [now]",
            f"  for {{set j 0}} {{$j < {nparts}}} {{incr j}} {{ send_file f${{i}}_$j.bin }}",
            "  set t2 [now]", "  set ok [wait_done [expr {$i + 1}] 60000]", "  set t3 [now]",
            f"  set lg [rdn {hx(SNAP_BASE)} {2 * k}]", f"  set c [rdn {hx(A['LAST_CLS'])} 14]", "  set t4 [now]",
            "  out E $i $ok $tl0 $tl1 $t0 $t1 $t2 $t3 $t4 {*}$c {*}$lg", "}",
            f'out ERR [rdn {hx(A["ERR_PROTO"])} 5]']
    s = session(case, "e2e", "\n".join(body), files)
    r = s["res"]
    out = {"tag": tag, "source": src, "n": n, "session_seconds": s["seconds"], "rc": s["rc"],
           "bytes_per_frame_link": frame_bytes, "words_per_frame": info["words_per_frame"],
           "data_files_per_frame": nparts}
    if "E" not in r:
        out["error"] = "no results (see console.log)"
        return save(case, "e2e", out)
    rows = []
    for row in r["E"]:
        v = list(map(int, row))
        i, ok, tl0, tl1, t0, t1, t2, t3, t4 = v[:9]
        c = v[9:23]
        lg = logits_from(v[23:], k)
        ref = [int(x) for x in z["logits"][i]]
        rows.append({"i": i, "done": ok == 1, "exact": lg == ref and c[0] == int(z["cls"][i]) and c[1] == logit_crc(ref),
                     "file_load_us": tl1 - tl0, "start_us": t1 - t0, "input_write_us": t2 - t1, "wait_done_us": t3 - t2,
                     "result_read_us": t4 - t3, "end_to_end_us": t4 - t0, "run_cyc": c[2], "starve": c[3],
                     "cyc_frame": c[4]})
    nb = out["bytes_per_frame_link"]
    out.update(all_exact=all(x["done"] and x["exact"] for x in rows), frames=len(rows),
               host_pack_us=stats([1e6 * p for p in prep]), file_load_us=stats([x["file_load_us"] for x in rows]),
               start_cmd_us=stats([x["start_us"] for x in rows]), input_write_us=stats([x["input_write_us"] for x in rows]),
               wait_done_us=stats([x["wait_done_us"] for x in rows]), result_read_us=stats([x["result_read_us"] for x in rows]),
               end_to_end_us=stats([x["end_to_end_us"] for x in rows]),
               input_write_MBps=stats([nb / x["input_write_us"] for x in rows]),
               fpga_run_cycles=stats([x["run_cyc"] for x in rows]), fpga_starve_cycles=stats([x["starve"] for x in rows]),
               result_bytes=8 * k + 14 * 4, errors_end=[int(x) for x in r["ERR"][0]] if "ERR" in r else None,
               mismatching=[x["i"] for x in rows if not x["exact"]][:50])
    return save(case, "e2e", out)


# ---------------------------------------------------------------- STREAM AUTO sweep (bit-exactness over many patches)
def sweep(case, tag, n, chunk=500):
    info, mj = load_pack(case)
    rf = refs(case)
    src = "val" if "val" in rf else "export"
    z = rf[src]
    in_w = info["params"]["IN_W"]
    n = min(n, len(z["x"]))
    files, body = {}, [f'wr {hx(A["MODE"])} {mode_word(MODE_STREAM)}', f'wr {hx(A["CTRL"])} {CTRL_STOP}']
    t_prep = time.perf_counter()
    for c0 in range(0, n, chunk):
        idx = list(range(c0, min(n, c0 + chunk)))
        words = np.concatenate([input_words(z["x"][i], mj["passes"], in_w) for i in idx])
        data = u32bytes(words)
        parts = [data[o:o + PART] for o in range(0, len(data), PART)]
        for j, part in enumerate(parts):
            files[f"c{c0}_{j}.bin"] = part
        body += [f'wr {hx(A["CTRL"])} {CTRL_CLR}', f'wr {hx(A["MODE"])} {mode_word(MODE_STREAM)}',
                 f'wr {hx(A["FRAME_LIMIT"])} {len(idx)}',
                 "set t0 [now]", f'wr {hx(A["CTRL"])} {CTRL_START | CTRL_CONT}',
                 *[f"send_file c{c0}_{j}.bin" for j in range(len(parts))], "set t1 [now]",
                 f"set ok [wait_done {len(idx)} 600000]", "set t2 [now]",
                 f"out C {c0} {len(idx)} $ok $t0 $t1 $t2 [rd {hx(A['FRAMES_DONE'])}] [rd {hx(A['ERR_OVF'])}]",
                 f"read_file ring{c0}.bin {hx(RING_BASE)} {16 * len(idx)}", f"out R {c0}"]
    t_prep = time.perf_counter() - t_prep
    body += [f'wr {hx(A["FRAME_LIMIT"])} 0', f'out ERR [rdn {hx(A["ERR_PROTO"])} 5]']
    s = session(case, "sweep", "\n".join(body), files, timeout=36000)
    r = s["res"]
    out = {"tag": tag, "source": src, "n_requested": n, "chunk": chunk, "session_seconds": s["seconds"], "rc": s["rc"],
           "host_prep_s": round(t_prep, 2)}
    bad, checked, chunks = [], 0, []
    ring = {int(row[0]): [int(x) for x in np.frombuffer((Path(s["dir"]) / f"ring{row[0]}.bin").read_bytes(), "<u4")]
            for row in r.get("R", [])}
    for row in r.get("C", []):
        c0, m, ok, t0, t1, t2, fd, ovf = (int(x) for x in row)
        v = ring.get(c0, [])
        for j in range(m):
            if 4 * j + 3 >= len(v):
                bad.append({"i": c0 + j, "missing": True})
                continue
            fr, cl, crc = v[4 * j], v[4 * j + 1] & 0xFF, v[4 * j + 2]
            ref = [int(x) for x in z["logits"][c0 + j]]
            checked += 1
            if fr != j or cl != int(z["cls"][c0 + j]) or crc != logit_crc(ref) or (v[4 * j + 1] >> 8) & 1:
                bad.append({"i": c0 + j, "frame": fr, "cls": cl, "ref_cls": int(z["cls"][c0 + j])})
        chunks.append({"c0": c0, "frames": m, "done": ok == 1, "frames_done": fd, "err_ovf": ovf,
                       "write_s": (t1 - t0) / 1e6, "total_s": (t2 - t0) / 1e6})
    tot = sum(c["total_s"] for c in chunks)
    nbytes = sum(len(v) for k, v in files.items() if k.startswith("c"))
    out.update(chunks=chunks, frames_checked=checked, mismatches=len(bad), mismatch_list=bad[:100],
               all_exact=checked == n and not bad and all(c["done"] for c in chunks),
               stream_seconds=tot, frames_per_s_end_to_end=checked / tot if tot else None,
               link_MBps=nbytes / tot / 1e6 if tot else None, link_bytes=nbytes,
               errors_end=[int(x) for x in r["ERR"][0]] if "ERR" in r else None)
    return save(case, "sweep", out)


# ---------------------------------------------------------------- sustained on-chip operation (PATTERN / REPLAY loops)
def sustain(case, tag, seconds=30):
    info, mj = load_pack(case)
    rf = refs(case)
    vp = rf["pattern"]
    k1 = int(vp["keys"][1])
    files, body = {}, []
    loops = [("PATTERN", 1)]
    if info["replay_possible"]:
        src = "val" if "val" in rf else "export"
        files["p0.bin"] = u32bytes(input_words(rf[src]["x"][0], mj["passes"], info["params"]["IN_W"]))
        loops.append(("REPLAY", 0))
    for name, _ in loops:
        if name == "PATTERN":
            body += [f'wr {hx(A["MODE"])} {mode_word(MODE_PATTERN)}', f'wr {hx(A["KEY_LO"])} {hx(k1 & 0xFFFFFFFF)}',
                     f'wr {hx(A["KEY_HI"])} {hx(k1 >> 32)}']
        else:
            body += [f'wr {hx(A["MODE"])} {mode_word(MODE_REPLAY)}', "send_file p0.bin",
                     f'wr {hx(A["REPLAY_LEN"])} {info["words_per_frame"]}']
        body += [f'wr {hx(A["FRAME_LIMIT"])} 0', f'wr {hx(A["CTRL"])} {CTRL_CLR}',
                 f'wr {hx(A["CTRL"])} {CTRL_REF_CLR | CTRL_START | CTRL_CONT}', "after 500",
                 f"set h0 [now]; set c0 [tb]; set f0 [rd {hx(A['FRAMES_DONE'])}]",
                 f"after {int(seconds * 1000)}",
                 f"set h1 [now]; set c1 [tb]; set f1 [rd {hx(A['FRAMES_DONE'])}]",
                 f'wr {hx(A["CTRL"])} {CTRL_STOP}', "after 1000",
                 f"out L {name} $h0 $c0 $f0 $h1 $c1 $f1 [rdn {hx(A['FRAMES_STARTED'])} 4] [rd {hx(A['REF_CRC'])}] "
                 f"[rd {hx(A['REF_CLS'])}] [rd {hx(A['STATUS'])}] [rd {hx(A['CYC_FRAME'])}] [rd {hx(A['RUN_CYC'])}]"]
    s = session(case, "sustain", "\n".join(body), files, timeout=int(10 * seconds) + 600)
    out = {"tag": tag, "seconds_per_loop": seconds, "session_seconds": s["seconds"], "rc": s["rc"], "loops": []}
    for row in s["res"].get("L", []):
        name = row[0]
        h0, c0, f0, h1, c1, f1, fs, fd, rs, lm, rcrc, rcls, st, cyc, run = (int(x) for x in row[1:])
        if name == "PATTERN":
            ref = [int(x) for x in vp["logits"][1]]
            rc_ = int(vp["cls"][1])
        else:
            zz = rf["val" if "val" in rf else "export"]
            ref, rc_ = [int(x) for x in zz["logits"][0]], int(zz["cls"][0])
        f_meas = (c1 - c0) / (h1 - h0)
        out["loops"].append({"source": name, "frames_in_window": f1 - f0, "window_s_host": (h1 - h0) / 1e6,
                             "window_s_fpga": (c1 - c0) / (f_meas * 1e6), "frames_per_s": (f1 - f0) / ((h1 - h0) / 1e6),
                             "cycles_per_frame_incl_capture": (c1 - c0) / (f1 - f0) if f1 > f0 else None,
                             "cyc_frame": cyc, "run_cyc": run, "frames_started": fs, "frames_done": fd,
                             "restarts": rs, "loop_mismatch": lm, "ref_crc_equal": rcrc == logit_crc(ref),
                             "ref_cls_equal": rcls == rc_, "stopped": (st >> 4) & 1 == 0, "clock_mhz_measured": f_meas,
                             "pass": lm == 0 and rcrc == logit_crc(ref) and rcls == rc_ and f1 > f0})
    out["pass"] = bool(out["loops"]) and all(x["pass"] for x in out["loops"])
    return save(case, "sustain", out)


# ---------------------------------------------------------------- restarts and resets at arbitrary times (CONT loops)
def restart(case, tag, n=200, n_reset=20):
    info, mj = load_pack(case)
    rf = refs(case)
    vp = rf["pattern"]
    k2 = int(vp["keys"][2])
    rng = np.random.default_rng(3)
    delays = rng.integers(0, 4, n + n_reset)  # host 'after' ms between events (plus the JTAG latency jitter)
    files, body = {}, []
    loops = [("PATTERN", True)]
    if info["replay_possible"]:
        src = "val" if "val" in rf else "export"
        files["p0.bin"] = u32bytes(input_words(rf[src]["x"][0], mj["passes"], info["params"]["IN_W"]))
        loops.append(("REPLAY", False))
    for name, with_reset in loops:
        if name == "PATTERN":
            body += [f'wr {hx(A["MODE"])} {mode_word(MODE_PATTERN)}', f'wr {hx(A["KEY_LO"])} {hx(k2 & 0xFFFFFFFF)}',
                     f'wr {hx(A["KEY_HI"])} {hx(k2 >> 32)}']
        else:
            body += [f'wr {hx(A["MODE"])} {mode_word(MODE_REPLAY)}', "send_file p0.bin",
                     f'wr {hx(A["REPLAY_LEN"])} {info["words_per_frame"]}']
        body += [f'wr {hx(A["FRAME_LIMIT"])} 0', f'wr {hx(A["CTRL"])} {CTRL_CLR}',
                 f'wr {hx(A["CTRL"])} {CTRL_REF_CLR | CTRL_START | CTRL_CONT}', "after 50"]
        ev = []
        for i in range(n + (n_reset if with_reset else 0)):
            is_reset = with_reset and i % (n // n_reset + 1) == n // n_reset
            ev.append(f"after {int(delays[i])}")
            if is_reset:
                ev += [f'wr {hx(A["CTRL"])} {CTRL_RST_CORE}', "after 1",
                       f'wr {hx(A["CTRL"])} {CTRL_START | CTRL_CONT}', "incr nres"]
            else:
                ev += [f'wr {hx(A["CTRL"])} {CTRL_START}', "incr nst"]
        body += ["set nst 0; set nres 0"] + ev + ["after 200", f'wr {hx(A["CTRL"])} {CTRL_STOP}', "after 500",
                 f"out X {name} $nst $nres [rdn {hx(A['FRAMES_STARTED'])} 4] [rd {hx(A['REF_CRC'])}] "
                 f"[rd {hx(A['REF_CLS'])}] [rd {hx(A['STATUS'])}] [rd {hx(A['CNT_RESET_CORE'])}]",
                 f"out RING {name} [rdn {hx(RING_BASE)} 64]"]
    s = session(case, "restart", "\n".join(body), files, timeout=3600)
    out = {"tag": tag, "session_seconds": s["seconds"], "rc": s["rc"], "loops": []}
    for row in s["res"].get("X", []):
        name = row[0]
        nst, nres, fs, fd, rs, lm, rcrc, rcls, st, nrc = (int(x) for x in row[1:])
        if name == "PATTERN":
            ref, rc_ = [int(x) for x in vp["logits"][2]], int(vp["cls"][2])
        else:
            zz = rf["val" if "val" in rf else "export"]
            ref, rc_ = [int(x) for x in zz["logits"][0]], int(zz["cls"][0])
        out["loops"].append({"source": name, "host_starts": nst, "host_resets": nres, "frames_started": fs,
                             "frames_done": fd, "restarts_counted": rs, "loop_mismatch": lm,
                             "ref_crc_equal": rcrc == logit_crc(ref), "ref_cls_equal": rcls == rc_,
                             "stopped": (st >> 4) & 1 == 0, "core_resets_total": nrc,
                             "pass": lm == 0 and rcrc == logit_crc(ref) and rcls == rc_ and fd > 0 and rs > 0})
    out["pass"] = bool(out["loops"]) and all(x["pass"] for x in out["loops"])
    return save(case, "restart", out)


# ---------------------------------------------------------------- restart / reset diagnosis: every frame recorded
def restart_diag(case, tag, kind="reset", n=200, batch=20, source="PATTERN", seed=7, tagname=None, base_ms=0):
    """CONT loop with host events of one kind ('start' = restart by START, 'reset' = RESET_CORE + START|CONT, 'none'
    = no events, same duration); after every `batch` events the whole result ring since the last read is saved, so
    every completed frame (frame id, class, CRC, cycles) is kept and the event that preceded each one is known."""
    info, mj = load_pack(case)
    rf = refs(case)
    vp = rf["pattern"]
    key = int(vp["keys"][2])
    rng = np.random.default_rng(seed)
    delays = rng.integers(0, 4, n) + base_ms  # base_ms: frames longer than the event spacing (syn202)
    files, body = {}, []
    if source == "PATTERN":
        ref, rcls = [int(x) for x in vp["logits"][2]], int(vp["cls"][2])
        body += [f'wr {hx(A["MODE"])} {mode_word(MODE_PATTERN)}', f'wr {hx(A["KEY_LO"])} {hx(key & 0xFFFFFFFF)}',
                 f'wr {hx(A["KEY_HI"])} {hx(key >> 32)}']
    else:
        z = rf["val" if "val" in rf else "export"]
        ref, rcls = [int(x) for x in z["logits"][0]], int(z["cls"][0])
        files["p0.bin"] = u32bytes(input_words(z["x"][0], mj["passes"], info["params"]["IN_W"]))
        body += [f'wr {hx(A["MODE"])} {mode_word(MODE_REPLAY)}', "send_file p0.bin",
                 f'wr {hx(A["REPLAY_LEN"])} {info["words_per_frame"]}']
    body += [f'wr {hx(A["FRAME_LIMIT"])} 0', f'wr {hx(A["CTRL"])} {CTRL_CLR}',
             f'wr {hx(A["CTRL"])} {CTRL_REF_CLR | CTRL_START | CTRL_CONT}', "after 20", "set nb 0"]
    for i in range(n):
        body.append(f"after {int(delays[i])}")
        if kind == "reset":
            body += [f'wr {hx(A["CTRL"])} {CTRL_RST_CORE}', "after 1", f'wr {hx(A["CTRL"])} {CTRL_START | CTRL_CONT}']
        elif kind == "start":
            body.append(f'wr {hx(A["CTRL"])} {CTRL_START}')
        if (i + 1) % batch == 0:
            body += [f"set rc [rd {hx(A['RING_COUNT'])}]", f"read_file ring_$nb.bin {hx(RING_BASE)} 16384",
                     f"out B $nb {i} $rc [rd {hx(A['LOOP_MISMATCH'])}] [rd {hx(A['FRAMES_DONE'])}]", "incr nb"]
    body += [f'wr {hx(A["CTRL"])} {CTRL_STOP}', "after 300",
             f"out END [rdn {hx(A['FRAMES_STARTED'])} 4] [rd {hx(A['REF_CRC'])}] [rd {hx(A['REF_CLS'])}]"
             + ("" if REV == "m4g" and SESS == BV / "board" else
                f" [rd {hx(A['RS_BUSY'])}] [rd {hx(A['RS_IDLE'])}]")]  # harness v2: interrupted m4 frames
    name = tagname or f"restart_diag_{kind}_{source.lower()}"
    s = session(case, name, "\n".join(body), files, timeout=7200)
    r = s["res"]
    ref_crc = logit_crc(ref)
    frames = {}
    for row in r.get("B", []):
        nb, ev, rc, lm, fd = (int(x) for x in row)
        v = np.frombuffer((Path(s["dir"]) / f"ring_{nb}.bin").read_bytes(), "<u4").reshape(-1, 4)
        for e in range(min(rc, 1024)):
            fid = int(v[e, 0])
            if fid < rc and fid >= rc - 1024:
                frames[fid] = {"frame": fid, "cls": int(v[e, 1] & 0xFF), "conflict": int(v[e, 1] >> 8 & 1),
                               "crc": int(v[e, 2]), "cyc_frame": int(v[e, 3]), "after_event_batch": nb, "events_so_far": ev}
    bad = [f for f in frames.values() if f["crc"] != ref_crc or f["cls"] != rcls]
    end = [int(x) for x in r["END"][0]] if "END" in r else None
    cyc = sorted({f["cyc_frame"] for f in frames.values()})
    out = {"tag": tag, "kind": kind, "source": source, "events": n, "base_delay_ms": base_ms, "session_seconds": s["seconds"], "rc": s["rc"],
           "frames_recorded": len(frames), "frames_done": end[1] if end else None,
           "loop_mismatch_counter": end[3] if end else None, "ref_crc_equal": end and end[4] == ref_crc,
           "mismatching_frames": bad[:50], "n_mismatching_recorded": len(bad),
           "cyc_frame_values": cyc[:20], "n_distinct_cyc_frame": len(cyc),
           "gaps_in_record": (max(frames) + 1 - len(frames)) if frames else None,
           "interrupted_m4_frames": end[6] if end and len(end) >= 8 else None,
           "restarts_outside_m4_frame": end[7] if end and len(end) >= 8 else None}
    out["pass"] = bool(end) and end[3] == 0 and not bad
    return save(case, name, out)


# ---------------------------------------------------------------- hardware-timed restarts (harness v2 RS)
def _rs_source(case, rf, mj, info, files, body):
    if info["replay_possible"]:
        z = rf["val" if "val" in rf else "export"]
        files["p0.bin"] = u32bytes(input_words(z["x"][0], mj["passes"], info["params"]["IN_W"]))
        body += [f'wr {hx(A["MODE"])} {mode_word(MODE_REPLAY)}', "send_file p0.bin",
                 f'wr {hx(A["REPLAY_LEN"])} {info["words_per_frame"]}']
        return [int(x) for x in z["logits"][0]], int(z["cls"][0]), "REPLAY val 0"
    vp = rf["pattern"]
    key = int(vp["keys"][2])
    body += [f'wr {hx(A["MODE"])} {mode_word(MODE_PATTERN)}', f'wr {hx(A["KEY_LO"])} {hx(key & 0xFFFFFFFF)}',
             f'wr {hx(A["KEY_HI"])} {hx(key >> 32)}']
    return [int(x) for x in vp["logits"][2]], int(vp["cls"][2]), "PATTERN key 2"


def rs_sweep(case, tag, n=10000, chunk=1000):
    """n hardware-timed restarts at offsets base + (k * step mod range), range = the clean frame's harness run cycles
    (uniform over stream, core, fc and the tile changes). Every restarted frame is compared on chip (CRC + class) with
    the clean reference frame; each chunk's ring is read, so every event's result is kept."""
    info, mj = load_pack(case)
    rf = refs(case)
    files, body = {}, []
    ref, rcls, src = _rs_source(case, rf, mj, info, files, body)
    body += [f'wr {hx(A["RS_CTRL"])} 0', f'wr {hx(A["FRAME_LIMIT"])} 0', f'wr {hx(A["CTRL"])} {CTRL_CLR}',
             f'wr {hx(A["CTRL"])} {CTRL_REF_CLR | CTRL_START}', "wait_done 1 600000",
             f"set rng [rd {hx(A['RUN_CYC'])}]", "set step [expr {int($rng * 0.6180339887) | 1}]",
             "proc gcd {a b} { while {$b} { set t $b; set b [expr {$a % $b}]; set a $t }; return $a }",
             "while {[gcd $step $rng] != 1} { incr step 2 }",
             f"wr {hx(A['RS_BASE'])} 2", f"wr {hx(A['RS_STEP'])} $step", f"wr {hx(A['RS_RANGE'])} $rng",
             f"wr {hx(A['RS_CTRL'])} 1",
             f"out CFG $rng $step [rd {hx(A['REF_CRC'])}] [rd {hx(A['REF_CLS'])}] [rd {hx(A['CYC_FRAME'])}]",
             "set t0 [now]"]
    nch = -(-n // chunk)
    for c in range(nch):
        m = min(chunk, n - c * chunk)
        body += [f"set fd0 [rd {hx(A['FRAMES_DONE'])}]", f"wr {hx(A['FRAME_LIMIT'])} [expr {{$fd0 + {m}}}]",
                 "set th [now]", f'wr {hx(A["CTRL"])} {CTRL_START | CTRL_CONT}',
                 f"wait_done [expr {{$fd0 + {m}}}] 7200000",
                 f"read_file ring{c}.bin {hx(RING_BASE)} 16384",
                 f"out CH {c} {m} $fd0 [rd {hx(A['FRAMES_DONE'])}] [rd {hx(A['LOOP_MISMATCH'])}] [rd {hx(A['RS_COUNT'])}] "
                 f"[rd {hx(A['RS_MISSED'])}] [rd {hx(A['RS_BUSY'])}] [rd {hx(A['RS_IDLE'])}] [expr {{[now] - $th}}]"]
    body += ["set t1 [now]", f'wr {hx(A["RS_CTRL"])} 0', f'wr {hx(A["FRAME_LIMIT"])} 0',
             f"out END [expr {{$t1 - $t0}}] [rdn {hx(A['ERR_PROTO'])} 5]"]
    s = session(case, "rs_sweep", "\n".join(body), files, timeout=36000)
    r = s["res"]
    out = {"tag": tag, "source": src, "n_events": n, "session_seconds": s["seconds"], "rc": s["rc"]}
    if "CFG" not in r:
        out["error"] = "no results"
        return save(case, "rs_sweep", out)
    rng_, step, rcrc, rcl, cyc0 = (int(x) for x in r["CFG"][0])
    crc_ref = logit_crc(ref)
    out.update(range=rng_, step=step, base=2, ref_crc_equal=rcrc == crc_ref, ref_cls_equal=rcl == rcls,
               clean_cyc_frame=cyc0)
    bad, cycs, k = [], {}, 0
    for row in r.get("CH", []):
        c, m, fd0, fd1, lm, cnt, missed, busy, idle, us = (int(x) for x in row)
        v = np.frombuffer((Path(s["dir"]) / f"ring{c}.bin").read_bytes(), "<u4").reshape(-1, 4)
        for j in range(m):
            e = v[(fd0 + j) % 1024]
            off = 2 + (k * step) % rng_
            cycs[int(e[3])] = cycs.get(int(e[3]), 0) + 1
            if int(e[0]) != fd0 + j or int(e[2]) != crc_ref or int(e[1] & 0xFF) != rcls:
                bad.append({"event": k, "offset": off, "frame": int(e[0]), "crc": f"{int(e[2]):08x}", "cyc": int(e[3])})
            k += 1
        out.setdefault("chunks", []).append({"chunk": c, "events": m, "frames_done": fd1, "loop_mismatch": lm,
                                             "rs_count": cnt, "rs_missed": missed, "rs_busy": busy, "rs_idle": idle,
                                             "seconds": us / 1e6})
    last = out.get("chunks", [{}])[-1]
    out.update(events_recorded=k, mismatching_events=len(bad), mismatch_list=bad[:50],
               loop_mismatch=last.get("loop_mismatch"), restarts_issued=last.get("rs_count"),
               restarts_missed=last.get("rs_missed"), interrupted_m4_frames=last.get("rs_busy"),
               restarts_not_in_m4_frame=last.get("rs_idle"),
               cyc_frame_of_restarted_frames=dict(sorted(cycs.items())[:12]), n_distinct_cyc=len(cycs),
               seconds=float(r["END"][0][0]) / 1e6 if "END" in r else None,
               offsets_hist_10bins=np.histogram([2 + (j * step) % rng_ for j in range(k)], bins=10,
                                                range=(0, rng_))[0].tolist())
    out["pass"] = bool(out["ref_crc_equal"] and out["ref_cls_equal"] and k == n and not bad and out["loop_mismatch"] == 0)
    return save(case, "rs_sweep", out)


def rs_known(case, tag, offsets, reps=50):
    """targeted restarts at fixed harness offsets (the offsets that fail with the original m4g in simulation): every
    event is one START (armed), restarted by the harness at the offset; the restarted frame's COMPLETE logits are read
    and compared with the reference (full-logit comparison, not CRC)"""
    info, mj = load_pack(case)
    rf = refs(case)
    k = info["params"]["K_CLS"]
    files, body = {}, []
    ref, rcls, src = _rs_source(case, rf, mj, info, files, body)
    body += [f'wr {hx(A["RS_CTRL"])} 0', f'wr {hx(A["FRAME_LIMIT"])} 0', f'wr {hx(A["CTRL"])} {CTRL_CLR}']
    for off in offsets:
        body += [f"wr {hx(A['RS_BASE'])} {off}", f"wr {hx(A['RS_STEP'])} 0", f"wr {hx(A['RS_RANGE'])} 1",
                 f"wr {hx(A['RS_CTRL'])} 1",
                 f"for {{set i 0}} {{$i < {reps}}} {{incr i}} {{",
                 f"  set b0 [rd {hx(A['RS_BUSY'])}]; set n0 [rd {hx(A['FRAMES_DONE'])}]",
                 f'  wr {hx(A["CTRL"])} {CTRL_START}', "  set ok [wait_done [expr {$n0 + 1}] 600000]",
                 f"  out K {off} $i $ok [expr {{[rd {hx(A['RS_BUSY'])}] - $b0}}] [rd {hx(A['RS_LAST_M4CYC'])}] "
                 f"[rdn {hx(A['LAST_CLS'])} 5] [rdn {hx(SNAP_BASE)} {2 * k}]", "}",
                 f'wr {hx(A["RS_CTRL"])} 0']
    s = session(case, "rs_known", "\n".join(body), files, timeout=36000)
    rows = []
    crc_ref = logit_crc(ref)
    for row in s["res"].get("K", []):
        v = list(map(int, row))
        off, i, ok, intr, m4cyc = v[:5]
        c = v[5:10]
        lg = logits_from(v[10:], k)
        rows.append({"offset": off, "rep": i, "done": ok == 1, "interrupted": intr == 1, "m4_cyc_at_restart": m4cyc,
                     "logits_equal": lg == ref, "cls_equal": c[0] == rcls, "crc_equal": c[1] == crc_ref,
                     "cyc_frame": c[4]})
    per = {}
    for x in rows:
        q = per.setdefault(x["offset"], {"events": 0, "interrupted": 0, "full_logit_mismatches": 0,
                                         "m4_cyc_at_restart": set()})
        q["events"] += 1
        q["interrupted"] += x["interrupted"]
        q["full_logit_mismatches"] += int(not (x["done"] and x["logits_equal"] and x["cls_equal"]))
        q["m4_cyc_at_restart"].add(x["m4_cyc_at_restart"])
    for q in per.values():
        q["m4_cyc_at_restart"] = sorted(q["m4_cyc_at_restart"])
    out = {"tag": tag, "source": src, "offsets": offsets, "reps": reps, "session_seconds": s["seconds"], "rc": s["rc"],
           "events": len(rows), "interrupted": sum(x["interrupted"] for x in rows),
           "full_logit_mismatches": sum(int(not (x["done"] and x["logits_equal"] and x["cls_equal"])) for x in rows),
           "per_offset": {str(k_): v for k_, v in per.items()}}
    out["pass"] = out["events"] == len(offsets) * reps and out["full_logit_mismatches"] == 0
    return save(case, "rs_known", out)


# ---------------------------------------------------------------- malformed transactions and injection on the board
def faults(case, tag, n_inject=20):
    info, mj = load_pack(case)
    rf = refs(case)
    depth = info["ibuf_words"]
    files, body = {}, [f'wr {hx(A["CTRL"])} {CTRL_CLR}', f'wr {hx(A["MODE"])} {mode_word(MODE_STREAM)}',
                       "wr 0x100004 0x11111111", f"out P1 [rd {hx(A['ERR_PROTO'])}]",
                       "wr 0x100000 1", "wr 0x100000 2", f"out P2 [rd {hx(A['ERR_PROTO'])}] [rd {hx(A['LEVEL'])}]",
                       f'wr {hx(A["MODE"])} {mode_word(MODE_STREAM)}']
    total = depth - 1 + 7 + 3
    files["ovf.bin"] = u32bytes(np.arange(total, dtype=np.uint64) & np.uint64((1 << (PAR * info["params"]["IN_W"])) - 1))
    body += ["set t0 [now]", "send_file ovf.bin", "set t1 [now]",
             f"out OVF $t0 $t1 [rd {hx(A['ERR_OVF'])}] [rd {hx(A['LEVEL'])}]", f'wr {hx(A["CTRL"])} {CTRL_FLUSH}',
             f"set b0 [rd {hx(A['ERR_BADADDR'])}]", "set x1 [rd 0x700000]", f"wr {hx(A['ID'])} 1",
             f"wr {hx(SNAP_BASE)} 1", "set x2 [rd 0xF0]", f"out BAD $b0 [rd {hx(A['ERR_BADADDR'])}] $x1 $x2"]
    vp = rf["pattern"]
    k1 = int(vp["keys"][1])
    body += [f'wr {hx(A["MODE"])} {mode_word(MODE_PATTERN)}', f'wr {hx(A["KEY_LO"])} {hx(k1 & 0xFFFFFFFF)}',
             f'wr {hx(A["KEY_HI"])} {hx(k1 >> 32)}', f'wr {hx(A["FRAME_LIMIT"])} 0',
             f'wr {hx(A["CTRL"])} {CTRL_START | CTRL_CONT}', "after 20",
             f"set rr [rd {hx(REGION_BASE)}]", f'wr {hx(A["MODE"])} {mode_word(MODE_STREAM)}',
             f"out BUSY $rr [rd {hx(A['ERR_BUSYREAD'])}] [rd {hx(A['MODE'])}]", f'wr {hx(A["CTRL"])} {CTRL_STOP}',
             "after 300"]
    if info["replay_possible"]:
        src = "val" if "val" in rf else "export"
        z = rf[src]
        files["p0.bin"] = u32bytes(input_words(z["x"][0], mj["passes"], info["params"]["IN_W"]))
        k = info["params"]["K_CLS"]
        body += [f'wr {hx(A["MODE"])} {mode_word(MODE_REPLAY)}', "send_file p0.bin",
                 f'wr {hx(A["REPLAY_LEN"])} {info["words_per_frame"] - 8}', f'wr {hx(A["CTRL"])} {CTRL_START}',
                 "after 300", f"out UND [rd {hx(A['ERR_UNDERRUN'])}] [rd {hx(A['STATUS'])}]",
                 f'wr {hx(A["CTRL"])} {CTRL_RST_CORE}', "after 10",
                 f'wr {hx(A["MODE"])} {mode_word(MODE_REPLAY, gap=0.25, stall=0.25)}', "send_file p0.bin",
                 f'wr {hx(A["REPLAY_LEN"])} {info["words_per_frame"]}', f'wr {hx(A["CTRL"])} {CTRL_CLR}',
                 f"for {{set i 0}} {{$i < {n_inject}}} {{incr i}} {{",
                 f'  wr {hx(A["CTRL"])} {CTRL_START}', "  set ok [wait_done [expr {$i + 1}] 20000]",
                 f"  out INJ $i $ok [rdn {hx(A['LAST_CLS'])} 14] [rdn {hx(SNAP_BASE)} {2 * k}]", "}"]
    body += [f'out ERR [rdn {hx(A["ERR_PROTO"])} 5]']
    s = session(case, "faults", "\n".join(body), files, timeout=3600)
    r = s["res"]
    out = {"tag": tag, "session_seconds": s["seconds"], "rc": s["rc"], "checks": {}}
    ch = out["checks"]
    if "P1" not in r:
        out["error"] = "no results"
        return save(case, "faults", out)
    ch["high_word_without_low"] = int(r["P1"][0][0]) == 1
    ch["low_word_twice"] = int(r["P2"][0][0]) == 2 and int(r["P2"][0][1]) == 0
    t0, t1, ovf, lvl = (int(x) for x in r["OVF"][0])
    ch["overflow_watchdog"] = {"ok": ovf == 3 and lvl == depth - 1, "err_ovf": ovf, "level": lvl,
                               "seconds": (t1 - t0) / 1e6, "expected_drop_wait_s": 3 * (1 << 26) / 250e6}
    b0, b1, x1, x2 = (int(x) for x in r["BAD"][0])
    ch["unmapped_and_read_only"] = {"ok": b1 - b0 == 4 and x1 == BAD and x2 == BAD, "err_badaddr": b1 - b0}
    rr, eb, md = (int(x) for x in r["BUSY"][0])
    ch["busy_region_read_and_mode_write"] = {"ok": rr == BAD and eb == 1 and md & 3 == MODE_PATTERN,
                                             "err_busyread": eb, "mode_after": md & 3}
    if "UND" in r:
        und, st = (int(x) for x in r["UND"][0])
        ch["replay_underrun_detected"] = {"ok": und >= 1, "err_underrun": und}
        z = rf["val" if "val" in rf else "export"]
        ref = [int(x) for x in z["logits"][0]]
        inj = []
        for row in r.get("INJ", []):
            v = list(map(int, row))
            c = v[2:16]
            lg = logits_from(v[16:], info["params"]["K_CLS"])
            inj.append({"ok": v[1] == 1 and lg == ref and c[0] == int(z["cls"][0]), "cyc_frame": c[4], "starve": c[3]})
        ch["gap_stall_injection"] = {"ok": bool(inj) and all(x["ok"] for x in inj), "frames": len(inj),
                                     "cyc_frame": stats([x["cyc_frame"] for x in inj]),
                                     "starve": stats([x["starve"] for x in inj])}
    out["errors_end"] = [int(x) for x in r["ERR"][0]] if "ERR" in r else None
    out["pass"] = all((v if isinstance(v, bool) else v["ok"]) for v in ch.values())
    return save(case, "faults", out)


# ---------------------------------------------------------------- PATTERN single frames (diagnostic images)
def pattern(case, tag):
    info, mj = load_pack(case)
    vp = refs(case)["pattern"]
    k = info["params"]["K_CLS"]
    body = [f'wr {hx(A["CTRL"])} {CTRL_CLR}', f'wr {hx(A["MODE"])} {mode_word(MODE_PATTERN)}',
            f'wr {hx(A["FRAME_LIMIT"])} 0']
    for i, key in enumerate(int(x) for x in vp["keys"]):
        body += [f'wr {hx(A["KEY_LO"])} {hx(key & 0xFFFFFFFF)}', f'wr {hx(A["KEY_HI"])} {hx(key >> 32)}',
                 f'wr {hx(A["CTRL"])} {CTRL_START}', f"set ok [wait_done {i + 1} 60000]",
                 f"out PF {i} $ok [rdn {hx(A['LAST_CLS'])} 14] [rdn {hx(SNAP_BASE)} {2 * k}]"]
        if i == 1:
            body += [f"out REG3 [rdn {hx(REGION_BASE + 3 * REGION_STRIDE)} {2 * mj['region_words'][3]}]"]
    s = session(case, "pattern", "\n".join(body), {}, timeout=3600)
    r = s["res"]
    out = {"tag": tag, "session_seconds": s["seconds"], "rc": s["rc"], "frames": []}
    for row in r.get("PF", []):
        v = list(map(int, row))
        i, ok = v[0], v[1]
        c = v[2:16]
        lg = logits_from(v[16:], k)
        ref = [int(x) for x in vp["logits"][i]]
        out["frames"].append({"key": f"{int(vp['keys'][i]):016x}", "done": ok == 1, "logits_equal": lg == ref,
                              "cls_equal": c[0] == int(vp["cls"][i]), "crc_equal": c[1] == logit_crc(ref),
                              "cyc_frame": c[4], "run_cyc": c[2], "starve": c[3]})
    if "REG3" in r:
        v = list(map(int, r["REG3"][0]))
        got = [v[2 * i] | (v[2 * i + 1] << 32) for i in range(len(v) // 2)]
        passes = mj["passes"] if mj["stem_mode"] == "tile" else mj["passes"][:1]
        sel = passes[-2:] if len(passes) > 1 else passes
        bad = n = 0
        for p in sel:
            exp = [pack_lanes(w_, info["params"]["AW"]) for w_ in region_words(vp["stem"][1], p["window"])]
            g = got[p["s_base"]:p["s_base"] + len(exp)]
            bad += sum(a != b_ for a, b_ in zip(g, exp)) + abs(len(g) - len(exp))
            n += len(exp)
        out["stem_region_vs_int_forward"] = {"words": n, "mismatches": bad}
    out["pass"] = bool(out["frames"]) and all(f["done"] and f["logits_equal"] and f["cls_equal"] and f["crc_equal"]
                                              for f in out["frames"]) and \
        out.get("stem_region_vs_int_forward", {"mismatches": 0})["mismatches"] == 0
    return save(case, "pattern", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["program", "link", "replay", "e2e", "sweep", "sustain", "restart", "faults",
                                    "pattern", "rdiag", "rs_sweep", "rs_known"])
    ap.add_argument("--rev", default="legacy", choices=["legacy", "m4g", "m4g_r1"])
    ap.add_argument("--offsets", default="", help="rs_known: comma-separated harness offsets")
    ap.add_argument("--reps", type=int, default=50)
    ap.add_argument("--kind", default="reset", choices=["reset", "start", "none"])
    ap.add_argument("--source", default="PATTERN", choices=["PATTERN", "REPLAY"])
    ap.add_argument("--batch", type=int, default=20)
    ap.add_argument("--delay_ms", type=int, default=0)
    ap.add_argument("--case", required=True, choices=list(CASES))
    ap.add_argument("--tag", default="250MHz_s1")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--chunk", type=int, default=500)
    ap.add_argument("--seconds", type=float, default=30)
    a = ap.parse_args()
    if a.rev != "legacy":
        set_rev(a.rev)
    fn = {"program": lambda: program(a.case, a.tag), "link": lambda: link(a.case, a.tag),
          "replay": lambda: replay(a.case, a.tag), "e2e": lambda: e2e(a.case, a.tag, a.n),
          "sweep": lambda: sweep(a.case, a.tag, a.n, a.chunk), "sustain": lambda: sustain(a.case, a.tag, a.seconds),
          "restart": lambda: restart(a.case, a.tag, a.n), "faults": lambda: faults(a.case, a.tag),
          "pattern": lambda: pattern(a.case, a.tag),
          "rdiag": lambda: restart_diag(a.case, a.tag, a.kind, a.n, a.batch, a.source, base_ms=a.delay_ms),
          "rs_sweep": lambda: rs_sweep(a.case, a.tag, a.n),
          "rs_known": lambda: rs_known(a.case, a.tag, [int(x) for x in a.offsets.split(",") if x], a.reps)}[a.cmd]
    res = fn()
    short = {k: v for k, v in res.items() if not isinstance(v, (list, dict)) or k in ("clock", "checks", "loops")}
    print(json.dumps(short, default=str)[:3000])
