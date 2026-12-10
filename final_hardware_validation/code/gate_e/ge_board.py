"""
Gate E board session of one arm (volatile JTAG configuration only; no flash, no electrical measurement).

The experiments of the earlier m4g_r1 campaign are reused unchanged from bv_board.py (program, link, replay, sustain,
rs_sweep, restart, faults, pattern). New experiments spread the checks over the EIGHT permitted reference inputs (the
export's validation vectors; repeated executions of the same eight inputs are NOT independent classification samples):
  full8     REPLAY, 8 inputs x 128 frames, COMPLETE logits + class + CRC read back after every frame, and every frame's
            on-chip counters (frames started from idle)                                        -> 1,024 full-logit frames
  e2e8      STREAM, host -> JTAG -> FPGA -> host, 128 frames cycling over the 8 inputs, complete logits; host time
            (perf counter) per phase = host / JTAG transfer latency, reported separately from compute latency
  sustain8  REPLAY CONT, 8 inputs x 1,280 back-to-back frames (2 chunks of 640, FRAME_LIMIT); every frame's ring entry
            {frame, class, conflict, CRC, cycles} checked on the host against the input's reference, on-chip
            LOOP_MISMATCH, harness timebase over each chunk                                    -> 10,240 sustained frames
  rs8       hardware-timed (harness RS) restarts, 8 inputs x 16 offsets spread over the frame (golden-ratio step),
            complete logits of every restarted frame and its post-restart cycle count       -> 128 controlled restarts
  inject8   REPLAY with input-gap and stem-stall injection (4 settings), 8 inputs x 4 settings x 4 frames, complete
            logits                                                                              -> 128 injected frames
Stop rule: if an experiment reports a correctness failure (logits, class, CRC, loop mismatch, error counters, wrong
bitstream identity), the session of this arm stops after that experiment; its evidence is kept (exit code 1).
A cycle count that differs from the RTL value is a RESULT and does not stop the session.

  v3x py 20_Final_Hardware_Validation/gate_e/scripts/ge_board.py suite --case eurosat_cf1_E
  v3x py .../ge_board.py <experiment> --case ... [--tag r1_250MHz_s1]
-> results_r1/board/<case>/<experiment>.json, board/r1/<case>/<experiment>/ (Tcl, data, console log, res.txt)
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bv_board as B  # noqa: E402
from bv_board import A, hx, logits_from, refs, u32bytes  # noqa: E402
from bv_common import (CTRL_CLR, CTRL_CONT, CTRL_REF_CLR, CTRL_START, MODE_REPLAY, MODE_STREAM, RING_BASE,  # noqa
                       SNAP_BASE, BV, input_words, load_pack, logit_crc, mode_word)

B.set_rev("m4g_r1")
PART = B.PART
CTR = ["last_cls", "last_crc", "run_cyc", "starve", "cyc_frame", "cyc_stream", "cyc_core", "cyc_overlap",
       "cyc_core_wait", "cyc_stream_wait", "cyc_fc", "in_words", "in_stall", "stem_words"]


def tag_of():
    d = json.loads((BV / "results_r1/CLOCK_DECISION.json").read_text())
    assert d.get("common_clock_mhz"), "no common clock signed off; board session not allowed"
    return d["tag"]


def ref_val(case):
    z = refs(case)["val"]
    assert len(z["x"]) == 8, "the reference file must hold exactly the 8 permitted inputs"
    return z


def frames_files(case, z, mj, info):
    files = {}
    for i in range(len(z["x"])):
        files[f"p{i}.bin"] = u32bytes(input_words(z["x"][i], mj["passes"], info["params"]["IN_W"]))
    return files


def ctr_dict(vals):
    return dict(zip(CTR, (int(v) for v in vals)))


# ---------------------------------------------------------------- full8: complete logits of 8 x 128 REPLAY frames
def full8(case, tag, reps=128):
    info, mj = load_pack(case)
    z = ref_val(case)
    k = info["params"]["K_CLS"]
    files = frames_files(case, z, mj, info)
    body = [f'wr {hx(A["CTRL"])} {CTRL_CLR}', f'wr {hx(A["FRAME_LIMIT"])} 0']
    for i in range(len(z["x"])):
        body += [f'wr {hx(A["MODE"])} {mode_word(MODE_REPLAY)}', f"send_file p{i}.bin",
                 f'wr {hx(A["REPLAY_LEN"])} {info["words_per_frame"]}', f"set n0 [rd {hx(A['FRAMES_DONE'])}]",
                 f"for {{set r 0}} {{$r < {reps}}} {{incr r}} {{",
                 f'  wr {hx(A["CTRL"])} {CTRL_START}', "  set ok [wait_done [expr {$n0 + $r + 1}] 20000]",
                 f"  out F {i} $r $ok [rdn {hx(A['LAST_CLS'])} 14] [rdn {hx(SNAP_BASE)} {2 * k}]", "}"]
    body += [f'out ERR [rdn {hx(A["ERR_PROTO"])} 5]', f"out CONF [rd {hx(A['LAST_CONFLICT'])}]"]
    s = B.session(case, "full8", "\n".join(body), files, timeout=7200)
    r = s["res"]
    rows = []
    for row in r.get("F", []):
        v = list(map(int, row))
        i, rep, ok = v[:3]
        c = ctr_dict(v[3:17])
        lg = logits_from(v[17:], k)
        ref = [int(x) for x in z["logits"][i]]
        rows.append({"input": i, "rep": rep, "done": ok == 1, "logits_equal": lg == ref,
                     "cls_equal": c["last_cls"] == int(z["cls"][i]), "crc_equal": c["last_crc"] == logit_crc(ref), **c})
    bad = [x for x in rows if not (x["done"] and x["logits_equal"] and x["cls_equal"] and x["crc_equal"])]
    cyc = sorted({x["cyc_frame"] for x in rows})
    per_in = {str(i): {"frames": sum(1 for x in rows if x["input"] == i),
                       "exact": sum(1 for x in rows if x["input"] == i and x not in bad),
                       "cyc_frame_values": sorted({x["cyc_frame"] for x in rows if x["input"] == i})}
              for i in range(len(z["x"]))}
    out = {"tag": tag, "source": "REPLAY, 8 permitted validation inputs", "session_seconds": s["seconds"], "rc": s["rc"],
           "reps_per_input": reps, "distinct_inputs": len(z["x"]), "frames": len(rows), "full_logit_mismatches": len(bad),
           "mismatch_list": bad[:50], "cyc_frame_values": cyc, "per_input": per_in,
           "counters_first_frame": {kk: rows[0][kk] for kk in CTR[2:]} if rows else None,
           "errors_end": [int(x) for x in r["ERR"][0]] if "ERR" in r else None,
           "last_conflict": int(r["CONF"][0][0]) if "CONF" in r else None}
    out["pass"] = bool(rows) and len(rows) == reps * len(z["x"]) and not bad and out["errors_end"] == [0] * 5
    return B.save(case, "full8", out)


# ---------------------------------------------------------------- e2e8: STREAM host / JTAG end-to-end
def e2e8(case, tag, n=128):
    info, mj = load_pack(case)
    z = ref_val(case)
    k = info["params"]["K_CLS"]
    in_w = info["params"]["IN_W"]
    nin = len(z["x"])
    files, prep = {}, []
    nparts = None
    for i in range(nin):
        t0 = time.perf_counter()
        b = u32bytes(input_words(z["x"][i], mj["passes"], in_w))
        prep.append(time.perf_counter() - t0)
        for j, o in enumerate(range(0, len(b), PART)):
            files[f"f{i}_{j}.bin"] = b[o:o + PART]
        nparts = -(-len(b) // PART)
        frame_bytes = len(b)
    body = [f'wr {hx(A["CTRL"])} {CTRL_CLR}', f'wr {hx(A["MODE"])} {mode_word(MODE_STREAM)}',
            f"for {{set n 0}} {{$n < {n}}} {{incr n}} {{", f"  set i [expr {{$n % {nin}}}]",
            "  set t0 [now]", f'  wr {hx(A["CTRL"])} {CTRL_START}', "  set t1 [now]",
            f"  for {{set j 0}} {{$j < {nparts}}} {{incr j}} {{ send_file f${{i}}_$j.bin }}",
            "  set t2 [now]", "  set ok [wait_done [expr {$n + 1}] 60000]", "  set t3 [now]",
            f"  set lg [rdn {hx(SNAP_BASE)} {2 * k}]", f"  set c [rdn {hx(A['LAST_CLS'])} 14]", "  set t4 [now]",
            "  out E $n $i $ok $t0 $t1 $t2 $t3 $t4 {*}$c {*}$lg", "}",
            f'out ERR [rdn {hx(A["ERR_PROTO"])} 5]']
    s = B.session(case, "e2e8", "\n".join(body), files)
    r = s["res"]
    rows = []
    for row in r.get("E", []):
        v = list(map(int, row))
        nn, i, ok, t0, t1, t2, t3, t4 = v[:8]
        c = ctr_dict(v[8:22])
        lg = logits_from(v[22:], k)
        ref = [int(x) for x in z["logits"][i]]
        rows.append({"n": nn, "input": i, "done": ok == 1,
                     "exact": lg == ref and c["last_cls"] == int(z["cls"][i]) and c["last_crc"] == logit_crc(ref),
                     "start_us": t1 - t0, "input_write_us": t2 - t1, "wait_done_us": t3 - t2, "result_read_us": t4 - t3,
                     "end_to_end_us": t4 - t0, "run_cyc": c["run_cyc"], "starve": c["starve"], "cyc_frame": c["cyc_frame"]})
    out = {"tag": tag, "source": "STREAM, 8 permitted validation inputs cycled", "n": n, "distinct_inputs": nin,
           "session_seconds": s["seconds"], "rc": s["rc"], "bytes_per_frame_link": frame_bytes,
           "words_per_frame": info["words_per_frame"], "frames": len(rows),
           "all_exact": bool(rows) and all(x["done"] and x["exact"] for x in rows),
           "mismatching": [x for x in rows if not (x["done"] and x["exact"])][:50],
           "host_pack_us": B.stats([1e6 * p for p in prep]), "start_cmd_us": B.stats([x["start_us"] for x in rows]),
           "input_write_us": B.stats([x["input_write_us"] for x in rows]),
           "wait_done_us": B.stats([x["wait_done_us"] for x in rows]),
           "result_read_us": B.stats([x["result_read_us"] for x in rows]),
           "end_to_end_us": B.stats([x["end_to_end_us"] for x in rows]),
           "input_write_MBps": B.stats([frame_bytes / x["input_write_us"] for x in rows]),
           "fpga_run_cycles_stream_mode": B.stats([x["run_cyc"] for x in rows]),
           "fpga_starve_cycles_stream_mode": B.stats([x["starve"] for x in rows]),
           "note": "STREAM mode: the FPGA waits for JTAG input words, so its run cycles include starvation; host / JTAG "
                   "time is NOT accelerator compute latency",
           "errors_end": [int(x) for x in r["ERR"][0]] if "ERR" in r else None}
    out["pass"] = out["all_exact"] and len(rows) == n and out["errors_end"] == [0] * 5
    return B.save(case, "e2e8", out)


# ---------------------------------------------------------------- sustain8: 8 x 1,280 back-to-back frames, per-frame check
def sustain8(case, tag, per_input=1280, chunk=640):
    info, mj = load_pack(case)
    z = ref_val(case)
    files = frames_files(case, z, mj, info)
    nch = per_input // chunk
    body = []
    for i in range(len(z["x"])):
        body += [f'wr {hx(A["FRAME_LIMIT"])} 0', f'wr {hx(A["CTRL"])} {CTRL_CLR}',
                 f'wr {hx(A["MODE"])} {mode_word(MODE_REPLAY)}', f"send_file p{i}.bin",
                 f'wr {hx(A["REPLAY_LEN"])} {info["words_per_frame"]}']
        for c in range(nch):
            lim = (c + 1) * chunk
            ctrl = (CTRL_REF_CLR | CTRL_START | CTRL_CONT) if c == 0 else (CTRL_START | CTRL_CONT)
            body += [f'wr {hx(A["FRAME_LIMIT"])} {lim}', "set h0 [now]; set c0 [tb]",
                     f'wr {hx(A["CTRL"])} {ctrl}', f"set ok [wait_done {lim} 600000]", "set c1 [tb]; set h1 [now]",
                     f"read_file ring_{i}_{c}.bin {hx(RING_BASE)} 16384",
                     f"out S {i} {c} $ok $h0 $h1 $c0 $c1 [rdn {hx(A['FRAMES_STARTED'])} 4] [rd {hx(A['REF_CRC'])}] "
                     f"[rd {hx(A['REF_CLS'])}] [rdn {hx(A['ERR_PROTO'])} 5] [rd {hx(A['LAST_CONFLICT'])}]"]
    body += [f'wr {hx(A["FRAME_LIMIT"])} 0']
    s = B.session(case, "sustain8", "\n".join(body), files, timeout=7200)
    r = s["res"]
    chunks, bad, cyc_all, conflicts, checked = [], [], {}, 0, 0
    for row in r.get("S", []):
        v = list(map(int, row))
        i, c, ok, h0, h1, c0, c1, fs, fd, rs, lm, rcrc, rcls = v[:13]
        errs, lastconf = v[13:18], v[18]
        ref = [int(x) for x in z["logits"][i]]
        crc_ref, cls_ref = logit_crc(ref), int(z["cls"][i])
        ring = np.frombuffer((Path(s["dir"]) / f"ring_{i}_{c}.bin").read_bytes(), "<u4").reshape(-1, 4)
        f_lo, f_hi = c * chunk, (c + 1) * chunk
        for f in range(f_lo, f_hi):
            e = ring[f % 1024]
            checked += 1
            conf = int(e[1]) >> 8 & 1
            conflicts += conf
            cyc_all[int(e[3])] = cyc_all.get(int(e[3]), 0) + 1
            if int(e[0]) != f or int(e[2]) != crc_ref or int(e[1]) & 0xFF != cls_ref or conf:
                bad.append({"input": i, "frame": f, "ring_frame": int(e[0]), "cls": int(e[1]) & 0xFF,
                            "crc": f"{int(e[2]):08x}", "conflict": conf, "cyc": int(e[3])})
        f_meas = None
        chunks.append({"input": i, "chunk": c, "done": ok == 1, "frames_done": fd, "frames_started": fs, "restarts": rs,
                       "loop_mismatch": lm, "ref_crc_equal": rcrc == crc_ref, "ref_cls_equal": rcls == cls_ref,
                       "errors": errs, "last_conflict": lastconf, "fpga_cycles_chunk": c1 - c0,
                       "host_us_chunk": h1 - h0, "frames_in_chunk": chunk,
                       "fpga_cycles_per_frame_incl_start_and_capture": (c1 - c0) / chunk})
    cpf = [x["fpga_cycles_per_frame_incl_start_and_capture"] for x in chunks]
    out = {"tag": tag, "source": "REPLAY CONT, 8 permitted validation inputs", "per_input": per_input, "chunk": chunk,
           "distinct_inputs": len(z["x"]), "session_seconds": s["seconds"], "rc": s["rc"], "frames_checked": checked,
           "frame_mismatches": len(bad), "mismatch_list": bad[:50], "conflict_bits": conflicts,
           "per_frame_cyc_frame_hist": dict(sorted(cyc_all.items())[:20]), "n_distinct_cyc_frame": len(cyc_all),
           "chunks": chunks, "sustained_fpga_cycles_per_frame": B.stats(cpf),
           "note": "chunk timebase is read by the host before START and after the last frame (polling latency included): "
                   "an upper bound on the sustained per-frame time"}
    out["pass"] = (checked == per_input * len(z["x"]) and not bad and conflicts == 0
                   and all(x["done"] and x["loop_mismatch"] == 0 and x["ref_crc_equal"] and x["ref_cls_equal"]
                           and x["errors"] == [0] * 5 for x in chunks))
    return B.save(case, "sustain8", out)


# ---------------------------------------------------------------- rs8: full-logit hardware-timed restarts, 8 inputs
def rs8(case, tag, per_input=16):
    info, mj = load_pack(case)
    z = ref_val(case)
    k = info["params"]["K_CLS"]
    files = frames_files(case, z, mj, info)
    body = ["proc gcd {a b} { while {$b} { set t $b; set b [expr {$a % $b}]; set a $t }; return $a }"]
    for i in range(len(z["x"])):
        body += [f'wr {hx(A["RS_CTRL"])} 0', f'wr {hx(A["FRAME_LIMIT"])} 0', f'wr {hx(A["CTRL"])} {CTRL_CLR}',
                 f'wr {hx(A["MODE"])} {mode_word(MODE_REPLAY)}', f"send_file p{i}.bin",
                 f'wr {hx(A["REPLAY_LEN"])} {info["words_per_frame"]}',
                 f'wr {hx(A["CTRL"])} {CTRL_START}', "wait_done 1 600000",
                 f"set rng [rd {hx(A['RUN_CYC'])}]", "set step [expr {int($rng * 0.6180339887) | 1}]",
                 "while {[gcd $step $rng] != 1} { incr step 2 }", f"out CFG {i} $rng $step",
                 f"for {{set q 0}} {{$q < {per_input}}} {{incr q}} {{",
                 f"  set off [expr {{2 + (($q * {len(z['x'])} + {i}) * $step) % $rng}}]",
                 f"  wr {hx(A['RS_BASE'])} $off", f"  wr {hx(A['RS_STEP'])} 0", f"  wr {hx(A['RS_RANGE'])} 1",
                 f"  wr {hx(A['RS_CTRL'])} 1",
                 f"  set b0 [rd {hx(A['RS_BUSY'])}]; set n0 [rd {hx(A['FRAMES_DONE'])}]",
                 f'  wr {hx(A["CTRL"])} {CTRL_START}', "  set ok [wait_done [expr {$n0 + 1}] 600000]",
                 f"  out K {i} $q $off $ok [expr {{[rd {hx(A['RS_BUSY'])}] - $b0}}] [rd {hx(A['RS_LAST_M4CYC'])}] "
                 f"[rdn {hx(A['LAST_CLS'])} 14] [rdn {hx(SNAP_BASE)} {2 * k}]",
                 f"  wr {hx(A['RS_CTRL'])} 0", "}"]
    body += [f'out ERR [rdn {hx(A["ERR_PROTO"])} 5]']
    s = B.session(case, "rs8", "\n".join(body), files, timeout=7200)
    r = s["res"]
    rows = []
    for row in r.get("K", []):
        v = list(map(int, row))
        i, q, off, ok, intr, m4cyc = v[:6]
        c = ctr_dict(v[6:20])
        lg = logits_from(v[20:], k)
        ref = [int(x) for x in z["logits"][i]]
        rows.append({"input": i, "q": q, "offset": off, "done": ok == 1, "interrupted": intr == 1,
                     "m4_cyc_at_restart": m4cyc, "logits_equal": lg == ref, "cls_equal": c["last_cls"] == int(z["cls"][i]),
                     "crc_equal": c["last_crc"] == logit_crc(ref), "post_restart_cyc_frame": c["cyc_frame"],
                     "post_restart_cyc_core_wait": c["cyc_core_wait"]})
    bad = [x for x in rows if not (x["done"] and x["logits_equal"] and x["cls_equal"] and x["crc_equal"])]
    pc = [x["post_restart_cyc_frame"] for x in rows]
    out = {"tag": tag, "source": "REPLAY, 8 permitted validation inputs, harness-timed restarts", "per_input": per_input,
           "distinct_inputs": len(z["x"]), "session_seconds": s["seconds"], "rc": s["rc"], "events": len(rows),
           "interrupted": sum(x["interrupted"] for x in rows), "full_logit_mismatches": len(bad), "mismatch_list": bad[:50],
           "cfg": [list(map(int, x)) for x in r.get("CFG", [])],
           "offset_range_fraction": B.stats([x["offset"] / max(1, int(r["CFG"][0][1])) for x in rows]) if r.get("CFG") else None,
           "post_restart_cyc_frame": B.stats(pc), "post_restart_cyc_frame_max": max(pc) if pc else None,
           "rows": rows, "errors_end": [int(x) for x in r["ERR"][0]] if "ERR" in r else None}
    out["pass"] = len(rows) == per_input * len(z["x"]) and not bad and out["errors_end"] == [0] * 5
    return B.save(case, "rs8", out)


# ---------------------------------------------------------------- inject8: gap / stall injection on the 8 inputs
SETTINGS = [(0.25, 0.0), (0.0, 0.25), (0.25, 0.25), (0.5, 0.5)]


def inject8(case, tag, reps=4):
    info, mj = load_pack(case)
    z = ref_val(case)
    k = info["params"]["K_CLS"]
    files = frames_files(case, z, mj, info)
    body = [f'wr {hx(A["CTRL"])} {CTRL_CLR}', f'wr {hx(A["FRAME_LIMIT"])} 0']
    for i in range(len(z["x"])):
        for si, (g, st) in enumerate(SETTINGS):
            body += [f'wr {hx(A["MODE"])} {mode_word(MODE_REPLAY, gap=g, stall=st)}', f"send_file p{i}.bin",
                     f'wr {hx(A["REPLAY_LEN"])} {info["words_per_frame"]}',
                     f"for {{set r 0}} {{$r < {reps}}} {{incr r}} {{",
                     f"  set n0 [rd {hx(A['FRAMES_DONE'])}]", f'  wr {hx(A["CTRL"])} {CTRL_START}',
                     "  set ok [wait_done [expr {$n0 + 1}] 60000]",
                     f"  out J {i} {si} $r $ok [rdn {hx(A['LAST_CLS'])} 14] [rdn {hx(SNAP_BASE)} {2 * k}]", "}"]
    body += [f'wr {hx(A["MODE"])} {mode_word(MODE_REPLAY)}', f'out ERR [rdn {hx(A["ERR_PROTO"])} 5]']
    s = B.session(case, "inject8", "\n".join(body), files, timeout=7200)
    r = s["res"]
    rows = []
    for row in r.get("J", []):
        v = list(map(int, row))
        i, si, rep, ok = v[:4]
        c = ctr_dict(v[4:18])
        lg = logits_from(v[18:], k)
        ref = [int(x) for x in z["logits"][i]]
        rows.append({"input": i, "gap": SETTINGS[si][0], "stall": SETTINGS[si][1], "rep": rep, "done": ok == 1,
                     "exact": lg == ref and c["last_cls"] == int(z["cls"][i]) and c["last_crc"] == logit_crc(ref),
                     "cyc_frame": c["cyc_frame"], "starve": c["starve"], "in_stall": c["in_stall"]})
    bad = [x for x in rows if not (x["done"] and x["exact"])]
    per_set = {f"gap{g}_stall{st}": {"frames": sum(1 for x in rows if (x["gap"], x["stall"]) == (g, st)),
                                     "exact": sum(1 for x in rows if (x["gap"], x["stall"]) == (g, st) and x["done"] and x["exact"]),
                                     "cyc_frame": B.stats([x["cyc_frame"] for x in rows if (x["gap"], x["stall"]) == (g, st)])}
               for g, st in SETTINGS}
    out = {"tag": tag, "source": "REPLAY with gap / stall injection, 8 permitted validation inputs", "reps": reps,
           "distinct_inputs": len(z["x"]), "session_seconds": s["seconds"], "rc": s["rc"], "frames": len(rows),
           "full_logit_mismatches": len(bad), "mismatch_list": bad[:50], "per_setting": per_set,
           "errors_end": [int(x) for x in r["ERR"][0]] if "ERR" in r else None,
           "note": "injected gaps / stalls lengthen the frame; these cycle counts are not idle-start line-rate values"}
    out["pass"] = len(rows) == reps * len(SETTINGS) * len(z["x"]) and not bad and out["errors_end"] == [0] * 5
    return B.save(case, "inject8", out)


# ---------------------------------------------------------------- region S read-back restricted to written words
def region_mask(case):
    mj = json.loads((BV / "packs" / case / "m4.json").read_text())
    cog = math.ceil(mj["stem_shape"][0] / 8)
    n = mj["region_words"][3]
    written = np.zeros(n, bool)
    for p in mj["passes"]:
        y0, y1, x0, x1 = p["window"]
        kk = (y1 - y0) * (x1 - x0) * cog
        written[p["s_base"]:p["s_base"] + kk] = True
    v = np.frombuffer((BV / "board/r1" / case / "replay" / "reg3.bin").read_bytes(), "<u4").astype(np.uint64)
    board = v[0::2] | (v[1::2] << np.uint64(32))
    sim = np.load(BV / "sim" / (case + "_m4g_r1") / "dump.npz")["val0_region3"].astype(np.uint64)
    diff = board != sim
    out = {"case": case, "s_words": int(n), "written_in_frame": int(written.sum()), "never_written": int((~written).sum()),
           "differ_total": int(diff.sum()), "differ_in_written": int((diff & written).sum()),
           "differ_in_never_written": int((diff & ~written).sum()),
           "rule": "as 11_Board_Validation/scripts/bv_region_mask_r1.py: words a frame never writes keep earlier content"}
    (B.RES / case / "region3_mask_check.json").write_text(json.dumps(out, indent=1))
    return out


def replay_pass(case, rj):
    """the REPLAY experiment's correctness with region S judged on the words the frame writes"""
    m = region_mask(case)
    regs = rj.get("regions", {})
    ok_regs = all(v.get("equal_rtl_sim", True) for kk, v in regs.items() if str(kk) != "3")
    r3 = regs.get("3", regs.get(3, {}))
    ok3 = m["differ_in_written"] == 0 and r3.get("stem_vs_int_forward", {"mismatches": 0})["mismatches"] == 0
    return bool(rj.get("all_done") and rj.get("cls_crc_equal_all") and all(x["equal"] for x in rj.get("full_logits_checked", []))
                and rj.get("patches_all_exact") and ok_regs and ok3 and rj.get("errors_end") == [0] * 5), m


# ---------------------------------------------------------------- the arm's suite
def log(case, msg):
    p = BV / "results_r1/logs" / f"suite_{case}.log"
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a") as f:
        f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {msg}\n")
    print(msg, flush=True)


def suite(case, tag):
    steps = [
        ("program", lambda: B.program(case, tag), lambda o: o.get("rc") == 0),
        ("link", lambda: B.link(case, tag), lambda o: o.get("id_ok") and o.get("build_id_ok") and o.get("scratch_ok")
         and o.get("errors_at_start") == [0] * 5),
        ("replay", lambda: B.replay(case, tag), None),
        ("full8", lambda: full8(case, tag), lambda o: o["pass"]),
        ("e2e8", lambda: e2e8(case, tag), lambda o: o["pass"]),
        ("sustain8", lambda: sustain8(case, tag), lambda o: o["pass"]),
        ("sustain", lambda: B.sustain(case, tag, 30), lambda o: o["pass"]),
        ("rs8", lambda: rs8(case, tag), lambda o: o["pass"]),
        ("rs_sweep", lambda: B.rs_sweep(case, tag, 10000), lambda o: o["pass"]),
        ("restart", lambda: B.restart(case, tag, 200), lambda o: o["pass"]),
        ("inject8", lambda: inject8(case, tag), lambda o: o["pass"]),
        ("faults", lambda: B.faults(case, tag), lambda o: o["pass"]),
        ("pattern", lambda: B.pattern(case, tag), lambda o: o["pass"]),
    ]
    summary = {"case": case, "tag": tag, "start_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "steps": []}
    rc = 0
    for name, fn, ok in steps:
        t0 = time.time()
        try:
            o = fn()
        except Exception as e:  # noqa: BLE001
            log(case, f"{name}: EXCEPTION {e!r}")
            summary["steps"].append({"step": name, "exception": repr(e)[:500], "seconds": round(time.time() - t0, 1)})
            rc = 1
            break
        if name == "replay":
            good, m = replay_pass(case, o)
            o["pass_region3_masked"] = good
            o["region3_mask_check"] = m
            B.save(case, "replay", {k: v for k, v in o.items() if k not in ("case", "experiment", "rev", "utc")})
        else:
            good = bool(ok(o))
        summary["steps"].append({"step": name, "pass": good, "seconds": round(time.time() - t0, 1)})
        log(case, f"{name}: {'PASS' if good else 'FAIL'} ({time.time() - t0:.0f} s)")
        if not good:
            log(case, f"STOP: {name} reported a failure; the session of {case} stops here, evidence kept")
            rc = 1
            break
    summary["end_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    summary["completed"] = rc == 0
    (B.RES / case / "suite_summary.json").write_text(json.dumps(summary, indent=1))
    return rc


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["suite", "full8", "e2e8", "sustain8", "rs8", "inject8", "region_mask"])
    ap.add_argument("--case", required=True)
    ap.add_argument("--tag", default=None)
    a = ap.parse_args()
    tag = a.tag or (tag_of() if a.cmd != "region_mask" else None)
    if a.cmd == "suite":
        sys.exit(suite(a.case, tag))
    fn = {"full8": full8, "e2e8": e2e8, "sustain8": sustain8, "rs8": rs8, "inject8": inject8}.get(a.cmd)
    res = region_mask(a.case) if a.cmd == "region_mask" else fn(a.case, tag)
    print(json.dumps({k: v for k, v in res.items() if not isinstance(v, (list, dict))}, default=str)[:3000])
