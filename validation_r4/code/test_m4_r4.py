"""
R4 cocotb test of an M4 pack (copy of 03_RTL/m4g_r1/test_m4.py with a protocol-compliant source model).

Checks (unchanged from test_m4.py): stem words written into S for every pass, every core region write of every body
layer of every tile, final-layer words, logits and class against flow.quant.int_forward (export vectors.npz).

Source model (new): the host is a producer with an unbounded FIFO. Word n of the frame's stream (the concatenation of
all pass crops, raster order, NG words per pixel) becomes available at cycle t_n after start_frame; the FIFO head is
offered with in_valid = 1 and held, unchanged, until accepted (valid / data are stable under backpressure). Arrival
patterns (cfg["arrival"]):
  periodic  : t_n = floor(n / rho)                  (the cycle model's assumption)
  bernoulli : one word per cycle with probability rho, independent (seeded)
  bursty    : two-state on / off source; on-runs geometric with mean burst (1 word per cycle), off-runs geometric with
              mean burst * (1 - rho) / rho (seeded)
  clustered : the words of pass k all become available at floor(W_k / rho) - 1, W_k = words of passes 0..k
              (mean rate rho, maximal clustering at pass granularity; protocol-compliant)
Output backpressure (cfg["stall"], dbg_stall on the stem writer): none | bernoulli(p) | bursty(p, mean run burst).
Metrics per image: RTL counters, accepted words, source FIFO maximum occupancy, starved / back-pressured cycles,
asserted stall cycles, pass and tile intervals from the event log, buffer-ownership violations.
Environment: M4_CFG (json).
"""
import json
import math
import os
import random
from pathlib import Path

import cocotb
import numpy as np
from cocotb.clock import Clock
from cocotb.triggers import ClockCycles, First, ReadOnly, RisingEdge, Timer

PAR = 8


def pack(vals, bits):
    w = 0
    for i, v in enumerate(vals):
        w |= (int(v) & ((1 << bits) - 1)) << (i * bits)
    return w


def region_words(t, r, aw):
    c = t.shape[0]
    g = math.ceil(c / PAR)
    out = []
    for y in range(r[0], r[1]):
        for x in range(r[2], r[3]):
            for og in range(g):
                out.append(pack([t[og * PAR + l, y, x] if og * PAR + l < c else 0 for l in range(PAR)], aw))
    return out


def input_words(x, passes, in_w):
    c = x.shape[0]
    ng = math.ceil(c / PAR)
    out, sizes = [], []
    for p in passes:
        y0, y1, x0, x1 = p["crop"]
        n0 = len(out)
        for y in range(y0, y1):
            for xx in range(x0, x1):
                for g in range(ng):
                    out.append(pack([x[g * PAR + l, y, xx] if g * PAR + l < c else 0 for l in range(PAR)], in_w))
        sizes.append(len(out) - n0)
    return out, sizes


def arrivals(n, sizes, a):
    kind, rho = a["kind"], float(a.get("rho", 1.0))
    rng = np.random.default_rng(a.get("seed", 0))
    if kind == "periodic":
        return np.floor(np.arange(n) / rho).astype(np.int64)
    if kind == "bernoulli":
        return np.cumsum(rng.geometric(rho, size=n)).astype(np.int64) - 1
    if kind == "bursty":
        b_on = float(a.get("burst", 64))
        b_off = b_on * (1 - rho) / rho
        t, out, c = [], 0, 0
        on = True
        while out < n:
            if on:
                L = int(rng.geometric(1.0 / b_on))
                k = min(L, n - out)
                t.extend(range(c, c + k))
                out += k
                c += L
            else:
                c += int(rng.geometric(1.0 / (b_off + 1.0))) - 1 if b_off > 0 else 0
            on = not on
        return np.array(t, dtype=np.int64)
    if kind == "clustered":
        t = np.empty(n, dtype=np.int64)
        w = 0
        for s in sizes:
            t[w:w + s] = max(0, math.floor((w + s) / rho) - 1)
            w += s
        return t
    raise ValueError(kind)


class Stall:
    def __init__(self, s):
        self.kind = s.get("kind", "none")
        self.p = float(s.get("p", 0.0))
        self.rng = random.Random(s.get("seed", 0))
        self.burst = float(s.get("burst", 32))
        self.left, self.on = 0, False

    def next(self):
        if self.kind == "none":
            return 0
        if self.kind == "bernoulli":
            return int(self.rng.random() < self.p)
        while self.left == 0:  # bursty: alternate stall-on runs (mean burst) and free runs (mean burst (1-p)/p)
            self.on = not self.on
            mean = self.burst if self.on else self.burst * (1 - self.p) / self.p
            self.left = 0 if mean <= 0 else max(1, int(round(self.rng.expovariate(1.0 / mean))))
        self.left -= 1
        return int(self.on)


async def drive(dut, words, t, stall, m, stop=None):
    """offer FIFO head when available; hold valid/data until accepted. m: metrics dict (filled)."""
    n = len(words)
    i, c, idle = 0, 0, 0
    produced = 0
    m.update(max_queue=0, starved=0, backpressured=0, stall_cycles=0, sleeps=0)
    while i < n:
        if stop is not None and stop["now"]:
            break
        while produced < n and t[produced] <= c:
            produced += 1
        m["max_queue"] = max(m["max_queue"], produced - i)
        v = produced > i
        dut.in_valid.value = int(v)
        if v:
            dut.in_data.value = words[i]
        s = stall.next()
        dut.dbg_stall.value = s
        m["stall_cycles"] += s
        await ReadOnly()
        rdy = int(dut.in_ready.value)
        await RisingEdge(dut.clk)
        c += 1
        if v and rdy:
            i += 1
        elif v:
            m["backpressured"] += 1
        else:
            m["starved"] += 1
        idle = 0 if (rdy or not v) else idle + 1
        if idle > 64 and stall.kind == "none":
            # the stream waits for the core: valid / data stay asserted (held word), sleep until in_ready rises and
            # resynchronise the source clock with the frame counter (arrivals keep their absolute times)
            dut.dbg_stall.value = 0
            await RisingEdge(dut.in_ready)
            c2 = int(dut.cyc_frame.value)
            m["backpressured"] += max(0, c2 - c)
            c = max(c, c2)
            m["sleeps"] += 1
            idle = 0
    dut.in_valid.value = 0
    dut.dbg_stall.value = 0
    m["accepted"] = i
    return i


def parse_trace(path):
    lines = Path(path).read_text().split("\n")
    k = max(i for i, s in enumerate(lines) if s == "F")
    passes, tiles, fin, pre = [], [], [], 0
    for s in lines[k + 1:]:
        if not s:
            continue
        f = s.split()
        if f[0] == "P":
            passes.append([])
        elif f[0] == "T":
            tiles.append({})
        elif f[0] == "E":
            if passes:
                passes[-1].append((int(f[1]), int(f[2], 16)))
            else:
                pre += 1
        elif f[0] == "W":
            if tiles:
                tiles[-1].setdefault(int(f[1]), []).append((int(f[2]), int(f[3]), int(f[4], 16)))
        elif f[0] == "N":
            fin.append(int(f[1], 16))
    return passes, tiles, fin, pre


def parse_evlog(path):
    lines = [s.split() for s in Path(path).read_text().split("\n") if s]
    k = max(i for i, f in enumerate(lines) if f[0] == "F")
    ev = {"PS": [], "PD": [], "TS": [], "TD": [], "V": [], "D": []}
    for f in lines[k + 1:]:
        if f[0] in ev:
            ev[f[0]].append(int(f[1]))
    return ev


@cocotb.test()
async def m4_frames(dut):
    cfg = json.loads(Path(os.environ["M4_CFG"]).read_text())
    mj = json.loads((Path(cfg["pack"]) / "m4.json").read_text())
    prm = mj["params"]
    aw, in_w = prm["AW"], prm["IN_W"]
    vec = np.load(Path(cfg.get("vectors") or (Path(cfg["export"]) / "vectors.npz")))
    trace, evlog = Path(cfg["trace"]), Path(cfg["evlog"])
    cocotb.start_soon(Clock(dut.clk, 4, unit="ns").start())
    for s in ("rst_n", "start_frame", "in_valid", "in_data", "dbg_stall", "logit_idx", "host_rreg", "host_raddr"):
        getattr(dut, s).value = 0
    await ClockCycles(dut.clk, 3)
    dut.rst_n.value = 1
    await RisingEdge(dut.clk)

    async def start_frame():
        dut.start_frame.value = 1
        await RisingEdge(dut.clk)
        dut.start_frame.value = 0

    rep = {"export": mj["export"], "stem_mode": mj["stem_mode"], "tf": mj["tf"], "n_tiles": mj["n_tiles"],
           "buffers": mj.get("buffers", 2), "arrival": cfg["arrival"], "stall": cfg["stall"], "images": []}
    if cfg.get("restart", False):
        x = vec["input"][0]
        words, sizes = input_words(x, mj["passes"], in_w)
        await start_frame()
        stop, mtr = {"now": False}, {}
        drv = cocotb.start_soon(drive(dut, words, arrivals(len(words), sizes, {"kind": "periodic", "rho": 1.0}),
                                      Stall({}), mtr, stop))
        nn = 0
        while int(dut.cyc_core.value) < 50 and nn < len(words) * 4 and not drv.done():
            await ClockCycles(dut.clk, 16)
            nn += 16
        stop["now"] = True
        if not drv.done():
            drv.cancel()
        await ClockCycles(dut.clk, 2)
        rep["restart"] = {"aborted_after_cycles": int(dut.cyc_frame.value), "core_cycles_at_abort": int(dut.cyc_core.value)}
        dut.in_valid.value = 0
    stem_key = mj["stem"] + ".out"
    for n in range(min(cfg["n_images"], len(vec["input"]))):
        x = vec["input"][n]
        words, sizes = input_words(x, mj["passes"], in_w)
        t = arrivals(len(words), sizes, {**cfg["arrival"], "seed": cfg["arrival"].get("seed", 0) + 1000 * n})
        stall = Stall({**cfg["stall"], "seed": cfg["stall"].get("seed", 0) + 1000 * n})
        mtr = {}
        await start_frame()
        drv = cocotb.start_soon(drive(dut, words, t, stall, mtr))
        limit_ns = 4 * 40 * (mj["body_mac_cycles"] + mj["stream_mac_cycles"] + int(t[-1]) + 4 * len(words) + 100000)
        hit = await First(RisingEdge(dut.done), Timer(limit_ns, unit="ns"))
        assert hit is not None and int(dut.done.value) == 1, f"frame {n}: no done within {limit_ns} ns (watchdog)"
        await ReadOnly()
        cnt = {k: int(getattr(dut, k).value) for k in ("cyc_frame", "cyc_stream", "cyc_core", "cyc_overlap",
                                                       "cyc_core_wait", "cyc_stream_wait", "cyc_fc", "in_words",
                                                       "in_stall", "stem_words")}
        cls = int(dut.cls.value)
        conflict = int(dut.ext_conflict.value)
        await RisingEdge(dut.clk)
        sent = await drv
        logits = []
        for k in range(prm["K_CLS"]):
            dut.logit_idx.value = k
            await RisingEdge(dut.clk)
            await RisingEdge(dut.clk)
            await ReadOnly()
            logits.append(dut.logit_data.value.to_signed())
            await RisingEdge(dut.clk)
        await ClockCycles(dut.clk, 2)
        tp, tt, tfin, pre = parse_trace(trace)
        ev = parse_evlog(evlog)
        stem_ref = vec[stem_key][n]
        sm = 0
        for p, got in zip(mj["passes"], tp):
            exp = region_words(stem_ref, p["window"], aw)
            sm += sum(1 for i, (a, d) in enumerate(got) if i >= len(exp) or a != p["s_base"] + i or d != exp[i])
            sm += abs(len(got) - len(exp))
        sm += abs(len(tp) - len(mj["passes"]))
        lm, lw = 0, 0
        for ti, (tl, got) in enumerate(zip(mj["tiles"], tt)):
            for j, (chk, mode) in enumerate(zip(mj["body_checks"], mj["body_modes"])):
                if mode == "conv_s" or chk is None:
                    continue
                g = got.get(j, [])
                region = tuple(mj["tile_layer_regions"][ti][j])
                exp = region_words(vec[chk][n], region, aw)
                lw += len(exp)
                lm += sum(1 for i, (_, _, d) in enumerate(g) if i >= len(exp) or d != exp[i]) + abs(len(g) - len(exp))
        lm += abs(len(tt) - mj["n_tiles"])
        fin_exp = [w for tl in mj["tiles"] for w in region_words(vec["stack3.out"][n], tl["final_clipped"], aw)]
        fm = sum(1 for a, b in zip(tfin, fin_exp) if a != b) + abs(len(tfin) - len(fin_exp))
        ref = [int(v) for v in vec["fc.out"][n]]
        lgm = sum(1 for a, b in zip(logits, ref) if a != b)
        cls_ok = cls == int(np.argmax(vec["fc.out"][n]))
        last_arrival = int(t[-1])
        r = {"n": n, **cnt, "input_words_sent": sent, "words_offered": len(words), "last_arrival_cycle": last_arrival,
             "offered_rate": len(words) / (last_arrival + 1), "accepted_rate": sent / max(1, cnt["cyc_frame"]),
             **{f"src_{k}": v for k, v in mtr.items()},
             "pass_start": ev["PS"], "pass_done": ev["PD"], "tile_start": ev["TS"], "tile_done": ev["TD"],
             "buffer_violations": len(ev["V"]), "stem_mismatches": sm, "layer_words_checked": lw,
             "layer_mismatches": lm, "final_mismatches": fm, "logit_mismatches": lgm, "cls": cls, "cls_ok": cls_ok,
             "ext_conflict": conflict, "stale_ext_writes_before_first_pass": pre}
        rep["images"].append(r)
        dut._log.info(json.dumps({k: r[k] for k in ("n", "cyc_frame", "stem_mismatches", "layer_mismatches",
                                                    "logit_mismatches", "buffer_violations", "src_max_queue")}))
    rep["pass"] = all(r["stem_mismatches"] == 0 and r["layer_mismatches"] == 0 and r["final_mismatches"] == 0
                      and r["logit_mismatches"] == 0 and r["cls_ok"] and r["ext_conflict"] == 0
                      and r["buffer_violations"] == 0 for r in rep["images"])
    Path(cfg["report"]).write_text(json.dumps(rep, indent=1))
    assert rep["pass"], {k: v for k, v in rep.items() if k != "images"}
