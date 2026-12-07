"""
cocotb test of an M4 pack (m4_tb.sv -> m4_pack.sv -> m4_top.sv) against flow.quant.int_forward (export vectors.npz).

Per image (frame): start_frame, then the host streams every pass's crop (raster order, NG words per pixel) with random
input gaps (probability GAP) while dbg_stall blocks the stem writer at random (probability STALL: backpressure through
the stream FIFO into the line buffer and in_ready). Nothing else is computed by the host. Checks after the frame, from
the RTL trace (m4_tb.sv):
  - stem words written into S: every pass's window of `<stem>.out`, at s_base + i (exact);
  - every core region write of every body layer of every tile: the layer's tile region of `<check>` (exact);
  - final-layer words seen by the head: the tiles' final regions of `stack3.out`;
  - logits (on-FPGA pool + fc) = fc.out, cls = argmax; ext_conflict = 0.
Restart: before image 0, a frame is started and aborted mid-way (after the core started its first tile, or after half
of the input if the core never starts before that); the aborted frame must leave no trace.
Writes report.json. Environment: M4_CFG (json with pack, export, n_images, gap, stall, seed, report, restart).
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
    """tensor [C, H, W], region (y0, y1, x0, x1) -> words (y, x, og)"""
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
    out = []
    for p in passes:
        y0, y1, x0, x1 = p["crop"]
        for y in range(y0, y1):
            for xx in range(x0, x1):
                for g in range(ng):
                    out.append(pack([x[g * PAR + l, y, xx] if g * PAR + l < c else 0 for l in range(PAR)], in_w))
    return out


async def drive(dut, words, gap, stall, rng, stop=None):
    i, idle = 0, 0
    while i < len(words):
        if stop is not None and stop["now"]:
            break
        v = rng.random() >= gap
        dut.in_valid.value = int(v)
        if v:
            dut.in_data.value = words[i]
        dut.dbg_stall.value = int(rng.random() < stall)
        await ReadOnly()
        rdy = int(dut.in_ready.value)
        await RisingEdge(dut.clk)
        i += int(v and rdy)
        idle = 0 if rdy else idle + 1
        if idle > 64:  # the stream waits for a buffer (core still busy): sleep until in_ready rises
            dut.in_valid.value = 0
            dut.dbg_stall.value = 0
            await RisingEdge(dut.in_ready)
            idle = 0
            if stop is not None and stop["now"]:
                break
    dut.in_valid.value = 0
    dut.dbg_stall.value = 0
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


@cocotb.test()
async def m4_frames(dut):
    cfg = json.loads(Path(os.environ["M4_CFG"]).read_text())
    mj = json.loads((Path(cfg["pack"]) / "m4.json").read_text())
    prm = mj["params"]
    aw, in_w = prm["AW"], prm["IN_W"]
    if cfg.get("pattern", "export") == "export":
        vec = np.load(Path(cfg["export"]) / "vectors.npz")
    else:  # extreme / random inputs: reference computed here with flow.quant.int_forward (exact integers)
        import torch
        from flow.quant import int_forward, load_export
        c, h, w = mj["input_shape"]
        top = (1 << in_w) - 1
        g = np.random.default_rng(cfg["seed"])
        nimg = cfg["n_images"]
        x = (np.full((nimg, c, h, w), top) if cfg["pattern"] == "allmax" else g.integers(0, top + 1, (nimg, c, h, w)))
        tr = {}
        int_forward(load_export(cfg["export"]), torch.from_numpy(x.astype(np.int64)), tr)
        vec = {k: v.numpy() for k, v in tr.items()}
        vec["input"] = x
    rng = random.Random(cfg["seed"])
    trace = Path(cfg["trace"])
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
           "gap": cfg["gap"], "stall": cfg["stall"], "images": []}
    if cfg.get("restart", True):
        x = vec["input"][0]
        words = input_words(x, mj["passes"], in_w)
        await start_frame()
        stop = {"now": False}
        drv = cocotb.start_soon(drive(dut, words, cfg["gap"], cfg["stall"], rng, stop))
        n = 0
        while int(dut.cyc_core.value) < 50 and n < len(words) * 4 and not drv.done():
            await ClockCycles(dut.clk, 16)
            n += 16
        stop["now"] = True
        if not drv.done():
            drv.cancel()  # an aborted frame's driver may sleep on in_ready: it must not wake up in the next frame
        await ClockCycles(dut.clk, 2)
        rep["restart"] = {"aborted_after_cycles": int(dut.cyc_frame.value), "core_cycles_at_abort": int(dut.cyc_core.value),
                          "input_words_at_abort": int(dut.in_words.value)}
        dut.in_valid.value = 0
    stem_key = mj["stem"] + ".out"
    for n in range(min(cfg["n_images"], len(vec["input"]))):
        x = vec["input"][n]
        words = input_words(x, mj["passes"], in_w)
        await start_frame()
        drv = cocotb.start_soon(drive(dut, words, cfg["gap"], cfg["stall"], rng))
        limit_ns = 4 * 40 * (mj["body_mac_cycles"] + mj["stream_mac_cycles"] + 4 * len(words) + 100000)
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
        # stem words per pass
        stem_ref = vec[stem_key][n]
        sm = 0
        for p, got in zip(mj["passes"], tp):
            exp = region_words(stem_ref, p["window"], aw)
            sm += sum(1 for i, (a, d) in enumerate(got) if i >= len(exp) or a != p["s_base"] + i or d != exp[i])
            sm += abs(len(got) - len(exp))
        sm += abs(len(tp) - len(mj["passes"]))
        # every body layer of every tile
        lm, lw = 0, 0
        for ti, (t, got) in enumerate(zip(mj["tiles"], tt)):
            for j, (chk, mode) in enumerate(zip(mj["body_checks"], mj["body_modes"])):
                if mode == "conv_s" or chk is None:
                    continue
                g = got.get(j, [])
                region = tuple(mj["tile_layer_regions"][ti][j])
                exp = region_words(vec[chk][n], region, aw)
                lw += len(exp)
                lm += sum(1 for i, (_, _, d) in enumerate(g) if i >= len(exp) or d != exp[i]) + abs(len(g) - len(exp))
        lm += abs(len(tt) - mj["n_tiles"])
        fin_exp = [w for t in mj["tiles"] for w in region_words(vec["stack3.out"][n], t["final_clipped"], aw)]
        fm = sum(1 for a, b in zip(tfin, fin_exp) if a != b) + abs(len(tfin) - len(fin_exp))
        ref = [int(v) for v in vec["fc.out"][n]]
        lgm = sum(1 for a, b in zip(logits, ref) if a != b)
        cls_ok = cls == int(np.argmax(vec["fc.out"][n]))
        r = {"n": n, **cnt, "input_words_sent": sent, "stem_mismatches": sm, "layer_words_checked": lw,
             "layer_mismatches": lm, "final_mismatches": fm, "logit_mismatches": lgm, "cls": cls, "cls_ok": cls_ok,
             "ext_conflict": conflict, "stale_ext_writes_before_first_pass": pre}
        rep["images"].append(r)
        dut._log.info(json.dumps(r))
    rep["pass"] = all(r["stem_mismatches"] == 0 and r["layer_mismatches"] == 0 and r["final_mismatches"] == 0
                      and r["logit_mismatches"] == 0 and r["cls_ok"] and r["ext_conflict"] == 0 for r in rep["images"])
    Path(cfg["report"]).write_text(json.dumps(rep, indent=1))
    assert rep["pass"], rep
