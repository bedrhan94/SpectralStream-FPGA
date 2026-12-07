"""
cocotb test of the board harness with one frozen m4g pack (rtl/bv_sim_top.sv = bv_harness + m4_pack), driven only
through the Avalon-MM agent port, i.e. with the same operations the board host performs over JTAG.

Checks (each recorded with its numbers in report.json; the run passes only if all pass):
  link          ID, SCRATCH, geometry CSRs, BUILD_ID
  stream        STREAM frames (val / export vectors): complete logits, class, on-chip CRC == reference; stem tensor
                read back from region S == int_forward stem output; regions 0..2 dumped (RTL expectation for the board)
  auto_stream   CONT + FRAME_LIMIT: several frames written back to back, ring entries (class, CRC) == reference
  replay        REPLAY frame at line rate: logits / CRC, cycles (== clean RTL run where recorded), IBUF read-back;
                repeated STARTs identical; CONT loop: LOOP_MISMATCH = 0
  inject        REPLAY with random input gaps and stem-writer stalls (dbg_stall): identical results, more cycles
  pattern       PATTERN frames (on-chip diagnostic image) == int_forward of the mirrored image; cycles == REPLAY
  restart       START during the stream and during the core: the restarted frame is exact; RESTARTS counted
  reset         RESET_CORE during a frame, then an exact frame
  malformed     high word without low word, low word twice, IBUF overflow (watchdog drop), unmapped / read-only
                accesses, region read while busy, MODE write while busy (ignored), REPLAY underrun detection
Environment: BV_CFG (json: case, tests, n_stream, report, dump).
"""
import json
import os
import sys
from pathlib import Path

import cocotb
import numpy as np
from cocotb.clock import Clock
from cocotb.triggers import ReadOnly, RisingEdge, Timer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bv_common import (BAD, CSR, CTR_NAMES, CTRL_CLR, CTRL_CONT, CTRL_FLUSH, CTRL_REF_CLR, CTRL_RST_CORE,  # noqa
                       CTRL_START, CTRL_STOP, DATA_BASE, HARNESS_ID, IBUF_BASE, MODE_PATTERN, MODE_REPLAY,
                       MODE_STREAM, PAR, REGION_BASE, REGION_STRIDE, RING_BASE, SNAP_BASE, input_words, load_pack,
                       logit_crc, mode_word, pack_dir, pack_lanes, region_words, words_to_u32)

CLK_NS = 4


class Bus:
    """Avalon-MM host: every call starts right after a rising edge"""

    def __init__(self, dut):
        self.dut = dut

    async def write(self, addr, data):
        await self.write_burst(addr, [data])

    async def write_burst(self, addr0, values, stride=4):
        d = self.dut
        i = 0
        while i < len(values):
            d.avs_address.value = addr0 + stride * i
            d.avs_writedata.value = int(values[i]) & 0xFFFFFFFF
            d.avs_write.value = 1
            await ReadOnly()
            wr = int(d.avs_waitrequest.value)
            await RisingEdge(d.clk)
            if not wr:
                i += 1
        d.avs_write.value = 0

    async def read_burst(self, addrs):
        d = self.dut
        out, i = [], 0
        while len(out) < len(addrs):
            if i < len(addrs):
                d.avs_read.value = 1
                d.avs_address.value = addrs[i]
                i += 1
            else:
                d.avs_read.value = 0
            await ReadOnly()
            if int(d.avs_readdatavalid.value):
                out.append(int(d.avs_readdata.value))
            await RisingEdge(d.clk)
        d.avs_read.value = 0
        return out

    async def read(self, addr):
        return (await self.read_burst([addr]))[0]

    async def idle(self, cycles):
        await Timer(cycles * CLK_NS, unit="ns")
        await RisingEdge(self.dut.clk)


class Host:
    def __init__(self, dut, info, mj):
        self.bus = Bus(dut)
        self.info, self.mj = info, mj
        self.k = info["params"]["K_CLS"]
        self.in_w = info["params"]["IN_W"]
        self.aw = info["params"]["AW"]

    async def csr(self, name):
        return await self.bus.read(4 * CSR[name])

    async def csrs(self, names):
        v = await self.bus.read_burst([4 * CSR[n] for n in names])
        return dict(zip(names, v))

    async def set(self, name, v):
        await self.bus.write(4 * CSR[name], v)

    async def ctrl(self, bits):
        await self.set("CTRL", bits)

    async def send(self, words):
        u = words_to_u32(words)
        for c in range(0, len(u), 0x40000):  # the data window is 1 MiB: restart its address per chunk
            await self.bus.write_burst(DATA_BASE, u[c:c + 0x40000])

    async def wait_done(self, n, budget_cycles, poll=4000):
        spent = 0
        while spent <= budget_cycles:
            if await self.csr("FRAMES_DONE") >= n:
                return True
            await self.bus.idle(poll)
            spent += poll
        return False

    async def logits(self):
        v = await self.bus.read_burst([SNAP_BASE + 4 * j for j in range(2 * self.k)])
        out = []
        for i in range(self.k):
            x = v[2 * i] | (v[2 * i + 1] << 32)
            out.append(x - (1 << 64) if x >> 63 else x)
        return out

    async def result(self):
        r = await self.csrs(["LAST_CLS", "LAST_CRC", "RUN_CYC", "STARVE_CYC", "LAST_CONFLICT"] +
                            [n.upper() for n in CTR_NAMES])
        r["logits"] = await self.logits()
        return r

    async def ring(self, n):
        v = await self.bus.read_burst([RING_BASE + 4 * j for j in range(4 * n)])
        return [{"frame": v[4 * i], "cls": v[4 * i + 1] & 0xFF, "conflict": (v[4 * i + 1] >> 8) & 1,
                 "crc": v[4 * i + 2], "cyc_frame": v[4 * i + 3]} for i in range(n)]

    async def region(self, r, n):
        v = await self.bus.read_burst([REGION_BASE + REGION_STRIDE * r + 4 * j for j in range(2 * n)])
        return [v[2 * i] | (v[2 * i + 1] << 32) for i in range(n)]


@cocotb.test()
async def bv(dut):
    cfg = json.loads(Path(os.environ["BV_CFG"]).read_text())
    case = cfg["case"]
    info, mj = load_pack(case)
    d = pack_dir(case)
    tests = set(cfg["tests"])
    vv = np.load(d / ("vectors_val.npz" if (d / "vectors_val.npz").exists() else "vectors_export.npz"))
    vp = np.load(d / "vectors_pattern.npz")
    words_n = info["words_per_frame"]
    cyc_ref = (info.get("rtl_cycles_clean") or [None])[0]
    checks, dump = [], {}

    def check(name, ok, **detail):
        checks.append({"name": name, "ok": bool(ok), **detail})
        dut._log.info(f"{'PASS' if ok else 'FAIL'} {name} {json.dumps(detail, default=str)[:400]}")

    cocotb.start_soon(Clock(dut.clk, CLK_NS, unit="ns").start())
    for s in ("avs_address", "avs_read", "avs_write", "avs_writedata"):
        getattr(dut, s).value = 0
    dut.rst.value = 1
    for _ in range(4):
        await RisingEdge(dut.clk)
    dut.rst.value = 0
    for _ in range(30):
        await RisingEdge(dut.clk)
    h = Host(dut, info, mj)
    budget = 3 * (cyc_ref or 4 * (mj["body_mac_cycles"] + mj["stream_mac_cycles"])) + 20 * words_n + 200000

    def expect(i, src):
        z = vv if src == "val" else vp
        return [int(v) for v in z["logits"][i]], int(z["cls"][i])

    def compare(name, r, i, src, **extra):
        lg, cl = expect(i, src)
        ok = r["logits"] == lg and r["LAST_CLS"] == cl and r["LAST_CRC"] == logit_crc(lg) and r["LAST_CONFLICT"] == 0
        check(name, ok, image=i, src=src, cls=r["LAST_CLS"], ref_cls=cl, crc=f"{r['LAST_CRC']:08x}",
              logit_mismatches=sum(a != b for a, b in zip(r["logits"], lg)), cyc_frame=r["CYC_FRAME"],
              run_cyc=r["RUN_CYC"], starve=r["STARVE_CYC"], in_words=r["IN_WORDS"], **extra)
        return ok

    async def stem_check(name, i, src):
        z = vv if src == "val" else vp
        if i >= len(z["stem"]):
            return
        st = z["stem"][i]
        passes = mj["passes"] if mj["stem_mode"] == "tile" else mj["passes"][:1]
        sel = passes[-2:] if len(passes) > 1 else passes
        bad, n = 0, 0
        for p in sel:
            exp = [pack_lanes(w, h.aw) for w in region_words(st, p["window"])]
            got = (await h.region(3, p["s_base"] + len(exp)))[p["s_base"]:]
            bad += sum(a != b for a, b in zip(got, exp))
            n += len(exp)
        check(name, bad == 0 and n > 0, words=n, mismatches=bad, passes=len(sel))

    async def run_frame(start_bits=CTRL_START, words=None, n_before=None):
        n0 = await h.csr("FRAMES_DONE") if n_before is None else n_before
        await h.ctrl(start_bits)
        if words is not None:
            await h.send(words)
        ok = await h.wait_done(n0 + 1, budget)
        return ok, await h.result()

    # ------------------------------------------------------------ link
    r = await h.csrs(["ID", "BUILD_ID", "WORDS_PER_FRAME", "GEOM0", "GEOM1", "GEOM2", "GEOM3", "IBUF_DEPTH"])
    await h.set("SCRATCH", 0x5A5AA5A5)
    sc = await h.csr("SCRATCH")
    geo_ok = (r["GEOM0"] >> 24 == info["params"]["K_CLS"] and r["GEOM2"] & 0xFFFF == info["params"]["NG"]
              and r["IBUF_DEPTH"] == info["ibuf_words"] and r["WORDS_PER_FRAME"] == words_n)
    check("link", r["ID"] == HARNESS_ID and sc == 0x5A5AA5A5 and r["BUILD_ID"] == info["build_id"] and geo_ok,
          id=f"{r['ID']:08x}", scratch=f"{sc:08x}", build_id=r["BUILD_ID"])

    val_src = "val"
    n_stream = min(cfg.get("n_stream", 2), len(vv["x"]))
    # ------------------------------------------------------------ STREAM
    if "stream" in tests:
        await h.set("MODE", mode_word(MODE_STREAM))
        for i in range(n_stream):
            w = input_words(vv["x"][i], mj["passes"], h.in_w)
            ok, r = await run_frame(CTRL_START, w)
            compare(f"stream_frame{i}", r, i, val_src, done=ok)
            if i == 0:
                await stem_check("stream_stem_region", 0, val_src)
                for reg in range(3):
                    n = mj["region_words"][reg]
                    if n:
                        dump[f"val0_region{reg}"] = np.array(await h.region(reg, n), dtype=np.uint64)
                dump["val0_region3"] = np.array(await h.region(3, mj["region_words"][3]), dtype=np.uint64)
    if "auto_stream" in tests and n_stream >= 2:
        n = min(3, len(vv["x"]))
        await h.ctrl(CTRL_CLR)
        await h.set("FRAME_LIMIT", n)
        await h.set("MODE", mode_word(MODE_STREAM))
        await h.ctrl(CTRL_START | CTRL_CONT)
        await h.send(np.concatenate([input_words(vv["x"][i], mj["passes"], h.in_w) for i in range(n)]))
        done = await h.wait_done(n, budget * n)
        ring = await h.ring(n)
        st = await h.csrs(["FRAMES_DONE", "FRAMES_STARTED", "STATUS", "LEVEL"])
        refs = [expect(i, val_src) for i in range(n)]
        ok = done and all(e["cls"] == c and e["crc"] == logit_crc(lg) and e["frame"] == i
                          for i, (e, (lg, c)) in enumerate(zip(ring, refs)))
        check("auto_stream", ok and st["FRAMES_DONE"] == n and st["FRAMES_STARTED"] == n and st["LEVEL"] == 0,
              ring=ring, **st)
        await h.set("FRAME_LIMIT", 0)
        await h.ctrl(CTRL_STOP)
    # ------------------------------------------------------------ REPLAY
    w0 = input_words(vv["x"][0], mj["passes"], h.in_w)
    replay_cycles = None
    pattern_cycles = None  # PATTERN frame cycles (the frame length when there is no REPLAY / clean RTL figure)
    if "replay" in tests and info["replay_possible"]:
        await h.set("MODE", mode_word(MODE_REPLAY))
        await h.send(w0)
        rb = await h.bus.read_burst([IBUF_BASE + 4 * j for j in range(16)])
        exp_rb = [int(v) for v in words_to_u32(w0[:8])]
        check("replay_ibuf_readback", rb == exp_rb and await h.csr("WPTR") == words_n, wptr=await h.csr("WPTR"))
        await h.set("REPLAY_LEN", words_n)
        cyc = []
        for rep in range(3):
            ok, r = await run_frame()
            compare(f"replay_frame{rep}", r, 0, val_src, done=ok, cyc_ref_clean=cyc_ref)
            cyc.append(r["CYC_FRAME"])
        replay_cycles = cyc[0]
        check("replay_cycles_repeatable", len(set(cyc)) == 1, cycles=cyc, rtl_clean=cyc_ref,
              equal_rtl_clean=cyc_ref == cyc[0] if cyc_ref else None)
        await h.ctrl(CTRL_CLR)
        await h.set("FRAME_LIMIT", 5)
        await h.ctrl(CTRL_REF_CLR | CTRL_START | CTRL_CONT)
        done = await h.wait_done(5, budget * 5)
        st = await h.csrs(["FRAMES_DONE", "LOOP_MISMATCH", "REF_CRC", "RESTARTS"])
        lg, _ = expect(0, val_src)
        check("replay_loop", done and st["FRAMES_DONE"] == 5 and st["LOOP_MISMATCH"] == 0
              and st["REF_CRC"] == logit_crc(lg), **st)
        await h.set("FRAME_LIMIT", 0)
    # ------------------------------------------------------------ gap / stall injection (REPLAY)
    if "inject" in tests and info["replay_possible"]:
        await h.set("MODE", mode_word(MODE_REPLAY, gap=0.25, stall=0.25))
        await h.send(w0)
        await h.set("REPLAY_LEN", words_n)
        ok, r = await run_frame()
        compare("inject_gap_stall", r, 0, val_src, done=ok, cycles_vs_replay=(r["CYC_FRAME"], replay_cycles),
                more_cycles=replay_cycles is None or r["CYC_FRAME"] > replay_cycles)
    # ------------------------------------------------------------ PATTERN
    if "pattern" in tests:
        nk = cfg.get("n_keys", len(vp["keys"]))
        await h.set("MODE", mode_word(MODE_PATTERN))
        pcyc = []
        for i in range(nk):
            key = int(vp["keys"][i])
            await h.set("KEY_LO", key & 0xFFFFFFFF)
            await h.set("KEY_HI", key >> 32)
            ok, r = await run_frame()
            compare(f"pattern_key{i}", r, i, "pattern", done=ok)
            pcyc.append(r["CYC_FRAME"])
            if i == 1:
                await stem_check("pattern_stem_region", 1, "pattern")
            if i == 1 and cfg.get("dump_regions", True):
                dump["pat1_region3"] = np.array(await h.region(3, mj["region_words"][3]), dtype=np.uint64)
                for reg in range(3):
                    if mj["region_words"][reg]:
                        dump[f"pat1_region{reg}"] = np.array(await h.region(reg, mj["region_words"][reg]), dtype=np.uint64)
        check("pattern_cycles_data_independent", len(set(pcyc)) == 1 and (replay_cycles is None or pcyc[0] == replay_cycles),
              pattern=pcyc, replay=replay_cycles, rtl_clean=cyc_ref)
        dump["cycles_pattern"] = np.array(pcyc)
        pattern_cycles = pcyc[0]
    # ------------------------------------------------------------ restart (abort by a new START)
    if "restart" in tests:
        use_replay = info["replay_possible"]
        src, idx = ("val", 0) if use_replay else ("pattern", 1)
        if use_replay:
            await h.set("MODE", mode_word(MODE_REPLAY))
            await h.send(w0)
            await h.set("REPLAY_LEN", words_n)
        else:
            key = int(vp["keys"][1])
            await h.set("MODE", mode_word(MODE_PATTERN))
            await h.set("KEY_LO", key & 0xFFFFFFFF)
            await h.set("KEY_HI", key >> 32)
        full = replay_cycles or cyc_ref or (await h.csr("CYC_FRAME"))
        for label, frac in (("restart_mid_stream", 0.3), ("restart_mid_core", 0.85)):
            await h.ctrl(CTRL_CLR)
            await h.ctrl(CTRL_START)
            await h.bus.idle(max(50, int(frac * full)))
            await h.ctrl(CTRL_START)  # restart while the frame runs
            ok = await h.wait_done(1, budget)
            r = await h.result()
            rs = await h.csrs(["RESTARTS", "FRAMES_STARTED", "FRAMES_DONE"])
            compare(label, r, idx, src, done=ok, restarts=rs["RESTARTS"], aborted_after=int(frac * full),
                    same_cycles=r["CYC_FRAME"] == full)
            if rs["RESTARTS"] != 1 or rs["FRAMES_DONE"] != 1:
                check(label + "_counters", False, **rs)
    # ------------------------------------------------------------ reset during a frame
    if "reset" in tests:
        n0 = await h.csr("CNT_RESET_CORE")
        await h.ctrl(CTRL_START)
        await h.bus.idle(max(50, int(0.5 * (replay_cycles or cyc_ref or 10000))))
        await h.ctrl(CTRL_RST_CORE)
        await h.bus.idle(40)
        st = await h.csrs(["STATUS", "CNT_RESET_CORE"])
        if info["replay_possible"] and "replay" in tests:
            await h.set("MODE", mode_word(MODE_REPLAY))  # the reset flushed IBUF: reload
            await h.send(w0)
            await h.set("REPLAY_LEN", words_n)
            src, idx = "val", 0
        else:
            src, idx = "pattern", 1
        ok, r = await run_frame()
        compare("reset_then_frame", r, idx, src, done=ok, resets=st["CNT_RESET_CORE"] - n0,
                idle_after_reset=(st["STATUS"] >> 4) & 1 == 0)
    # ------------------------------------------------------------ restarts / resets at arbitrary times in a CONT loop
    if "loop_restart" in tests:
        import random
        rng = random.Random(11)
        key = int(vp["keys"][2])
        await h.set("MODE", mode_word(MODE_PATTERN))
        await h.set("KEY_LO", key & 0xFFFFFFFF)
        await h.set("KEY_HI", key >> 32)
        await h.set("FRAME_LIMIT", 0)
        await h.ctrl(CTRL_CLR)
        await h.ctrl(CTRL_REF_CLR | CTRL_START | CTRL_CONT)
        full = replay_cycles or cyc_ref or pattern_cycles or 200000
        await h.bus.idle(int(1.1 * full))
        n_start = n_reset = 0
        for it in range(cfg.get("n_loop_events", 8)):
            await h.bus.idle(rng.randrange(20, full))
            if it % 4 == 3:
                await h.ctrl(CTRL_RST_CORE)
                await h.bus.idle(40)
                await h.ctrl(CTRL_START | CTRL_CONT)
                n_reset += 1
            else:
                await h.ctrl(CTRL_START)
                n_start += 1
        await h.bus.idle(int(1.5 * full))
        await h.ctrl(CTRL_STOP)
        await h.bus.idle(int(1.2 * full))
        st = await h.csrs(["FRAMES_DONE", "FRAMES_STARTED", "LOOP_MISMATCH", "RESTARTS", "REF_CRC", "STATUS"])
        lg, _ = expect(2, "pattern")
        check("loop_restart_reset", st["LOOP_MISMATCH"] == 0 and st["REF_CRC"] == logit_crc(lg)
              and st["FRAMES_DONE"] >= 2 and st["RESTARTS"] >= 1 and (st["STATUS"] >> 4) & 1 == 0,
              host_starts=n_start, host_resets=n_reset, **st)
    # ------------------------------------------------------------ restart-offset scan (diagnosis)
    if "restart_scan" in tests:
        src = cfg.get("scan_source", "PATTERN")
        if src == "PATTERN":
            key = int(vp["keys"][2])
            await h.set("MODE", mode_word(MODE_PATTERN))
            await h.set("KEY_LO", key & 0xFFFFFFFF)
            await h.set("KEY_HI", key >> 32)
            lg, cl = expect(2, "pattern")
        else:
            await h.set("MODE", mode_word(MODE_REPLAY))
            await h.send(w0)
            await h.set("REPLAY_LEN", words_n)
            lg, cl = expect(0, val_src)
        await h.set("FRAME_LIMIT", 0)
        crc_ref = logit_crc(lg)
        scan = []
        for off in cfg["scan_offsets"]:
            await h.ctrl(CTRL_CLR)
            await h.ctrl(CTRL_START)
            if off > 0:
                await h.bus.idle(off)
            await h.ctrl(CTRL_START)
            ok = await h.wait_done(1, budget)
            r = await h.csrs(["LAST_CLS", "LAST_CRC", "CYC_FRAME", "RESTARTS", "FRAMES_DONE", "FRAMES_STARTED"])
            # a START after the first frame finished is a new frame (FRAMES_DONE may then be 2)
            e = {"offset": off, "done": ok, "crc_ok": r["LAST_CRC"] == crc_ref, "cls_ok": r["LAST_CLS"] == cl, **r}
            scan.append(e)
            if not e["crc_ok"]:
                dut._log.info(f"SCAN MISMATCH {json.dumps(e)}")
                if cfg.get("scan_dump") and src == "PATTERN" and mj["stem_mode"] == "full":
                    exp = [pack_lanes(w, h.aw) for w in region_words(vp["stem"][2], mj["passes"][0]["window"])]
                    got = await h.region(3, len(exp))
                    diff = [(i, f"{g:012x}", f"{x:012x}") for i, (g, x) in enumerate(zip(got, exp)) if g != x]
                    e["stem_diff"] = {"n": len(diff), "first": diff[:12]}
                    dut._log.info(f"SCAN STEMDIFF {json.dumps(e['stem_diff'])}")
            await h.bus.idle(int(1.2 * (replay_cycles or cyc_ref or pattern_cycles or 200000)))  # let any frame finish
        bad = [e for e in scan if not (e["done"] and e["crc_ok"] and e["cls_ok"])]
        check("restart_scan", not bad, n=len(scan), bad=bad[:40])
    # ------------------------------------------------------------ hardware-timed restarts (harness v2 RS)
    if "rs" in tests:
        full_c = replay_cycles or cyc_ref or pattern_cycles or 200000
        sets = cfg.get("rs_sets") or [[2, 7919 % full_c or 1, full_c, 40]]
        if info["replay_possible"]:
            await h.set("MODE", mode_word(MODE_REPLAY))
            await h.send(w0)
            await h.set("REPLAY_LEN", words_n)
            lg, cl = expect(0, val_src)
        else:
            key = int(vp["keys"][2])
            await h.set("MODE", mode_word(MODE_PATTERN))
            await h.set("KEY_LO", key & 0xFFFFFFFF)
            await h.set("KEY_HI", key >> 32)
            lg, cl = expect(2, "pattern")
        crc_ref = logit_crc(lg)
        for si, (base, step, rng_, n_ev) in enumerate(sets):
            await h.set("RS_CTRL", 0)
            await h.set("FRAME_LIMIT", 0)
            await h.ctrl(CTRL_CLR)
            await h.ctrl(CTRL_REF_CLR | CTRL_START)
            await h.wait_done(1, budget)
            await h.set("RS_BASE", base)
            await h.set("RS_STEP", step)
            await h.set("RS_RANGE", rng_)
            await h.set("RS_CTRL", 1)
            await h.set("FRAME_LIMIT", 1 + n_ev)
            await h.ctrl(CTRL_START | CTRL_CONT)
            done = await h.wait_done(1 + n_ev, budget * (n_ev + 2))
            st = await h.csrs(["FRAMES_DONE", "LOOP_MISMATCH", "REF_CRC", "RS_COUNT", "RS_MISSED", "RS_BUSY", "RS_IDLE",
                               "RESTARTS"])
            ring = await h.ring(min(1 + n_ev, 1024))
            offs = [base + (k * step) % rng_ for k in range(n_ev)]
            bad = [{"event": k, "offset": offs[k], "crc": f"{e['crc']:08x}", "cyc_frame": e["cyc_frame"]}
                   for k, e in enumerate(ring[1:1 + n_ev]) if e["crc"] != crc_ref or e["cls"] != cl]
            cyc = sorted({e["cyc_frame"] for e in ring[1:1 + n_ev]})
            await h.set("RS_CTRL", 0)
            await h.set("FRAME_LIMIT", 0)
            check(f"rs_set{si}", done and st["LOOP_MISMATCH"] == 0 and st["REF_CRC"] == crc_ref and not bad,
                  base=base, step=step, range=rng_, events=n_ev, bad=bad[:40], n_bad=len(bad),
                  cyc_frame_values=cyc[:8], n_cyc_values=len(cyc), **st)
    # ------------------------------------------------------------ malformed transactions
    if "malformed" in tests:
        await h.ctrl(CTRL_CLR)
        await h.set("MODE", mode_word(MODE_STREAM))
        await h.bus.write(DATA_BASE + 4, 0x11111111)               # high word without a low word
        e1 = await h.csr("ERR_PROTO")
        await h.bus.write_burst(DATA_BASE, [1, 2], stride=0)        # low word twice
        e2 = await h.csr("ERR_PROTO")
        check("malformed_phase", e1 == 1 and e2 == 2 and await h.csr("LEVEL") == 0, err_proto=[e1, e2])
        await h.set("MODE", mode_word(MODE_STREAM))                 # MODE write flushes
        # no frame runs: IBUF keeps D-1 words and the skid prefetches 7, then every further word stalls for 2^WD_BITS
        # cycles (waitrequest) and is dropped by the watchdog
        depth = info["ibuf_words"]
        total = depth - 1 + 7 + 3
        await h.send(np.arange(total, dtype=np.uint64))
        st = await h.csrs(["ERR_OVF", "LEVEL", "ERR_PROTO"])
        check("malformed_overflow_watchdog", st["ERR_OVF"] == 3 and st["LEVEL"] == depth - 1, sent=total, **st)
        await h.ctrl(CTRL_FLUSH)
        b0 = await h.csr("ERR_BADADDR")
        bad_r = await h.bus.read(0x700000)
        await h.bus.write(4 * CSR["ID"], 1)
        await h.bus.write(SNAP_BASE, 1)
        rb2 = await h.bus.read(4 * 60)
        b1 = await h.csr("ERR_BADADDR")
        check("malformed_unmapped", bad_r == BAD and rb2 == BAD and b1 - b0 == 4, err_badaddr=b1 - b0)
        # busy: region read and MODE write while a frame runs (PATTERN frame: no host data needed)
        await h.set("MODE", mode_word(MODE_PATTERN))
        await h.ctrl(CTRL_START)
        await h.bus.idle(100)
        rr = await h.bus.read(REGION_BASE)
        await h.set("MODE", mode_word(MODE_STREAM))
        st = await h.csrs(["ERR_BUSYREAD", "MODE"])
        await h.wait_done(1, budget * 2)
        check("malformed_busy", rr == BAD and st["ERR_BUSYREAD"] == 1 and st["MODE"] & 3 == MODE_PATTERN, **st)
        if info["replay_possible"]:
            await h.set("MODE", mode_word(MODE_REPLAY))
            await h.send(w0)
            await h.set("REPLAY_LEN", words_n - 8)
            await h.ctrl(CTRL_START)
            await h.bus.idle(int(1.2 * (replay_cycles or cyc_ref or 0)) + 70000)
            und = await h.csr("ERR_UNDERRUN")
            await h.ctrl(CTRL_RST_CORE)
            await h.bus.idle(40)
            await h.set("MODE", mode_word(MODE_REPLAY))
            await h.send(w0)
            await h.set("REPLAY_LEN", words_n)
            ok, r = await run_frame()
            check("malformed_underrun_detected", und >= 1, err_underrun=und)
            compare("malformed_recovery_frame", r, 0, val_src, done=ok)
    rep = {"case": case, "tests": sorted(tests), "checks": checks, "pass": all(c["ok"] for c in checks),
           "n_checks": len(checks)}
    Path(cfg["report"]).write_text(json.dumps(rep, indent=1, default=str))
    if dump:
        np.savez_compressed(cfg["dump"], **dump)
    assert rep["pass"], [c for c in checks if not c["ok"]]
