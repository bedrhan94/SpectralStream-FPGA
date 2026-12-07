"""
Block-memory model of the m4g / m4g_r1 accelerator core. It supersedes the memory part of the earlier cost model
(spectral/hw_cost_model.py, kept as it was run).

Differences from the earlier model:
  * Complete inventory: every array declared in m4_top.sv, stream_conv_v4.sv, net_core_m4.sv and m4_head.sv is listed,
    including the pass and tile tables, the second multiplier / shift tables, the stream constants, the stream output
    queue, the head bias table, pool and logit memory, which the earlier inventory omitted.
  * No bit threshold. The earlier model sent every memory below MLAB_BITS bits to MLAB / logic; the fitter reports show that
    this is not what Quartus does. Instead each array has a storage class:
      RAM   writable buffer with a registered read (regions, shortcut memory, core weights, line buffer, output queue,
            logit memory). Quartus placed every one of them with a depth above 2 in M20K in all 363 core-only
            compilations, whatever its size (an unused two-word region was placed in logic).
      ROM   read-only table initialized in the bitstream. Placed in M20K when its depth is at least ROM_DEPTH_MIN,
            otherwise in logic (one fitted parameter, see scripts/analysis/memory_model_check.py).
      REG   register file read in parallel (pool) - logic.
  * Packing rule b_slice(d, w): the depth is cut into slices of 2,048 words in the 2Kx10 mode, and the remainder
    takes the shallowest single mode that holds it (512x40, 1Kx20 or 2Kx10), each slice costing ceil(w / mode width)
    blocks. This reproduces the fitter's block count of 4,380 of the 4,392 M20K-mapped arrays in the 363 compilations
    and exceeds it for the other 12 (constant bits removed by synthesis); see scripts/analysis/memory_model_check.py.
  * Two estimates:
      m20k_point(p)  = sum of b_slice(d, w) over the arrays mapped to M20K (RAM with d > 2; ROM with d >= ROM_DEPTH_MIN)
      m20k_upper(p)  = the same with b_max(d, w), the most blocks over the three single modes, per array (and, with
                       all_roms=True, every ROM counted): a packing-agnostic bound, loose by construction.
    Both are empirical: they rest on placement and packing behaviour observed in the fitter reports, not on a
    vendor guarantee.
  * MLAB_BITS (earlier model) is read from one place, the fitted value in 06_Results/statistics/hw_model_validation.json
    (legacy_mlab_bits()), so that no script can silently fall back to the uncalibrated default.
"""
import json
import math
from pathlib import Path

MODES = [(512, 40), (1024, 20), (2048, 10)]
B_BITS = 20480
ROM_DEPTH_MIN = 128          # fitted on the 309 non-HyRANK M4 compilations; see scripts/analysis/memory_model_check.py
PASS_W, TILE_W = 112, 32     # m4_top.sv: pass_rom [111:0], tile_rom [31:0]
WIDE = 16                    # net_core_m4.sv: shortcut memory lane width
OQ_DEPTH = 4                 # stream_conv_v4.sv default (not overridden in m4_top.sv)


def b_min(d, w):
    return min(math.ceil(d / dm) * math.ceil(w / wm) for dm, wm in MODES)


def b_max(d, w):
    return max(math.ceil(d / dm) * math.ceil(w / wm) for dm, wm in MODES)


def b_slice(d, w):
    """fitter packing rule: 2K-deep slices in 2Kx10 mode, remainder in the shallowest single mode that holds it"""
    q, rem = divmod(d, 2048)
    b = q * math.ceil(w / 10)
    if rem:
        wm = 40 if rem <= 512 else 20 if rem <= 1024 else 10
        b += math.ceil(w / wm)
    return b


def _banks(rd):
    """net_core_m4.sv g_region: depth RD as one power-of-two bank B0, plus a second bank B1D for the remainder"""
    c = max(1, (rd - 1).bit_length())
    b0 = rd if (1 << c) == rd or rd == 1 else 1 << (c - 1)
    b1 = rd - b0
    out = [b0]
    if b1 > 0:
        out.append(1 << (b1 - 1).bit_length() if b1 > 1 else 2)
    return out


def inventory(p):
    """every on-chip array of the accelerator core: list of (unit, name, depth, width, cls)"""
    PAR = p.get("PAR", 8)
    m = []
    for r in range(4):
        rd = p.get(f"REG_DEPTH{r}", p["REG_DEPTH"])
        for i, d in enumerate(_banks(rd)):
            m.append(("core", f"region{r}.mem{i}", d, PAR * p["AW"], "RAM"))
    m += [("core", "smem", p["S_DEPTH"], PAR * WIDE, "RAM"),
          ("core", "wmem", p["W_DEPTH"], PAR * PAR * p["WW"], "RAM"),
          ("core", "desc_rom", max(p["N_LAYERS"], 2), p["DESC_W"], "ROM"),
          ("core", "bias_rom", p["K_DEPTH"], PAR * p["ACC_W"], "ROM"),
          ("core", "mult_rom", p["K_DEPTH"], PAR * p.get("M_W", 16), "ROM"),
          ("core", "shift_rom", p["K_DEPTH"], PAR * p.get("SH_W", 6), "ROM"),
          ("core", "mult2_rom", p.get("K2_DEPTH", 2), PAR * p.get("M_W", 16), "ROM"),
          ("core", "shift2_rom", p.get("K2_DEPTH", 2), PAR * p.get("SH_W", 6), "ROM")]
    m += [("top", "pass_rom", p.get("N_PASS", 1), PASS_W, "ROM"),
          ("top", "tile_rom", p.get("N_TILE", 1), TILE_W, "ROM")]
    ng, nog, ks = p["NG"], p["S_NOG"], p["KS"]
    m += [("stream", "lb", p["LB_ROWS"] * p["W_MAX"] * ng, PAR * p["IN_W"], "RAM"),
          ("stream", "wrom", nog * ks * ks * ng, PAR * PAR * p["S_WW"], "ROM"),
          ("stream", "brom", nog, PAR * p["S_ACC_W"], "ROM"),
          ("stream", "mrom", nog, PAR * p.get("M_W", 16), "ROM"),
          ("stream", "srom", nog, PAR * p.get("SH_W", 6), "ROM"),
          ("stream", "oq", OQ_DEPTH, PAR * p["AW"], "RAM")]
    m += [("head", "fcw", p["K_CLS"] * p["COG_FIN"], PAR * p["FCW"], "ROM"),
          ("head", "fcb", p["K_CLS"], p["LOGIT_W"], "ROM"),
          ("head", "pool", p["COG_FIN"], PAR * p["POOL_W"], "REG"),
          ("head", "logits", p["K_CLS"], p["LOGIT_W"], "RAM")]
    return m


def mapped(mem, rom_depth_min=ROM_DEPTH_MIN):
    """predicted storage of one array: 'M20K' or 'logic'"""
    _, _, d, _, cls = mem
    if cls == "RAM":
        return "M20K" if d > 2 else "logic"
    if cls == "ROM" and d >= rom_depth_min:
        return "M20K"
    return "logic"


def m20k_point(p, rom_depth_min=ROM_DEPTH_MIN):
    return sum(b_slice(d, w) for (u, n, d, w, c) in inventory(p) if mapped((u, n, d, w, c), rom_depth_min) == "M20K")


def m20k_upper(p, rom_depth_min=ROM_DEPTH_MIN, all_roms=False):
    tot = 0
    for mem in inventory(p):
        u, n, d, w, c = mem
        if mapped(mem, rom_depth_min) == "M20K" or (all_roms and c == "ROM"):
            tot += b_max(d, w)
    return tot


def ideal_bits(p):
    """total bits of all arrays (any class): a lower bound on storage in any implementation"""
    return sum(d * w for (_, _, d, w, _) in inventory(p))


# ---------------------------------------------------------------- earlier model (for comparison only)
def legacy_mlab_bits(v3_root):
    """the MLAB threshold fitted by scripts/hw_model_validate.py; the single source for every prediction of the earlier model"""
    hv = json.loads((Path(v3_root) / "06_Results/statistics/hw_model_validation.json").read_text())
    return int(hv["mlab_bits_fitted"])


def legacy_memories(p):
    """the inventory of spectral/hw_cost_model.memories(p, 'm4') (earlier model), reproduced verbatim"""
    PAR = p.get("PAR", 8)
    acc = p["ACC_W"]
    m = []
    for r in range(4):
        d = p.get(f"REG_DEPTH{r}", p["REG_DEPTH"])
        if d > 2:
            b0 = d if (1 << (d - 1).bit_length()) == d else 1 << ((d - 1).bit_length() - 1)
            m.append((f"region{r}.b0", b0, PAR * p["AW"]))
            if d > b0:
                b1 = d - b0
                m.append((f"region{r}.b1", 1 << (b1 - 1).bit_length() if b1 > 1 else 2, PAR * p["AW"]))
    m += [("smem", p["S_DEPTH"], PAR * 16), ("wmem", p["W_DEPTH"], PAR * PAR * p["WW"]),
          ("bias", p["K_DEPTH"], PAR * acc), ("mult", p["K_DEPTH"], PAR * 16), ("shift", p["K_DEPTH"], PAR * 6),
          ("desc", p["N_LAYERS"], p["DESC_W"])]
    ng, nog, ks = p["NG"], p["S_NOG"], p["KS"]
    m += [("stream.lb", p["LB_ROWS"] * p["W_MAX"] * ng, PAR * p["IN_W"]),
          ("stream.wrom", nog * ks * ks * ng, PAR * PAR * p["S_WW"]),
          ("head.fcw", p["K_CLS"] * p["COG_FIN"], PAR * p["FCW"])]
    return m


def legacy_m20k(p, mlab_bits):
    return sum(0 if d * w < mlab_bits else b_min(d, w) for _, d, w in legacy_memories(p))
