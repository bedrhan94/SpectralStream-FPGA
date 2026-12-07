"""
Analytical hardware cost model for the joint selector (V3 §8), calibrated and validated against the measured RTL and
Quartus results (an ESTIMATE until a configuration is simulated and compiled).

  memories(params, kind)  -> list of (name, depth, width) of a pack (t2 core: kind "t2"; integrated: kind "m4")
  m20k(mems)              -> M20K blocks: each memory with >= MLAB_BITS bits takes min over the M20K modes
                             (512 x 40, 1K x 20, 2K x 10) of ceil(depth / d) * ceil(width / w); smaller ones -> MLAB
  m4_schedule(m4json, ov) -> frame cycles of an M4 pack from its pass / tile tables (the controller's schedule as an
                             event model: stream pass p starts when its S half is free, tile t when its pass is complete;
                             per-pass and per-tile overheads `ov` calibrated on clean RTL runs)
  fmax_class(...)         -> the reportable-clock class from the measured families (see calibrate())
Calibration / validation: scripts/hw_model_validate.py.
"""
import math

MODES = [(512, 40), (1024, 20), (2048, 10)]
MLAB_BITS = 640 * 2  # memories below this go to MLAB / logic (calibrated)


def blocks(depth, width):
    if depth * width < MLAB_BITS:
        return 0
    return min(math.ceil(depth / d) * math.ceil(width / w) for d, w in MODES)


def memories(p, kind="t2"):
    PAR = p.get("PAR", 8)
    acc = p["ACC_W"]
    m = []
    for r in range(4):
        d = p.get(f"REG_DEPTH{r}", p["REG_DEPTH"])
        if d > 2:
            # CD (M1b) banking: one power-of-two bank B0, plus a second bank for the remainder
            b0 = d if (1 << (d - 1).bit_length()) == d else 1 << ((d - 1).bit_length() - 1)
            m.append((f"region{r}.b0", b0, PAR * p["AW"]))
            if d > b0:
                b1 = d - b0
                m.append((f"region{r}.b1", 1 << (b1 - 1).bit_length() if b1 > 1 else 2, PAR * p["AW"]))
    m += [("smem", p["S_DEPTH"], PAR * 16), ("wmem", p["W_DEPTH"], PAR * PAR * p["WW"]),
          ("bias", p["K_DEPTH"], PAR * acc), ("mult", p["K_DEPTH"], PAR * 16), ("shift", p["K_DEPTH"], PAR * 6),
          ("desc", p["N_LAYERS"], p["DESC_W"])]
    if kind == "m4":
        ng, nog, ks = p["NG"], p["S_NOG"], p["KS"]
        m += [("stream.lb", p["LB_ROWS"] * p["W_MAX"] * ng, PAR * p["IN_W"]),
              ("stream.wrom", nog * ks * ks * ng, PAR * PAR * p["S_WW"]),
              ("head.fcw", p["K_CLS"] * p["COG_FIN"], PAR * p["FCW"])]
    return m


def m20k(mems):
    return sum(blocks(d, w) for _, d, w in mems)


def largest_memory_blocks(mems):
    return max(blocks(d, w) for _, d, w in mems)


def m4_schedule(mj, ov):
    """frame cycles from the pass / tile tables. ov: {"pass": c, "tile": c, "layer": c, "fc": c, "frame": c}"""
    p = mj["params"]
    ng, nog, ks = p["NG"], p["S_NOG"], p["KS"]
    S = [(q["window"][1] - q["window"][0]) * (q["window"][3] - q["window"][2]) * nog * ks * ks * ng + ov["pass"]
         for q in mj["passes"]]
    C = [t["body_mac_cycles"] + ov["tile"] + ov["layer"] * mj["layers_body"] for t in mj["tiles"]]
    s_end, c_end = [], []
    for i in range(max(len(S), len(C))):
        if i < len(S):
            wait = mj["passes"][i]["wait_core"]
            st = max(s_end[-1] if s_end else 0, c_end[wait - 1] if wait > 0 else 0)
            s_end.append(st + S[i])
        if i < len(C):
            need = 1 if mj["stem_mode"] == "full" else i + 1
            st = max(c_end[-1] if c_end else 0, s_end[need - 1])
            c_end.append(st + C[i])
    return c_end[-1] + ov["fc"] + ov["frame"], sum(S), sum(C)
