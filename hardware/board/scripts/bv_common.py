"""
Shared definitions of the physical board validation (V3/11_Board_Validation).

CASES is the representative set, fixed on 2026-12-02 before any board result existed, from configurations that are
already RTL-verified and compiled with the frozen m4g RTL (owner instruction §5). It was chosen by role, never by test
accuracy:
  - eurosat_cf1   EuroSAT-MS CF1 configuration (fsvd8 stem, per-band 6-bit input, W4A6 QAT, seed 5) in TILE stem mode
                  with 4 tiles: the only real-data configuration that exercises the tiled schedule (double-buffered
                  stem region, input re-reads). Deviation from docs/BOARD_VALIDATION_CHECKLIST.md (full_tf16): the
                  checklist pack has 1 tile and no tiling; same model, same accuracy, so no selection by result.
  - so2sat_F      So2Sat S1, variant F, dense stem, W4A6 QAT, seed 0 (the So2Sat dense W4A6 reference)
  - hyrank_K2     HyRANK 176 bands, F dense, W4A6 (K2, the registered reference), seed 10
  - hyrank_K5     HyRANK X' filter-SVD rank 8 (K5), seed 10
  - hyrank_K6     HyRANK X' pointwise-first 16 (K6), seed 10
  - hyrank_K1     HyRANK F dense W8A8 (K1, the 8-bit representative), seed 10
  - syn202        synthetic 202 bands x 128 x 128, dense stem, 16 tiles (scalability; no accuracy exists)
"""
import hashlib
import json
import math
import os
import zlib
from pathlib import Path

import numpy as np

V3 = Path(os.environ.get("SATX_V3_ROOT", Path(__file__).resolve().parents[2]))
BV = V3 / "11_Board_Validation"
PAR = 8
FROZEN_RTL = V3 / "00_Freeze_M4G/rtl/m4g"
R1_RTL = Path(os.environ["SS_ROOT"]) / "rtl/m4g_r1"  # maintenance revision (restart fix); release layout
BV_SRC = Path(os.environ["SS_ROOT"]) / "hardware/board"  # release layout: harness RTL, pins
REVS = {"m4g": FROZEN_RTL, "m4g_r1": R1_RTL}
M4G_RTL = ["stream_conv_v4.sv", "net_core_m4.sv", "m4_head.sv", "m4_top.sv"]
HARNESS_RTL = ["bv_harness.sv", "bv_wiring.svh"]

CASES = {
    "eurosat_cf1": {"pack": "03_RTL/sim/m4/m4g/f24_Ls8.s16.s16.s16.f24.s16_stfsvd8_mse6b6_s5_w4a6_qat_tile_tf8",
                    "dataset": "eurosat_ms_perband_mse6_b6", "env": "cdx", "ibuf_aw": 14,
                    "role": "EuroSAT-MS CF1 (fsvd8 stem, per-band 6-bit input, W4A6 QAT), 4 tiles"},
    "so2sat_F": {"pack": "03_RTL/sim/m4/m4g/s1_F_f16_s0_w4a6_qat_full_tf8", "dataset": "so2sat_global_max_b8",
                 "env": "v3x", "ibuf_aw": 11, "role": "So2Sat S1 F dense W4A6 reference"},
    "hyrank_K2": {"pack": "03_RTL/sim/m4/m4g_hyr/hys_F_dense_f16_s10_e075_w4a6_full_tf4",
                  "dataset": "hyrank_global_max_b8", "env": "v3x", "ibuf_aw": 13,
                  "role": "HyRANK 176-band dense W4A6 reference (K2)"},
    "hyrank_K5": {"pack": "03_RTL/sim/m4/m4g_hyr/hys_Xp_fsvd8_f16_s10_e075_w4a6_full_tf4",
                  "dataset": "hyrank_perband_mse6_b6", "env": "v3x", "ibuf_aw": 13,
                  "role": "HyRANK filter-SVD rank 8 stem, per-band 6-bit (K5)"},
    "hyrank_K6": {"pack": "03_RTL/sim/m4/m4g_hyr/hys_Xp_pw16_f16_s10_e075_w4a6_full_tf4",
                  "dataset": "hyrank_perband_mse6_b6", "env": "v3x", "ibuf_aw": 13,
                  "role": "HyRANK pointwise-first 16 stem, per-band 6-bit (K6)"},
    "hyrank_K1": {"pack": "03_RTL/sim/m4/m4g_hyr/hys_F_dense_f16_s10_e075_w8a8_full_tf4",
                  "dataset": "hyrank_global_max_b8", "env": "v3x", "ibuf_aw": 13,
                  "role": "HyRANK dense W8A8 (K1, 8-bit representative)"},
    "syn202": {"pack": "03_RTL/sim/m4/m4g/syn_202x128_dense_b8_tile_tf8", "dataset": None, "env": "v3x",
               "ibuf_aw": 11, "role": "synthetic 202 x 128 x 128, dense stem, 16 tiles (scalability, no accuracy)"},
}
ORDER = ["hyrank_K2", "hyrank_K5", "hyrank_K6", "hyrank_K1", "so2sat_F", "eurosat_cf1", "syn202"]

# harness address map (rtl/bv_harness.sv)
CSR = {"ID": 0, "CTRL": 1, "MODE": 2, "REPLAY_LEN": 3, "KEY_LO": 4, "KEY_HI": 5, "STATUS": 6, "SCRATCH": 7,
       "LEVEL": 8, "WPTR": 9, "TB_LO": 10, "TB_HI": 11, "FRAMES_STARTED": 12, "FRAMES_DONE": 13, "RESTARTS": 14,
       "LOOP_MISMATCH": 15, "ERR_PROTO": 16, "ERR_OVF": 17, "ERR_BADADDR": 18, "ERR_BUSYREAD": 19,
       "ERR_UNDERRUN": 20, "LAST_CLS": 21, "LAST_CRC": 22, "RUN_CYC": 23, "STARVE_CYC": 24, "CYC_FRAME": 25,
       "CYC_STREAM": 26, "CYC_CORE": 27, "CYC_OVERLAP": 28, "CYC_CORE_WAIT": 29, "CYC_STREAM_WAIT": 30, "CYC_FC": 31,
       "IN_WORDS": 32, "IN_STALL": 33, "STEM_WORDS": 34, "REF_CRC": 35, "REF_CLS": 36, "RING_COUNT": 37,
       "BUILD_ID": 38, "WORDS_PER_FRAME": 39, "GEOM0": 40, "GEOM1": 41, "CNT_RESET_CORE": 42, "PHASE": 43,
       "GEOM2": 44, "GEOM3": 45, "IBUF_DEPTH": 46, "LAST_CONFLICT": 47, "FRAME_LIMIT": 48,
       "RS_BASE": 49, "RS_STEP": 50, "RS_RANGE": 51, "RS_CTRL": 52, "RS_COUNT": 53, "RS_MISSED": 54, "RS_BUSY": 55,
       "RS_IDLE": 56, "RS_LAST_M4CYC": 57, "HARNESS_REV": 58}
N_CSR = 59
HARNESS_ID = 0xB0A20002  # harness v2 (v1 = 0xB0A20001, rtl/bv_harness_v1.sv)
BAD = 0xBADADD00
DATA_BASE, SNAP_BASE, REGION_BASE, IBUF_BASE, RING_BASE = 0x100000, 0x200000, 0x300000, 0x400000, 0x500000
REGION_STRIDE = 0x40000
CTRL_START, CTRL_CONT, CTRL_STOP, CTRL_FLUSH, CTRL_CLR, CTRL_RST_CORE, CTRL_REF_CLR = (1 << i for i in range(7))
MODE_STREAM, MODE_REPLAY, MODE_PATTERN = 0, 1, 2
CTR_NAMES = ["cyc_frame", "cyc_stream", "cyc_core", "cyc_overlap", "cyc_core_wait", "cyc_stream_wait", "cyc_fc",
             "in_words", "in_stall", "stem_words"]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def m4_rtl_files(case, rev):
    """the four m4 RTL files of a revision: m4g = the pack's frozen copy, m4g_r1 = 03_RTL/m4g_r1"""
    base = pack_dir(case) / "src" if rev == "m4g" else REVS[rev]
    return [base / f for f in M4G_RTL]


def pack_dir(case):
    return BV / "packs" / case


def load_pack(case):
    d = pack_dir(case)
    return json.loads((d / "pack.json").read_text()), json.loads((d / "m4.json").read_text())


def mode_word(mode, gap=0.0, stall=0.0):
    """MODE CSR: source, optional gap / stall injection with probabilities gap, stall (in 1/256 steps)"""
    g, s = int(round(gap * 256)), int(round(stall * 256))
    assert 0 <= g <= 255 and 0 <= s <= 255
    return mode | (int(g > 0) << 2) | (int(s > 0) << 3) | (g << 8) | (s << 16)


# ---------------------------------------------------------------- input stream (as test_m4.input_words, vectorized)
def input_words(x, passes, in_w):
    """x [C, H, W] integers -> uint64 words in m4 stream order: every pass's crop, raster, NG words per pixel"""
    x = np.asarray(x).astype(np.int64)
    c = x.shape[0]
    ng = math.ceil(c / PAR)
    xp = np.zeros((ng * PAR,) + x.shape[1:], np.int64)
    xp[:c] = x
    mask = (1 << in_w) - 1
    out = []
    for p in passes:
        y0, y1, x0, x1 = p["crop"]
        v = xp[:, y0:y1, x0:x1].reshape(ng, PAR, y1 - y0, x1 - x0).transpose(2, 3, 0, 1)  # y, x, g, lane
        w = np.zeros(v.shape[:3], np.uint64)
        for l in range(PAR):
            w |= (v[..., l] & mask).astype(np.uint64) << np.uint64(l * in_w)
        out.append(w.reshape(-1))
    return np.concatenate(out)


def words_to_u32(words):
    """uint64 words -> [lo0, hi0, lo1, hi1, ...] (the data window's address order)"""
    w = np.asarray(words, np.uint64)
    return np.stack([(w & np.uint64(0xFFFFFFFF)).astype(np.uint32), (w >> np.uint64(32)).astype(np.uint32)], 1).reshape(-1)


# ---------------------------------------------------------------- pattern generator mirror (bv_harness PATTERN mode)
def pattern_tables(case, c, h, w, in_w):
    """deterministic tables: seed = crc32 of the case name (no data, no model involved)"""
    rng = np.random.default_rng(zlib.crc32(f"bv_pattern:{case}".encode()))
    ng = math.ceil(c / PAR)
    top = 1 << in_w
    ty = rng.integers(0, top, (h, PAR))
    tx = rng.integers(0, top, (w, PAR))
    tb = rng.integers(0, top, (ng, PAR))
    last = np.array([(top - 1) if (ng - 1) * PAR + l < c else 0 for l in range(PAR)])
    return {"ty": ty, "tx": tx, "tb": tb, "last": last}


def lanes_word(lanes, in_w):
    return sum(int(v) << (l * in_w) for l, v in enumerate(lanes))


def key_lanes(key, in_w):
    return np.array([(key >> (l * in_w)) & ((1 << in_w) - 1) for l in range(PAR)])


def pattern_image(t, key, c, h, w, in_w):
    """x [C, H, W] as generated on chip for KEY"""
    top = 1 << in_w
    ng = t["tb"].shape[0]
    s = (t["ty"][:, None, :] + t["tx"][None, :, :]) % top                         # y, x, lane
    v = s[None] ^ t["tb"][:, None, None, :] ^ key_lanes(key, in_w)[None, None, None]  # g, y, x, lane
    v[ng - 1] &= t["last"][None, None]
    x = v.transpose(0, 3, 1, 2).reshape(ng * PAR, h, w)[:c]
    return x.astype(np.int64)


# ---------------------------------------------------------------- results
def logit_crc(logits):
    return zlib.crc32(np.asarray([int(v) for v in logits], dtype="<i8").tobytes()) & 0xFFFFFFFF


def first_argmax(logits):
    return int(np.argmax(np.asarray(logits)))


def region_words(t, r):
    """tensor [C, H, W], region (y0, y1, x0, x1) -> list of per-word lane arrays, order (y, x, og)"""
    c = t.shape[0]
    g = math.ceil(c / PAR)
    out = []
    for y in range(r[0], r[1]):
        for x in range(r[2], r[3]):
            for og in range(g):
                out.append([int(t[og * PAR + l, y, x]) if og * PAR + l < c else 0 for l in range(PAR)])
    return out


def pack_lanes(lanes, bits):
    w = 0
    for i, v in enumerate(lanes):
        w |= (int(v) & ((1 << bits) - 1)) << (i * bits)
    return w
