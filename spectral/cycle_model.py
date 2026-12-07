"""
Analytical cycle and operation model of the m4g / m4g_r1 accelerator (the block-memory model is
spectral/hw_memory_model.py):
  stream pass p : S_p = 17 + max(F_p / rho + M_p , I_p / rho + R_p)
  core tile t   : C_t = sum_l (h_tl w_tl ceil(co_l/8) kh kw ceil(ci_l/8) + 28) + 2
  head          : N_fc = K_cls * ceil(F_fin/8) * 8 + 6
  frame         : schedule() - the sequencer recurrence of m4_top.sv
No constant is fitted; all are read off the pipeline structure of the RTL (rtl/m4g_r1).
scripts/analysis/cycle_model_check.py checks the model against recorded simulations and board runs
(record: results/analysis/cycle_model.json).
"""
import json
import math
from pathlib import Path

PAR = 8
D_S, D_L, D_T = 17, 28, 2          # stream pass latency, per-layer and per-tile core overheads (cycles)
M20K_BITS, BUDGET = 20480, 353


# ---------------------------------------------------------------- geometry (receptive-field back-propagation)
def geom(L):
    return L["kh"], L["kw"], L["stride"][0], L["stride"][1], L["pad"][0], L["pad"][1]


def out_hw(L):
    kh, kw, sy, sx, py, px = geom(L)
    return (L["h_in"] + 2 * py - kh) // sy + 1, (L["w_in"] + 2 * px - kw) // sx + 1


def need(L, r):
    kh, kw, sy, sx, py, px = geom(L)
    return (r[0] * sy - py, (r[1] - 1) * sy - py + kh, r[2] * sx - px, (r[3] - 1) * sx - px + kw)


def hull(a, b):
    return (min(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), max(a[3], b[3]))


def clip(r, hw):
    return (max(r[0], 0), min(r[1], hw[0]), max(r[2], 0), min(r[3], hw[1]))


def area(r):
    return (r[1] - r[0]) * (r[3] - r[2])


def cdiv(a, b):
    return -(-a // b)


def tiles_geometry(meta, Hf, Wf, tf):
    def slot(name):
        return [f"{name}.0", f"{name}.2"] if f"{name}.0" in meta else [name]
    out = []
    for fy0 in range(0, Hf, tf):
        for fx0 in range(0, Wf, tf):
            reg = (fy0, min(Hf, fy0 + tf), fx0, min(Wf, fx0 + tf))
            oreg = {}
            for i in (3, 2, 1):
                p = f"stack{i}"
                r = reg
                for ln in reversed(slot(f"{p}.conv2")):
                    oreg[ln] = r
                    r = need(meta[ln], r)
                for ln in reversed(slot(f"{p}.conv1")):
                    oreg[ln] = r
                    r = need(meta[ln], r)
                sc = f"{p}.shortcut"
                oreg[sc] = reg
                reg = hull(r, need(meta[sc], reg))
            for ln in reversed(slot("conv0")):
                oreg[ln] = reg
                reg = need(meta[ln], reg)
            out.append({n: clip(r, out_hw(meta[n])) for n, r in oreg.items()})
    return out


# ---------------------------------------------------------------- per-configuration model
def model(mj, meta, rho=1.0):
    p = mj["params"]
    stem = mj["stem"]
    Ls = meta[stem]
    C, H, W = Ls["c_in"], Ls["h_in"], Ls["w_in"]
    K = Ls["kh"]
    padk = (K - 1) // 2
    NG, NOG = cdiv(C, PAR), cdiv(Ls["c_out"], PAR)
    Hs, Ws = out_hw(Ls)
    lastL = meta[mj["plan_body"][-1]]
    Hf, Wf = out_hw(lastL)
    tf = mj["tf"]
    tg = tiles_geometry(meta, Hf, Wf, tf)
    # passes
    passes = []
    if mj["stem_mode"] == "tile":
        for t in tg:
            win = t[stem]
            crop = clip(need(Ls, win), (H, W))
            passes.append((win, crop))
    else:
        passes.append(((0, Hs, 0, Ws), (0, H, 0, W)))
    S, SM = [], []
    for win, crop in passes:
        h, w = win[1] - win[0], win[3] - win[2]
        hc, wc = crop[1] - crop[0], crop[3] - crop[2]
        oy0 = win[0] - crop[0]
        M = h * w * NOG * K * K * NG
        Fw = min(oy0 + 1 + padk, hc) * wc * NG
        I = hc * wc * NG
        R = w * NOG * K * K * NG
        S.append(D_S + max(Fw / rho + M, I / rho + R))
        SM.append(M)
    # core tiles
    body = mj["plan_body"]
    Ct, CM = [], []
    for t in tg:
        m = 0
        for n in body:
            L = meta[n]
            r = t[n]
            m += area(r) * cdiv(L["c_out"], PAR) * L["kh"] * L["kw"] * cdiv(L["c_in"], PAR)
        CM.append(m)
        Ct.append(m + D_L * len(body) + D_T)
    Nfc = p["K_CLS"] * p["COG_FIN"] * PAR + 6
    frame = schedule(S, Ct, Nfc, mj["stem_mode"])
    ideal = schedule(SM, CM, 0, mj["stem_mode"], handshakes=False)
    words_img = H * W * NG
    words_str = sum(area(c) * NG for _, c in passes)
    return {"C": C, "H": H, "W": W, "K": K, "NG": NG, "NOG": NOG, "Hs": Hs, "Ws": Ws, "n_tiles": len(tg),
            "n_passes": len(passes), "frame": frame, "ideal": ideal, "stream": sum(S), "core": sum(Ct), "fc": Nfc,
            "stream_mac": sum(SM), "stream_mac_untiled": Hs * Ws * NOG * K * K * NG, "body_mac": sum(CM),
            "words_streamed": words_str, "words_image": words_img, "reread": words_str / words_img,
            "W_MAX": max(c[3] - c[2] for _, c in passes), "H_MAX": max(c[1] - c[0] for _, c in passes),
            "s_words": (2 * max(area(w) * NOG for w, _ in passes) if len(passes) > 1 else
                        max(area(w) * NOG for w, _ in passes)) if mj["stem_mode"] == "tile" else Hs * Ws * NOG,
            "tile_windows": [list(w) for w, _ in passes]}


def schedule(S, C, Nfc, mode, handshakes=True):
    """event model of the m4_top.sv sequencers (cycle offsets read off the FSMs; 0 offsets for the ideal bound)"""
    o = (3, 4, 2, 2, 4, 3) if handshakes else (0, 0, 0, 0, 0, 0)
    a0, ss, cs_wait, sc, cc, end = o  # first PS_RUN; pass->pass; core done->pass; pass->core; core->core; end+fc
    j, m = [], []  # last counted cycle of pass p / core tile t
    for i in range(max(len(S), len(C))):
        if i < len(S):
            a = a0 if i == 0 else j[-1] + ss
            if i >= 2:
                a = max(a, m[i - 2] + cs_wait)
            j.append(a + S[i] - (1 if handshakes else 0))
        if i < len(C):
            need = 0 if mode == "full" else i
            b = j[need] + sc
            if i > 0:
                b = max(b, m[-1] + cc)
            m.append(b + C[i] - (1 if handshakes else 0))
    return m[-1] + end + Nfc


# ---------------------------------------------------------------- stem / MAC accounting
def stem_kind(meta):
    if "conv0" in meta:
        L = meta["conv0"]
        return "dense", None, L["c_in"], L["c_out"]
    a, b = meta["conv0.0"], meta["conv0.2"]
    return ("fsvd" if a["kh"] == 3 else "pw"), a["c_out"], a["c_in"], b["c_out"]


def macs(meta, H, W):
    kind, r, C, F = stem_kind(meta)
    dense = H * W * 9 * C * F
    if kind == "dense":
        st = dense
    elif kind == "fsvd":
        st = H * W * (9 * C * r + r * F)
    else:
        st = H * W * (C * r + 9 * r * F)
    be = (9 * C * F / (9 * C + F)) if kind == "fsvd" else (9 * C * F / (C + 9 * F)) if kind == "pw" else None
    # lane-padded (implemented) stem cycles per pixel: stream part + core part of the factorized stem
    if kind == "dense":
        cyc = cdiv(F, 8) * 9 * cdiv(C, 8)
    elif kind == "fsvd":
        cyc = cdiv(r, 8) * 9 * cdiv(C, 8) + cdiv(F, 8) * cdiv(r, 8)
    else:
        cyc = cdiv(r, 8) * cdiv(C, 8) + cdiv(F, 8) * 9 * cdiv(r, 8)
    total = 0
    for L in meta.values():
        if L["name"] == "stack1.shortcut":
            continue  # identity shortcut (res_id), not computed
        ho, wo = out_hw(L)
        total += ho * wo * L["c_out"] * L["c_in"] * L["kh"] * L["kw"]
    return {"stem": kind, "rank": r, "C": C, "F": F, "stem_macs": st, "stem_macs_dense": dense,
            "breakeven_rank": be, "stem_cyc_per_px": cyc, "stem_cyc_per_px_dense": cdiv(F, 8) * 9 * cdiv(C, 8),
            "net_macs": total}


def load_meta(export_dir):
    info = json.loads((Path(export_dir) / "model.json").read_text())
    return {L["name"]: L for L in info["layers"]}, info
