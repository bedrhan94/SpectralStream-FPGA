"""
Gate E: board copy of the two R4 E3 EuroSAT packs (read-only use of the source packs), the same layout as
bv_pack.py produces for the original flow:
  packs/<case>/src/        the four RTL files of the R4 pack, byte-identical to 03_RTL/m4g_r1 (sha256 checked)
  packs/<case>/rom/        the pack's ROM / table files (sha256 equal to the source pack AND to the sources of the R4
                           seed-1 compile of the same pack, results/quartus_r4.json)
  packs/<case>/m4_pack.sv  the pack wrapper with its ROM paths pointed at rom/ (only the paths differ)
  packs/<case>/pattern/    PATTERN-mode tables;  packs/<case>/bv_cfg.svh harness parameters;  pack.json provenance
Differences to bv_pack.py: the source is an R4 pack (pack_info.json, m4g_r1 RTL in src/, ROM files at the top level),
so the m4g-freeze checks are replaced by the R4 checks above; the RTL cycle count of a frame started from idle is the
R4 clean run's second image (the first follows the restart check's abort).

  v3x py 20_Final_Hardware_Validation/gate_e/scripts/ge_pack.py [--cases eurosat_cf1_E eurosat_cf1_D]
"""
import argparse
import json
import math
import re
import shutil
import sys
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bv_common import CASES, M4G_RTL, ORDER, PAR, R1_RTL, V3, lanes_word, pack_dir, pattern_tables, sha  # noqa

R4 = V3 / "18_R4_Final_Scientific_Validation"
QR4 = json.loads((R4 / "results/quartus_r4.json").read_text())


def hexfile(path, words, width):
    d = (width + 3) // 4
    Path(path).write_text("".join(f"{w:0{d}x}\n" for w in words))


def strip_paths(t):
    return re.sub(r'"[^"]*/', '"', t)


def prepare(case):
    c = CASES[case]
    src_pack = V3 / c["pack"]
    out = pack_dir(case)
    if out.exists():
        shutil.rmtree(out)
    (out / "src").mkdir(parents=True)
    (out / "rom").mkdir()
    (out / "pattern").mkdir()
    summ = json.loads((src_pack / "summary.json").read_text())
    pinfo = json.loads((src_pack / "pack_info.json").read_text())
    assert summ["pass"], f"{case}: source pack did not pass its RTL check"
    assert pinfo["m4g_r1_rtl_identical"], f"{case}: R4 pack RTL not m4g_r1"
    m4sha = sha(src_pack / "m4.json")
    assert m4sha == pinfo["m4_json_sha256"] == c["r4_m4_json_sha256"], f"{case}: m4.json hash mismatch"
    rtl = {}
    for f in M4G_RTL:
        a, b = sha(src_pack / "src" / f), sha(R1_RTL / f)
        assert a == b == pinfo["rtl_sha256"][f], f"{case}: {f} differs from m4g_r1"
        shutil.copy(src_pack / "src" / f, out / "src" / f)
        assert sha(out / "src" / f) == b
        rtl[f] = b
    roms = {}
    for f in sorted(src_pack.glob("*.hex")) + [src_pack / "net_desc.svh"]:
        dst = out / ("rom" if f.suffix == ".hex" else ".") / f.name
        shutil.copy(f, dst)
        roms[f.name] = sha(dst)
        assert roms[f.name] == sha(f)
    shutil.copy(src_pack / "m4.json", out / "m4.json")
    # the sources of the R4 seed-1 compile of this very pack (the core-only Fmax / resource record)
    q = [r for r in QR4 if r["qtag"] == "e3" and r["case"] == src_pack.name and r["seed"] == 1]
    assert len(q) == 1, f"{case}: R4 compile record not unique"
    q = q[0]
    cmp = {n: q["src_sha256"].get(n) == h for n, h in roms.items()}
    cmp.update({f: q["src_sha256"].get(f) == rtl[f] for f in M4G_RTL})
    r4_pack_sv = (R4 / "quartus/e3" / src_pack.name / "seed1/src/m4_pack.sv").read_text()
    top = (src_pack / "m4_pack.sv").read_text()
    cmp["m4_pack.sv (paths stripped)"] = strip_paths(r4_pack_sv) == strip_paths(top)
    r4_check = {"record": f"18_/results/quartus_r4.json e3/{src_pack.name}/seed1", "compared": len(cmp),
                "equal": sum(cmp.values()), "all_equal": all(cmp.values())}
    assert r4_check["all_equal"], f"{case}: pack differs from the R4 compile sources: {cmp}"
    top2 = top.replace(str(src_pack) + "/", str(out / "rom") + "/")
    assert str(src_pack) + "/" not in top2, "unrewritten path"
    (out / "m4_pack.sv").write_text(top2)
    mj = json.loads((out / "m4.json").read_text())
    prm = mj["params"]
    C, H, W = mj["input_shape"]
    in_w, ng = prm["IN_W"], prm["NG"]
    assert ng == math.ceil(C / PAR)
    t = pattern_tables(case, C, H, W, in_w)
    hexfile(out / "pattern/ty.hex", [lanes_word(r, in_w) for r in t["ty"]], PAR * in_w)
    hexfile(out / "pattern/tx.hex", [lanes_word(r, in_w) for r in t["tx"]], PAR * in_w)
    hexfile(out / "pattern/tb.hex", [lanes_word(r, in_w) for r in t["tb"]], PAR * in_w)
    crops = [p["crop"] for p in mj["passes"]]
    hexfile(out / "pattern/crop.hex", [(y0 << 36) | (x0 << 24) | ((y1 - y0) << 12) | (x1 - x0) for y0, y1, x0, x1 in crops],
            48)
    last_mask = lanes_word(t["last"], in_w)
    words = mj["input_words_streamed"]
    ibuf_aw = c["ibuf_aw"]
    replay_ok = words <= (1 << ibuf_aw)
    ra = max(1, (prm["REG_DEPTH"] - 1).bit_length())
    build_id = zlib.crc32((case + ":" + sha(out / "m4_pack.sv")).encode()) & 0xFFFFFFFF
    cfg = {"BV_PAR": PAR, "BV_IN_W": in_w, "BV_IN_BITS": PAR * in_w, "BV_RA_BITS": ra, "BV_WORD_BITS": PAR * prm["AW"],
           "BV_LOGIT_BITS": prm["LOGIT_W"], "BV_K_CLS": prm["K_CLS"], "BV_IBUF_AW": ibuf_aw, "BV_RING_AW": 10,
           "BV_N_PASS": prm["N_PASS"], "BV_NG": ng, "BV_H_IMG": H, "BV_W_IMG": W}
    lines = [f"// generated by 20_Final_Hardware_Validation/gate_e/scripts/ge_pack.py for {case} ({src_pack.name})"]
    lines += [f"localparam int {k} = {v};" for k, v in cfg.items()]
    lines += [f"localparam logic [63:0] BV_LAST_MASK = 64'h{last_mask:016x};",
              f"localparam logic [31:0] BV_BUILD_ID = 32'h{build_id:08x};",
              f"localparam logic [31:0] BV_WORDS_PER_FRAME = 32'd{words};"]
    for k, f in (("CROP", "crop"), ("Y", "ty"), ("X", "tx"), ("B", "tb")):
        lines.append(f'localparam string BV_PAT_{k}_FILE = "{out / "pattern" / (f + ".hex")}";')
    (out / "bv_cfg.svh").write_text("\n".join(lines) + "\n")
    idle = [im["cyc_frame"] for im in summ["per_image"][1:]]
    info = {"case": case, "role": c["role"], "source_pack": str(src_pack), "export": pinfo["export"],
            "dataset": c["dataset"], "env": c["env"], "stem_mode": mj["stem_mode"], "tf": mj["tf"],
            "buffers": mj.get("buffers", 2), "n_tiles": mj["n_tiles"], "n_passes": mj["n_passes"],
            "input_shape": mj["input_shape"], "words_per_frame": words, "input_words_image": mj["input_words_image"],
            "ibuf_aw": ibuf_aw, "ibuf_words": 1 << ibuf_aw, "replay_possible": replay_ok, "ra_bits": ra,
            "params": prm, "harness_cfg": cfg, "last_mask": last_mask, "build_id": build_id,
            "rtl_sha256_m4g_r1": rtl, "rom_sha256": roms, "r4_compile_source_check": r4_check,
            "m4_json_sha256": m4sha, "m4_pack_sha256_source": sha(src_pack / "m4_pack.sv"),
            "m4_pack_sha256_board": sha(out / "m4_pack.sv"),
            "m4_pack_only_paths_differ": strip_paths(top) == strip_paths(top2),
            "rtl_cycles_post_restart_image0": summ["per_image"][0]["cyc_frame"],
            "rtl_cycles_idle_start": idle, "rtl_cycles_clean": idle,  # list, as bv_pack.py (test_bv uses its first element)
            "source_summary_sha256": sha(src_pack / "summary.json"),
            "pattern_sha256": {f.name: sha(f) for f in sorted((out / "pattern").glob("*.hex"))},
            "bv_cfg_sha256": sha(out / "bv_cfg.svh")}
    assert info["m4_pack_only_paths_differ"]
    (out / "pack.json").write_text(json.dumps(info, indent=1))
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", nargs="+", default=ORDER)
    a = ap.parse_args()
    for case in a.cases:
        i = prepare(case)
        print(json.dumps({k: i[k] for k in ("case", "stem_mode", "buffers", "n_tiles", "input_shape", "words_per_frame",
                                            "ibuf_words", "replay_possible", "rtl_cycles_clean", "build_id",
                                            "r4_compile_source_check")}))


if __name__ == "__main__":
    main()
