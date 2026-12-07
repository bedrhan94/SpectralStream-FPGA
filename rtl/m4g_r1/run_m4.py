"""
Verilator + cocotb run of one M4 configuration: netgen_m4 (packing) -> m4_tb / m4_pack / m4_top / stream_conv_v4 /
net_core_m4 / m4_head (copies of the RTL taken now, sha256 recorded) -> test_m4 (exact against int_forward: stem words,
every body layer of every tile, final map, logits, class; restart; random gaps and backpressure).

  run_m4.py --export <dir> --tf <k> --stem_mode tile|full [--n 2] [--gap 0.2] [--stall 0.2] [--seed 1] [--tag m4]
-> V3/03_RTL/sim/m4/<tag>/<export>_<mode>_tf<k>/summary.json
"""
import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
V3 = Path(os.environ["SATX_V3_ROOT"])
sys.path[:0] = [str(HERE)]
from cocotb_tools.runner import get_results, get_runner  # noqa: E402

from netgen_m4 import build_m4  # noqa: E402

RTL = ["stream_conv_v4.sv", "net_core_m4.sv", "m4_head.sv", "m4_top.sv", "m4_tb.sv"]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def check(export, tf, mode, n=2, gap=0.2, stall=0.2, seed=1, tag="m4", lb_rows=4, restart=True, pattern="export"):
    export = Path(export).resolve()
    out = V3 / "03_RTL/sim/m4" / tag / (f"{export.name}_{mode}_tf{tf}" + (f"_{pattern}" if pattern != "export" else ""))
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    t0 = time.time()
    mj = build_m4(export, out, tf, mode, lb_rows)
    src = out / "src"
    src.mkdir()
    for f in RTL:
        shutil.copy(HERE / f, src / f)
    hashes = {f: sha(src / f) for f in RTL}
    prm = mj["params"]
    cfg = {"pack": str(out), "export": str(export), "n_images": n, "gap": gap, "stall": stall, "seed": seed,
           "report": str(out / "report.json"), "trace": str(out / "trace.txt"), "restart": restart,
           "pattern": pattern}
    (out / "cfg.json").write_text(json.dumps(cfg, indent=1))
    runner = get_runner("verilator")
    sim = out / "sim"
    ra = max(1, (prm["REG_DEPTH"] - 1).bit_length())
    runner.build(sources=[src / f for f in RTL] + [out / "m4_pack.sv"], includes=[out], hdl_toplevel="m4_tb",
                 build_dir=sim, parameters={"IN_BITS": 8 * prm["IN_W"], "RA_BITS": ra, "WORD_BITS": 8 * prm["AW"],
                             "LOGIT_BITS": prm["LOGIT_W"]},
                 build_args=["-Wno-fatal", "-O3"], always=True, log_file=sim / "build.log")
    xml = runner.test(hdl_toplevel="m4_tb", test_module="test_m4", test_dir=sim, plusargs=[f"+TRACE={out / 'trace.txt'}"],
                      extra_env={"M4_CFG": str(out / "cfg.json"), "PYTHONPATH": os.pathsep.join(sys.path)},
                      log_file=sim / "sim.log")
    _, failed = get_results(xml)
    rep = json.loads((out / "report.json").read_text()) if (out / "report.json").exists() else {}
    imgs = rep.get("images", [])
    res = {"export": export.name, "tf": tf, "stem_mode": mode, "pattern": pattern, "stem": mj["stem"], "KS": mj["KS"],
           "n_tiles": mj["n_tiles"], "n_passes": mj["n_passes"], "layers_body": mj["layers_body"],
           "pass": failed == 0 and bool(imgs) and bool(rep.get("pass")), "images": len(imgs),
           "restart": rep.get("restart"), "gap": gap, "stall": stall, "seed": seed,
           "per_image": imgs, "cycles": [r["cyc_frame"] for r in imgs],
           "region_words": mj["region_words"], "s_words": mj["s_words"], "params": prm,
           "input_shape": mj["input_shape"], "stem_shape": mj["stem_shape"], "final_shape": mj["final_shape"],
           "input_words_streamed": mj["input_words_streamed"], "input_words_image": mj["input_words_image"],
           "stream_mac_cycles": mj["stream_mac_cycles"], "stream_mac_cycles_untiled": mj["stream_mac_cycles_untiled"],
           "body_mac_cycles": mj["body_mac_cycles"], "stem_out_words_per_image": mj["stem_out_words_per_image"],
           "stem_out_words_untiled": mj["stem_out_words_untiled"], "core_rom_words_removed": mj["core_rom_words_removed"],
           "rtl_sha256": hashes, "seconds": round(time.time() - t0, 1)}
    (out / "summary.json").write_text(json.dumps(res, indent=1))
    if (out / "trace.txt").exists() and (out / "trace.txt").stat().st_size > 50e6:
        (out / "trace.txt").unlink()  # large traces are not kept (the checks are in report.json)
    return res


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--export", required=True)
    p.add_argument("--tf", type=int, required=True)
    p.add_argument("--stem_mode", choices=["tile", "full"], default="tile")
    p.add_argument("--n", type=int, default=2)
    p.add_argument("--gap", type=float, default=0.2)
    p.add_argument("--stall", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--tag", default="m4")
    p.add_argument("--lb_rows", type=int, default=4)
    p.add_argument("--no_restart", action="store_true")
    p.add_argument("--pattern", default="export", choices=["export", "allmax", "random"])
    a = p.parse_args()
    r = check(a.export, a.tf, a.stem_mode, a.n, a.gap, a.stall, a.seed, a.tag, a.lb_rows, not a.no_restart, a.pattern)
    print(json.dumps({k: r[k] for k in ("export", "stem_mode", "tf", "n_tiles", "pass", "cycles", "restart",
                                        "region_words", "input_words_streamed", "input_words_image", "seconds")}))
    for im in r["per_image"]:
        print(json.dumps(im))
    sys.exit(0 if r["pass"] else 1)
