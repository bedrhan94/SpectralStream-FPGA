"""
R4 Verilator + cocotb runner (derived from 03_RTL/m4g_r1/run_m4.py; all outputs under 18_).

  run_m4_r4.py pack --export <dir> --tf <k> --mode tile|full [--buffers 2] --out <packdir> [--lb_rows 4]
      netgen_m4_r4 packing; RTL snapshot (m4g_r1 sources, unchanged, sha256 recorded; m4_tb_r4.sv as the wrapper)
  run_m4_r4.py vbuild --pack <packdir>
      one Verilator build in <packdir>/sim_build (refused if m4.json changed since packing)
  run_m4_r4.py sim --pack <packdir> --run <name> --cfg '<json>'
      one test run in <packdir>/runs/<name>/ (cfg keys: n_images, arrival, stall, restart, vectors)
  run_m4_r4.py clean --pack <packdir> [--n 2]
      the reference run (periodic rho = 1, no stalls, restart check) that writes <packdir>/summary.json, the record
      quartus_m4_r4.py requires (a pack is compiled only after its RTL check passed).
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
M4 = V3 / "03_RTL/m4g_r1"
sys.path[:0] = [str(HERE)]
from cocotb_tools.runner import get_results, get_runner  # noqa: E402

RTL = ["stream_conv_v4.sv", "net_core_m4.sv", "m4_head.sv", "m4_top.sv"]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def do_pack(export, tf, mode, buffers, out, lb_rows=4):
    from netgen_m4_r4 import build_m4
    export, out = Path(export).resolve(), Path(out).resolve()
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    t0 = time.time()
    mj = build_m4(export, out, tf, mode, lb_rows, buffers)
    src = out / "src"
    src.mkdir()
    for f in RTL:
        shutil.copy(M4 / f, src / f)
    shutil.copy(HERE / "m4_tb_r4.sv", src / "m4_tb.sv")
    info = {"export": str(export), "tf": tf, "stem_mode": mode, "buffers": buffers, "lb_rows": lb_rows,
            "rtl_sha256": {f: sha(src / f) for f in RTL}, "tb_sha256": sha(src / "m4_tb.sv"),
            "m4g_r1_rtl_identical": all(sha(src / f) == sha(M4 / f) for f in RTL),
            "m4_json_sha256": sha(out / "m4.json"), "pack_sec": round(time.time() - t0, 1)}
    (out / "pack_info.json").write_text(json.dumps(info, indent=1))
    return info


def do_vbuild(pack):
    """Verilator build of an existing pack directory (one binary per pack, reused by every run)"""
    out = Path(pack).resolve()
    info = json.loads((out / "pack_info.json").read_text())
    assert sha(out / "m4.json") == info["m4_json_sha256"], "pack changed since it was registered"
    mj = json.loads((out / "m4.json").read_text())
    src = out / "src"
    prm = mj["params"]
    ra = max(1, (prm["REG_DEPTH"] - 1).bit_length())
    t0 = time.time()
    runner = get_runner("verilator")
    runner.build(sources=[src / f for f in RTL + ["m4_tb.sv"]] + [out / "m4_pack.sv"], includes=[out], hdl_toplevel="m4_tb",
                 build_dir=out / "sim_build", parameters={"IN_BITS": 8 * prm["IN_W"], "RA_BITS": ra,
                                                          "WORD_BITS": 8 * prm["AW"], "LOGIT_BITS": prm["LOGIT_W"],
                                                          "N_PASS_TB": prm["N_PASS"]},
                 build_args=["-Wno-fatal", "-O3"], always=True, log_file=out / "build.log")
    info["vbuild_sec"] = round(time.time() - t0, 1)
    (out / "pack_info.json").write_text(json.dumps(info, indent=1))
    return info


def do_sim(pack, run, cfg):
    pack = Path(pack).resolve()
    info = json.loads((pack / "pack_info.json").read_text())
    mj = json.loads((pack / "m4.json").read_text())
    d = pack / "runs" / run
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    cfg = {"n_images": 1, "arrival": {"kind": "periodic", "rho": 1.0}, "stall": {"kind": "none"}, "restart": False,
           **cfg, "pack": str(pack), "export": info["export"], "report": str(d / "report.json"),
           "trace": str(d / "trace.txt"), "evlog": str(d / "evlog.txt")}
    (d / "cfg.json").write_text(json.dumps(cfg, indent=1))
    t0 = time.time()
    runner = get_runner("verilator")
    # the binary was built once by do_pack; a fresh runner needs the source lists build() would have set (cocotb 2.1)
    runner._sources, runner._verilog_sources, runner._vhdl_sources = [], [], []
    xml = runner.test(hdl_toplevel="m4_tb", hdl_toplevel_lang="verilog", test_module="test_m4_r4", build_dir=pack / "sim_build", test_dir=d,
                      plusargs=[f"+TRACE={d / 'trace.txt'}", f"+EVLOG={d / 'evlog.txt'}"],
                      extra_env={"M4_CFG": str(d / "cfg.json"), "PYTHONPATH": os.pathsep.join(sys.path)},
                      results_xml=str(d / "results.xml"), log_file=d / "sim.log")
    _, failed = get_results(xml)
    rep = json.loads((d / "report.json").read_text()) if (d / "report.json").exists() else {}
    imgs = rep.get("images", [])
    res = {"pack": pack.name, "run": run, "export": mj["export"], "tf": mj["tf"], "stem_mode": mj["stem_mode"],
           "buffers": mj.get("buffers", 2), "stem": mj["stem"], "KS": mj["KS"], "n_tiles": mj["n_tiles"],
           "input_shape": mj["input_shape"], "arrival": cfg["arrival"], "stall": cfg["stall"],
           "pass": failed == 0 and bool(imgs) and bool(rep.get("pass")), "images": len(imgs),
           "restart": rep.get("restart"), "cycles": [r["cyc_frame"] for r in imgs], "per_image": imgs,
           "seconds": round(time.time() - t0, 1)}
    (d / "summary.json").write_text(json.dumps(res, indent=1))
    if (d / "trace.txt").exists():
        (d / "trace.txt").unlink()  # the checks are in report.json; traces are large
    return res


def do_clean(pack, n=2):
    pack = Path(pack).resolve()
    r = do_sim(pack, "clean", {"n_images": n, "restart": True})
    mj = json.loads((pack / "m4.json").read_text())
    summ = {**r, "export": mj["export"], "stem_mode": mj["stem_mode"], "tf": mj["tf"], "n_tiles": mj["n_tiles"],
            "stem": mj["stem"], "KS": mj["KS"], "input_shape": mj["input_shape"], "params": mj["params"]}
    (pack / "summary.json").write_text(json.dumps(summ, indent=1))
    return summ


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sp = p.add_subparsers(dest="cmd", required=True)
    a1 = sp.add_parser("pack")
    a1.add_argument("--export", required=True)
    a1.add_argument("--tf", type=int, required=True)
    a1.add_argument("--mode", choices=["tile", "full"], default="tile")
    a1.add_argument("--buffers", type=int, default=2)
    a1.add_argument("--out", required=True)
    a1.add_argument("--lb_rows", type=int, default=4)
    a2 = sp.add_parser("sim")
    a2.add_argument("--pack", required=True)
    a2.add_argument("--run", required=True)
    a2.add_argument("--cfg", default="{}")
    a4 = sp.add_parser("vbuild")
    a4.add_argument("--pack", required=True)
    a3 = sp.add_parser("clean")
    a3.add_argument("--pack", required=True)
    a3.add_argument("--n", type=int, default=2)
    a = p.parse_args()
    if a.cmd == "pack":
        print(json.dumps(do_pack(a.export, a.tf, a.mode, a.buffers, a.out, a.lb_rows)))
        sys.exit(0)
    if a.cmd == "vbuild":
        print(json.dumps(do_vbuild(a.pack)))
        sys.exit(0)
    r = do_sim(a.pack, a.run, json.loads(a.cfg)) if a.cmd == "sim" else do_clean(a.pack, a.n)
    print(json.dumps({k: r[k] for k in ("pack", "run", "pass", "cycles", "seconds")}))
    sys.exit(0 if r["pass"] else 1)
