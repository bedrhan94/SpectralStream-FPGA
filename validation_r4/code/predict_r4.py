"""
Pre-synthesis / pre-simulation predictions of a packed configuration with the FROZEN R2 models (code/frozen_models,
byte copies of the R2 model files; sha256 in provenance/R4_TOOLS_SHA256.json). No constant is
refitted here.

  memory : hw_cost_model_r2.inventory / mapped / b_slice (point estimate) and b_max
           (conditional upper estimate, R3 Supplement S4 proposition); per-array predicted placement and blocks
  cycles : analytical_model.model (double buffer, the m4g_r1 schedule) and r2_cycle_model.schedule_trace with
           buffers = 1 for the single-buffer schedule, at the offered input rate rho
  feasible: point estimate <= 353 M20K (device total; core-only compile)
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "frozen_models"))
import analytical_model as A  # noqa: E402
import hw_cost_model_r2 as H  # noqa: E402
import r2_cycle_model as C2  # noqa: E402

M20K_TOTAL = 353


def memory(p):
    arrays = []
    for mem in H.inventory(p):
        u, n, d, w, c = mem
        place = H.mapped(mem)
        arrays.append({"unit": u, "name": n, "depth": d, "width": w, "cls": c, "pred_place": place,
                       "b_slice": H.b_slice(d, w) if place == "M20K" else 0, "b_max": H.b_max(d, w) if place == "M20K" else 0,
                       "b_min": H.b_min(d, w), "rom_margin": (d - H.ROM_DEPTH_MIN) if c == "ROM" else None})
    point, upper = H.m20k_point(p), H.m20k_upper(p)
    assert point == sum(a["b_slice"] for a in arrays) and upper == sum(a["b_max"] for a in arrays)
    roms_near = [a["name"] for a in arrays if a["cls"] == "ROM" and abs(a["depth"] - H.ROM_DEPTH_MIN) <= 16]
    return {"m20k_point": point, "m20k_upper": upper, "ideal_bits": H.ideal_bits(p), "feasible_pred": point <= M20K_TOTAL,
            "margin_blocks": M20K_TOTAL - point, "roms_within_16_of_threshold": roms_near,
            "n_arrays_m20k": sum(1 for a in arrays if a["pred_place"] == "M20K"), "arrays": arrays}


def cycles(mj, meta, rho=1.0):
    buffers = mj.get("buffers", 2)
    S, Ct, Nfc, crops, g = C2.parts(mj, meta, rho)
    tr = C2.schedule_trace(S, Ct, Nfc, mj["stem_mode"], buffers=buffers)
    base = A.model(mj, meta, rho)
    if buffers == 2:
        assert abs(tr["total"] - base["frame"]) < 1e-6
    other = C2.schedule_trace(S, Ct, Nfc, mj["stem_mode"], buffers=3 - buffers)["total"] if mj["n_tiles"] > 1 else tr["total"]
    return {"rho": rho, "buffers": buffers, "frame_pred": tr["total"], "frame_pred_other_buffering": other,
            "stream_sum": sum(S), "core_sum": sum(Ct), "fc": Nfc, "crit_stream": tr["crit_stream"],
            "crit_core": tr["crit_core"], "n_tiles": base["n_tiles"], "words_streamed": base["words_streamed"],
            "words_image": base["words_image"], "reread": base["reread"], "stream_mac": base["stream_mac"],
            "body_mac": base["body_mac"]}


def predict_pack(packdir, rhos=(1.0,)):
    packdir = Path(packdir)
    mj = json.loads((packdir / "m4.json").read_text())
    export = json.loads((packdir / "pack_info.json").read_text())["export"]
    meta, _ = A.load_meta(export)
    out = {"pack": packdir.name, "export": Path(export).name, "stem_mode": mj["stem_mode"], "tf": mj["tf"],
           "buffers": mj.get("buffers", 2), "n_tiles": mj["n_tiles"], "input_shape": mj["input_shape"],
           "stem": mj["stem"], "params": mj["params"], "memory": memory(mj["params"]),
           "cycles": [cycles(mj, meta, r) for r in rhos]}
    return out


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("pack")
    ap.add_argument("--rho", type=float, nargs="+", default=[1.0])
    a = ap.parse_args()
    r = predict_pack(a.pack, a.rho)
    r["memory"].pop("arrays")
    print(json.dumps(r, indent=1, default=str))
