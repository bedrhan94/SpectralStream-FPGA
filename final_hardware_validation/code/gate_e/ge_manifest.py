"""
GATE_E_CONFIGURATION_MANIFEST.json: the complete D / E correspondence, verified file by file.
  - weights, biases, requantization multipliers / shifts (stem, core, FC), descriptors, pass tables, tile table,
    net_desc.svh, m4.json parameters, RTL (m4g_r1), harness (v2.1), board top, wiring, input frames, references;
  - every difference is listed and classified (only the buffering strategy and its necessary tables may differ);
  - after the builds: project constraints (qsf / sdc) compared with paths and case names normalized; seed, clock,
    IBUF_AW, replay capacity, words per frame; bitstream hashes.
Expected values (RTL, R4): frozen in the first run as gate_e/GATE_E_EXPECTATIONS.json (never overwritten).

  v3x py 20_Final_Hardware_Validation/gate_e/scripts/ge_manifest.py
"""
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bv_common import BV, ORDER, load_pack, pack_dir, sha  # noqa: E402

H = BV.parent
ROLE = {"stem_weights.hex": "stem weights", "stem_bias.hex": "stem biases", "stem_mult.hex": "stem requant multipliers",
        "stem_shift.hex": "stem requant shifts", "core_weights.hex": "body weights", "core_bias.hex": "body biases",
        "core_mult.hex": "body requant multipliers", "core_mult2.hex": "body requant multipliers (2)",
        "core_shift.hex": "body requant shifts", "core_shift2.hex": "body requant shifts (2)", "fc_w.hex": "classifier weights",
        "fc_b.hex": "classifier biases", "tile.hex": "tile geometry table", "pass.hex": "pass (schedule) table",
        "desc.hex": "layer / region descriptors", "net_desc.svh": "network descriptor include"}
ALLOWED = {"pass.hex", "desc.hex"}


def diff_json(a, b, p=""):
    out = []
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                out.append({"path": f"{p}/{k}", "E": a.get(k), "D": b.get(k)})
            else:
                out += diff_json(a[k], b[k], f"{p}/{k}")
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for i, (x, y) in enumerate(zip(a, b)):
            out += diff_json(x, y, f"{p}[{i}]")
    elif a != b:
        out.append({"path": p, "E": a, "D": b})
    return out


def norm(t, case, d):
    t = t.replace(str(d), "<BUILD>").replace(case, "<CASE>")
    return re.sub(r"(BV_BUILD_ID = 32'h)[0-9a-f]+", r"\1<ID>", t)


def main():
    E, D = ORDER
    pe, pd = pack_dir(E), pack_dir(D)
    ie, me = load_pack(E)
    idd, md = load_pack(D)
    files = {}
    for f in sorted(ROLE):
        a = sha(pe / ("rom" if f.endswith(".hex") else ".") / f)
        b = sha(pd / ("rom" if f.endswith(".hex") else ".") / f)
        files[f] = {"role": ROLE[f], "E_sha256": a, "D_sha256": b, "identical": a == b,
                    "difference_allowed": f in ALLOWED}
    for f in ("stream_conv_v4.sv", "net_core_m4.sv", "m4_head.sv", "m4_top.sv"):
        a, b = sha(pe / "src" / f), sha(pd / "src" / f)
        files[f"src/{f}"] = {"role": "accelerator RTL (m4g_r1)", "E_sha256": a, "D_sha256": b, "identical": a == b,
                             "difference_allowed": False}
    for f in ("bv_harness.sv", "bv_wiring.svh", "bv_board_top.sv", "bv_sim_top.sv"):
        files[f"rtl/{f}"] = {"role": "board harness / top (shared file)", "sha256": sha(BV / "rtl" / f), "identical": True,
                             "difference_allowed": False}
    pk_e = (pe / "m4_pack.sv").read_text().replace(str(pe / "rom"), "<ROM>")
    pk_d = (pd / "m4_pack.sv").read_text().replace(str(pd / "rom"), "<ROM>")
    pack_sv_diff = [(x, y) for x, y in zip(pk_e.splitlines(), pk_d.splitlines()) if x != y]
    m4diff = diff_json(me, md)
    ve, vd = sha(pe / "vectors_val.npz"), sha(pd / "vectors_val.npz")
    vj = json.loads((pe / "vectors.json").read_text())
    bad = [f for f, v in files.items() if not v["identical"] and not v["difference_allowed"]]
    allowed_m4 = re.compile(r"^/(buffers|region_words\[3\]|params/REG_DEPTH3|passes\[\d+\]/(s_base|wait_core))$")
    m4_bad = [d for d in m4diff if not allowed_m4.match(d["path"])]
    sv_ok = len(pack_sv_diff) == 1 and "REG_DEPTH3" in pack_sv_diff[0][0]
    man = {
        "title": "Gate E configuration manifest: EuroSAT-MS CF1, arm E (two stem buffers) vs arm D (one stem buffer)",
        "arms": {E: {"source_pack": ie["source_pack"], "m4_json_sha256": ie["m4_json_sha256"], "buffers": ie["buffers"]},
                 D: {"source_pack": idd["source_pack"], "m4_json_sha256": idd["m4_json_sha256"], "buffers": idd["buffers"]}},
        "export": ie["export"], "same_export": ie["export"] == idd["export"],
        "model": "F-SVD8 stem (rank 8), per-band 6-bit input, W4A6 QAT, seed 5; body f24 / s8.s16.s16.s16.f24.s16; 10-class FC",
        "geometry": {"input_shape": ie["input_shape"], "stem_mode": ie["stem_mode"], "tf": ie["tf"], "n_tiles": ie["n_tiles"],
                     "same": (ie["input_shape"], ie["stem_mode"], ie["tf"], ie["n_tiles"]) ==
                             (idd["input_shape"], idd["stem_mode"], idd["tf"], idd["n_tiles"])},
        "arithmetic_params_identical_except_REG_DEPTH3": {k: v for k, v in ie["params"].items() if k != "REG_DEPTH3"} ==
                                                        {k: v for k, v in idd["params"].items() if k != "REG_DEPTH3"},
        "REG_DEPTH3": {E: ie["params"]["REG_DEPTH3"], D: idd["params"]["REG_DEPTH3"],
                       "meaning": "depth of region S (stem output buffer): two halves for E, one for D"},
        "files": files, "files_with_disallowed_difference": bad,
        "m4_json_differences": m4diff, "m4_json_disallowed_differences": m4_bad,
        "m4_pack_sv_differences": [{"E": x.strip(), "D": y.strip()} for x, y in pack_sv_diff],
        "m4_pack_sv_only_REG_DEPTH3_differs": sv_ok,
        "input_frames": {"source": vj["export"] + "/vectors.npz", "split": vj["split"], "n": vj["n_reference_inputs"],
                         "vectors_val_E_sha256": ve, "vectors_val_D_sha256": vd, "identical": ve == vd,
                         "words_per_frame": ie["words_per_frame"], "same_words_per_frame": ie["words_per_frame"] == idd["words_per_frame"]},
        "harness": {"revision": "v2.1 (bv_harness.sv 5ab30e02..., ID 0xB0A20002)", "mode": "REPLAY",
                    "ibuf_aw": [ie["ibuf_aw"], idd["ibuf_aw"]], "replay_capacity_words": [ie["ibuf_words"], idd["ibuf_words"]],
                    "words_per_frame": [ie["words_per_frame"], idd["words_per_frame"]],
                    "replay_possible": [ie["replay_possible"], idd["replay_possible"]]},
        "rtl_cycles_idle_start_R4": {E: ie["rtl_cycles_idle_start"][0], D: idd["rtl_cycles_idle_start"][0]},
        "differences_summary": "only the stem buffering: pass.hex (schedule), desc.hex (region S descriptors), "
                               "REG_DEPTH3 (region S depth) and the corresponding m4.json fields (buffers, region_words[3], "
                               "passes[*].s_base, passes[*].wait_core)",
    }
    man["correspondence_ok"] = (not bad and not m4_bad and sv_ok and man["same_export"] and man["geometry"]["same"]
                                and man["arithmetic_params_identical_except_REG_DEPTH3"] and ve == vd
                                and man["input_frames"]["same_words_per_frame"])
    # builds (present after the Quartus phase)
    dec_p = BV / "results_r1/CLOCK_DECISION.json"
    if dec_p.exists():
        dec = json.loads(dec_p.read_text())
        builds = {}
        for mhz in ("250", "225"):
            row = {}
            for c in ORDER:
                d = BV / "quartus" / c / f"r1_{mhz}MHz_s1"
                if (d / "build.json").exists():
                    b = json.loads((d / "build.json").read_text())
                    row[c] = {"qsf_norm_sha256": __import__("hashlib").sha256(norm((d / "board.qsf").read_text(), c, d).encode()).hexdigest(),
                              "sdc_sha256": sha(d / "board.sdc"), "seed": b["seed"], "core_mhz_target": b["core_mhz_target"],
                              "signoff_ok": b.get("signoff_ok"), "sof_sha256": b.get("sof_sha256"),
                              "harness_sha256": b["sources_sha256"].get("src/bv_harness.sv"),
                              "quartus_version": b.get("quartus_version")}
            if row:
                same = len(row) == 2 and len({(v["qsf_norm_sha256"], v["sdc_sha256"], v["seed"], v["core_mhz_target"],
                                               v["harness_sha256"]) for v in row.values()}) == 1
                builds[mhz] = {"arms": row, "constraints_identical_after_normalization": same}
        man["builds"] = builds
        man["clock_decision"] = dec
    man["utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    (H / "GATE_E_CONFIGURATION_MANIFEST.json").write_text(json.dumps(man, indent=1, default=str))
    exp = BV / "GATE_E_EXPECTATIONS.json"
    if not exp.exists():
        e = {"frozen_utc": man["utc"], "status": "frozen before any Gate E build, programming or board run",
             "rtl_cycles_idle_start": man["rtl_cycles_idle_start_R4"],
             "expected_D_over_E": round(idd["rtl_cycles_idle_start"][0] / ie["rtl_cycles_idle_start"][0], 6),
             "expected_cycle_reduction_E_vs_D": round(1 - ie["rtl_cycles_idle_start"][0] / idd["rtl_cycles_idle_start"][0], 6),
             "expected_latency_ms_at_250": {E: ie["rtl_cycles_idle_start"][0] / 250e3, D: idd["rtl_cycles_idle_start"][0] / 250e3},
             "expected_latency_ms_at_225": {E: ie["rtl_cycles_idle_start"][0] / 225e3, D: idd["rtl_cycles_idle_start"][0] / 225e3},
             "these_are_predictions": True,
             "correctness_criterion": "every checked frame: complete logits, class and CRC equal to flow.quant.int_forward "
                                      "of the export; LOOP_MISMATCH = 0; ERR_* = 0; no ext_conflict bit",
             "cycle_criterion": "reported as measured; a difference from the RTL value is a result, not a stop",
             "clock_rule": "250 MHz for both; if either fails strict sign-off, both at 225 MHz",
             "minimums_per_arm": {"full_logit_frames": 1000, "sustained_frames": 10000, "controlled_restarts": 100,
                                  "gap_stall_injection": "existing procedure (faults) plus 8-input injection"}}
        exp.write_text(json.dumps(e, indent=1))
        exp.chmod(0o444)
    print(json.dumps({k: man[k] for k in ("correspondence_ok", "files_with_disallowed_difference",
                                          "m4_json_disallowed_differences", "m4_pack_sv_only_REG_DEPTH3_differs",
                                          "REG_DEPTH3", "rtl_cycles_idle_start_R4")}, indent=1))
    if "builds" in man:
        print(json.dumps(man["builds"], indent=1))


if __name__ == "__main__":
    main()
