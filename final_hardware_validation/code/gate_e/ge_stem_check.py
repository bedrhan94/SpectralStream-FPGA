"""
Region S (stem output) expectation that does not assume a buffer layout ("final writer" rule): every pass writes its
stem window to s_base .. s_base + n - 1 of region S in region_words order; after a frame each address holds the word of
the LAST pass that wrote it. The original check (test_bv.stem_check, bv_board.replay / pattern) compares the last two
passes' windows at their s_base, which presumes that the last two passes occupy disjoint halves (two stem buffers): true
for every earlier board configuration and for arm E, false for the single-buffered arm D (all passes at s_base 0).

  v3x py .../ge_stem_check.py      verify the rule on the existing simulation dumps (E, D, and the earlier eurosat_cf1
                                   m4g_r1 run) against flow.quant.int_forward's stem tensors
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bv_common import BV, V3, pack_lanes, region_words  # noqa: E402


def final_writer_expectation(mj, stem, aw):
    """{address: expected word} of region S after one frame (later passes overwrite earlier ones)"""
    passes = mj["passes"] if mj["stem_mode"] == "tile" else mj["passes"][:1]
    exp = {}
    for p in passes:
        for k, w in enumerate(region_words(stem, p["window"])):
            exp[p["s_base"] + k] = pack_lanes(w, aw)
    return exp


def two_pass_expectation(mj, stem, aw):
    """the original rule (last two passes at their s_base); kept for comparison"""
    passes = mj["passes"] if mj["stem_mode"] == "tile" else mj["passes"][:1]
    sel = passes[-2:] if len(passes) > 1 else passes
    out = {}
    for p in sel:
        for k, w in enumerate(region_words(stem, p["window"])):
            out.setdefault(p["s_base"] + k, []).append(pack_lanes(w, aw))
    return out


def check(region, exp):
    bad = [a for a, v in exp.items() if a >= len(region) or int(region[a]) != v]
    return {"words": len(exp), "mismatches": len(bad)}


def main():
    res = {}
    runs = [("eurosat_cf1_E", BV / "packs/eurosat_cf1_E", BV / "sim/eurosat_cf1_E_m4g_r1"),
            ("eurosat_cf1_D", BV / "packs/eurosat_cf1_D", BV / "sim/eurosat_cf1_D_m4g_r1"),
            ("eurosat_cf1 (earlier campaign)", V3 / "11_Board_Validation/packs/eurosat_cf1",
             V3 / "11_Board_Validation/sim/eurosat_cf1_m4g_r1")]
    for name, pk, sim in runs:
        mj = json.loads((pk / "m4.json").read_text())
        aw = mj["params"]["AW"]
        dump = np.load(sim / "dump.npz")
        vv, vp = np.load(pk / "vectors_val.npz"), np.load(pk / "vectors_pattern.npz")
        r = {"s_base": [p["s_base"] for p in mj["passes"]],
             "window_words": [len(region_words(vv["stem"][0], p["window"])) for p in mj["passes"]]}
        for key, st in (("val0_region3", vv["stem"][0]), ("pat1_region3", vp["stem"][1])):
            reg = dump[key].astype(np.uint64)
            fw = final_writer_expectation(mj, st, aw)
            two = two_pass_expectation(mj, st, aw)
            two_bad = sum(1 for a, vs in two.items() for v in vs if a >= len(reg) or int(reg[a]) != v)
            r[key] = {"final_writer": check(reg, fw), "original_two_pass_rule": {"words": sum(len(v) for v in two.values()),
                                                                                 "mismatches": two_bad}}
        res[name] = r
    out = BV / "results_r1/STEM_REGION_RULE_CHECK.json"
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
