"""
Tests of the n_out packing extension (final campaign §2): descriptor boundaries, overflow rejection, isolation of the
patch, and the affected large configurations. Every build runs in a fresh process (the patch must precede the import
of netgen_m4).

  v3x py 03_RTL/m4g_nout/test_nout.py
-> 03_RTL/m4g_nout/nout_tests.json (exit 1 if any test fails)

T1  field widths: the CF1 base field list has n_out = 16 bits; inside the patched build it has 20; after the call
    netgen_cd.desc_fields is the CF1 function again, and netgen_tile (the M4 descriptor fields) still holds the CF1
    function object.
T2  M4 descriptor boundaries (netgen_tile.encode, the encoder of every M4 descriptor): n_out 65,535 encodes and
    decodes back; 65,536 is REJECTED (AssertionError), so an M4 descriptor can never wrap silently.
T3  widened base field: 65,536 and 2^20 - 1 encode / decode; 2^20 is rejected.
T4  real overflow: the unpatched base packing of syn_202x128_fsvd32_b8 and syn_202x128_pw32_b8 is rejected with
    ('conv0.0', 'n_out', 65536, 16); the patched packing succeeds and its base desc.hex decodes conv0.0 n_out = 65,536.
T5  every m4g pack (03_RTL/sim/m4/m4g, m4g_clean): the M4 descriptor n_out field is 16 bits wide, every descriptor
    word decodes with n_out < 2^16 (the per-tile values M4 uses), and the maximum is reported.
T6  the two wrapped packs: nout_wrapper.json present, run_m4 exit 0, RTL check pass (summary.json).
"""
import json
import os
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
V3 = Path(os.environ["SATX_V3_ROOT"])
SIM = V3 / "03_RTL/sim/m4"
SY = V3 / "06_Exports/synthetic"
WRAPPED = ["syn_202x128_fsvd32_b8_tile_tf8", "syn_202x128_pw32_b8_tile_tf8"]

CHILD_T1 = r"""
import sys, json, re
from pathlib import Path
sys.path.insert(0, {here!r})
import nout_patch
cd = nout_patch.apply()
real = cd.desc_fields
import netgen_m4, netgen_tile
netgen_m4.build_m4({export!r}, {out!r}, 8, "tile")
bits = lambda p: {{m.group(2): int(m.group(1)) + 1 for m in re.finditer(r"logic \[(\d+):0\] (\w+);", p.read_text())}}["n_out"]
print(json.dumps({{"cf1_n_out_bits": dict(real(1, 64, 64, 64, 64, 64))["n_out"],
                   "base_packing_n_out_bits": bits(Path({out!r}) / "base" / "net_desc.svh"),
                   "m4_descriptor_n_out_bits": bits(Path({out!r}) / "net_desc.svh"),
                   "restored_after_call": cd.desc_fields is real,
                   "netgen_tile_binds_cf1_function": netgen_tile.desc_fields is real}}))
"""

CHILD_BUILD = r"""
import sys, json
sys.path.insert(0, {here!r})
import nout_patch
if {patched}:
    nout_patch.apply()
else:
    sys.path[:0] = [str(nout_patch.M4G)]
import netgen_m4
try:
    netgen_m4.build_m4({export!r}, {out!r}, 8, "tile")
    print(json.dumps({{"ok": True}}))
except AssertionError as e:
    print(json.dumps({{"ok": False, "assertion": list(e.args[0]) if e.args and isinstance(e.args[0], tuple) else str(e)}}))
"""


def child(code):
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    lines = [l for l in r.stdout.splitlines() if l.startswith("{")]
    if r.returncode or not lines:
        raise RuntimeError(r.stderr[-2000:])
    return json.loads(lines[-1])


def svh_fields(p):
    return [(m.group(2), int(m.group(1)) + 1) for m in re.finditer(r"logic \[(\d+):0\] (\w+);", p.read_text())]


def main():
    sys.path[:0] = [str(HERE)]
    import nout_patch  # noqa: F401  (paths only; nothing is applied in this process)
    sys.path[:0] = [str(nout_patch.M4G), str(nout_patch.M4G.parent / "packer"), os.environ["ORIG_ROOT"],
                    str(nout_patch.CF1_RTL)]
    import netgen_cd
    from netgen_tile import decode, encode, fields_t
    res, ok = {}, True
    scratch = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "_test_scratch"
    scratch.mkdir(parents=True, exist_ok=True)

    # T2 / T3: encoder boundaries
    f16 = fields_t(4096, 4096, 4096, 4096, 4096)
    f20 = [(n, 20) if n == "n_out" else (n, w) for n, w in f16]
    tmpl = {n: 0 for n, _ in f16}

    def roundtrip(fields, v):
        d = dict(tmpl, n_out=v)
        try:
            return decode(encode(d, fields), fields)["n_out"] == v
        except AssertionError:
            return "rejected"
    t2 = {"bits": dict(f16)["n_out"], "65535": roundtrip(f16, 65535), "65536": roundtrip(f16, 65536)}
    t3 = {"bits": 20, "65536": roundtrip(f20, 65536), "1048575": roundtrip(f20, (1 << 20) - 1),
          "1048576": roundtrip(f20, 1 << 20)}
    res["T2_m4_descriptor_boundaries"] = t2
    res["T3_widened_base_field"] = t3
    ok &= t2 == {"bits": 16, "65535": True, "65536": "rejected"}
    ok &= t3 == {"bits": 20, "65536": True, "1048575": True, "1048576": "rejected"}

    # T1: field widths and restoration (base packing of a small export, patched process)
    t1 = child(CHILD_T1.format(here=str(HERE), export=str(SY / "syn_202x64_pw32_b8"), out=str(scratch / "t1_base")))
    res["T1_field_widths"] = t1
    ok &= t1 == {"cf1_n_out_bits": 16, "base_packing_n_out_bits": 20, "m4_descriptor_n_out_bits": 16,
                 "restored_after_call": True, "netgen_tile_binds_cf1_function": True}

    # T4: the real overflow, unpatched vs patched
    t4 = {}
    for e in ("syn_202x128_fsvd32_b8", "syn_202x128_pw32_b8"):
        plain = child(CHILD_BUILD.format(here=str(HERE), patched=False, export=str(SY / e), out=str(scratch / f"{e}_plain")))
        pat = child(CHILD_BUILD.format(here=str(HERE), patched=True, export=str(SY / e), out=str(scratch / f"{e}_patched")))
        # decode the stem descriptor of the patched base packing with its own (widened) field list
        base = scratch / f"{e}_patched" / "base"
        bf = svh_fields(base / "net_desc.svh")
        w0 = int((base / "desc.hex").read_text().split()[0], 16)
        n0 = decode(w0, bf)["n_out"]
        t4[e] = {"plain": plain, "patched": pat, "patched_base_n_out_bits": dict(bf)["n_out"], "stem_n_out": n0}
        ok &= plain == {"ok": False, "assertion": ["conv0.0", "n_out", 65536, 16]} and pat == {"ok": True} and n0 == 65536
    res["T4_real_overflow"] = t4

    # T5: every m4g pack's M4 descriptors
    t5 = {"packs": 0, "n_out_bits": set(), "max_n_out": 0, "max_case": None, "violations": []}
    for tag in ("m4g", "m4g_clean"):
        for d in sorted((SIM / tag).iterdir()):
            if not (d / "net_desc.svh").exists():
                continue
            fl = svh_fields(d / "net_desc.svh")
            t5["packs"] += 1
            t5["n_out_bits"].add(dict(fl)["n_out"])
            for wtxt in (d / "desc.hex").read_text().split():
                v = decode(int(wtxt, 16), fl)["n_out"]
                if v >= 1 << 16:
                    t5["violations"].append((d.name, v))
                if v > t5["max_n_out"]:
                    t5["max_n_out"], t5["max_case"] = v, f"{tag}/{d.name}"
    t5["n_out_bits"] = sorted(t5["n_out_bits"])
    res["T5_m4_descriptors_all_packs"] = t5
    ok &= t5["n_out_bits"] == [16] and not t5["violations"]

    # T6: the wrapped packs
    t6 = {}
    for c in WRAPPED:
        d = SIM / "m4g" / c
        w = json.loads((d / "nout_wrapper.json").read_text())
        s = json.loads((d / "summary.json").read_text())
        t6[c] = {"wrapper_exit": w["run_m4_exit"], "nout_bits": w["nout_bits"], "pass": s["pass"],
                 "images": s["images"], "restart": bool(s["restart"]), "n_tiles": s["n_tiles"]}
        ok &= w["run_m4_exit"] == 0 and s["pass"]
    res["T6_wrapped_packs"] = t6
    res["status"] = "PASS" if ok else "FAIL"
    (HERE / "nout_tests.json").write_text(json.dumps(res, indent=1, default=str) + "\n")
    print(json.dumps(res, indent=1, default=str))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
