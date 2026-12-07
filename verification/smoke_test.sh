#!/usr/bin/env bash
# Lightweight release check: no dataset download, no training, no Quartus, no board.
#
#   verification/smoke_test.sh            (needs Python with requirements.txt, Verilator 5.x on PATH)
#
# 1. byte-compiles every Python file of the repository;
# 2. rebuilds the m4g reference RTL from rtl/m4g_r1 and the recorded diff (sha256 checked);
# 3. regenerates the synthetic 3-band 32 x 32 test network (random weights, fixed seed) and compares its integer
#    model with the recorded digest;
# 4. packs it for m4g_r1 and runs two Verilator + cocotb simulations against the integer reference (full stem map
#    with 1 tile; tile-aware streaming with 9 tiles and all-maximum inputs), each with random input gaps, stem-writer
#    stalls and a mid-frame restart, and compares the frame cycle counts with the recorded verification matrix; the
#    first case is repeated with the rebuilt m4g reference (normal operation is identical in both revisions);
# 5. checks the tiled software reference against the untiled integer network for image sizes that are not
#    multiples of 4.
# Outputs go to $SS_WORK/smoke (default ./work/smoke).
set -euo pipefail
ROOT=$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)
# shellcheck source=../env.sh
source "$ROOT/env.sh" v3
export PYTHONPYCACHEPREFIX="$SS_WORK/pycache"
PY=$SATX_PY
OUT=$SS_WORK/smoke
rm -rf "$OUT"
mkdir -p "$OUT"
cd "$ROOT"

echo "[1/5] byte-compile"
"$PY" -m compileall -q flow software spectral rtl hardware scripts verification > "$OUT/compileall.log"

echo "[2/5] m4g reference RTL"
"$PY" scripts/make_m4g_reference.py

echo "[3/5] synthetic test network"
"$PY" scripts/make_synthetic_cd.py --c 3 --h 32 --out "$OUT/syn_3x32" > "$OUT/syn_3x32.log"
"$PY" verification/check_synthetic.py "$OUT/syn_3x32" \
    7d9aedfe4940ef28626ded9bea9c1fef4703a550aa8efb8be21012400bd72f5c \
    f9e4d523bfa661f13581f5c15e8c56d69fcf5ddcf8f8a051a152e98b5f0ec1c4

echo "[4/5] RTL simulation (m4g_r1, Verilator + cocotb)"
"$PY" rtl/m4g_r1/run_m4.py --export "$OUT/syn_3x32" --tf 8 --stem_mode full --n 2 --gap 0.2 --stall 0.2 \
    --tag smoke > "$OUT/rtl_full_tf8.log" 2>&1 || true
"$PY" rtl/m4g_r1/run_m4.py --export "$OUT/syn_3x32" --tf 3 --stem_mode tile --n 2 --gap 0.2 --stall 0.2 \
    --pattern allmax --tag smoke > "$OUT/rtl_tile_tf3_allmax.log" 2>&1 || true
"$PY" "$SATX_V3_ROOT/00_Freeze_M4G/rtl/m4g/run_m4.py" --export "$OUT/syn_3x32" --tf 8 --stem_mode full --n 2 \
    --gap 0.2 --stall 0.2 --tag smoke_m4g > "$OUT/rtl_m4g_full_tf8.log" 2>&1 || true
"$PY" verification/check_rtl.py "$SATX_V3_ROOT/03_RTL/sim/m4/smoke" \
    "syn_3x32_full_tf8=207830,207830" "syn_3x32_tile_tf3_allmax=596310,553116"
"$PY" verification/check_rtl.py "$SATX_V3_ROOT/03_RTL/sim/m4/smoke_m4g" "syn_3x32_full_tf8=207830,207830"
echo "[5/5] tiled software reference, image sizes not divisible by 4"
"$PY" verification/check_tiled_ref_sizes.py "$OUT/syn_3x32" > "$OUT/tiled_ref_sizes.log" \
    || { cat "$OUT/tiled_ref_sizes.log"; exit 1; }
echo "smoke test passed"
