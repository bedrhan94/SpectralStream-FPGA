#!/usr/bin/env bash
# Links the Quartus Prime Pro tools used by the hardware scripts into one directory ($SS_QBIN).
#
#   source env.sh && bash hardware/make_qbin.sh <quartus install root>
#
# <quartus install root> is the folder that contains quartus/, qsys/ and syscon/. Compile and programming tools are
# taken from quartus/bin64 or quartus/bin, IP generation from qsys/bin, System Console from syscon/bin.
set -euo pipefail
root=${1:?usage: make_qbin.sh <quartus install root>}
: "${SS_QBIN:?source env.sh first}"
mkdir -p "$SS_QBIN"
missing=0
for t in quartus_sh quartus_syn quartus_fit quartus_sta quartus_asm quartus_pow quartus_cdb quartus_pgm jtagconfig \
         ip-deploy qsys-generate system-console; do
    case $t in
        ip-deploy|qsys-generate) dirs="qsys/bin" ;;
        system-console) dirs="syscon/bin" ;;
        *) dirs="quartus/bin64 quartus/bin" ;;
    esac
    found=""
    for d in $dirs; do
        [[ -x $root/$d/$t ]] && { found=$root/$d/$t; break; }
    done
    if [[ -n $found ]]; then
        ln -sfn "$found" "$SS_QBIN/$t"
    else
        echo "not found: $t (looked in: $dirs)" >&2
        missing=1
    fi
done
echo "Quartus tools linked in $SS_QBIN"
exit $missing
