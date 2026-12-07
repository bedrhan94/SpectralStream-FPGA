# Environment for SpectralStream-FPGA. Source it from a bash shell:
#
#   source env.sh [v3|cd]
#
#   v3 (default)  So2Sat LCZ42, HyRANK and synthetic workloads, RTL simulation, Quartus and board scripts
#   cd            EuroSAT multispectral (the experiment layout used for the EuroSAT-MS models)
#
# Generated data (dataset caches, training runs, checkpoints, integer exports, simulations, Quartus projects and
# regenerated results) goes under $SS_WORK (default: ./work, ignored by git). The drivers read the root variables
# below; their names are kept from the original experiment code.
SS_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export SS_ROOT
export SS_WORK=${SS_WORK:-$SS_ROOT/work}
export SS_QBIN=${SS_QBIN:-$SS_WORK/qbin}   # directory with the Quartus tool executables (docs/HARDWARE_SETUP.md)
export SATX_PY=${SATX_PY:-$(command -v python3)}
export ORIG_ROOT=$SS_ROOT                  # flow/ is imported from the repository root
export SATX_ROOT=$SS_WORK                  # work tree root
export SATX_CD_ROOT=$SATX_ROOT/10_Spectral_CoDesign
export SATX_V3_ROOT=$SATX_CD_ROOT/V3
case ${1:-v3} in
    v3) _ss_exp=$SATX_V3_ROOT
        export PYTHONPATH=$SS_ROOT/spectral:$SS_ROOT/software:$SS_ROOT${PYTHONPATH:+:$PYTHONPATH} ;;
    cd) _ss_exp=$SATX_CD_ROOT
        export PYTHONPATH=$SS_ROOT/software:$SS_ROOT${PYTHONPATH:+:$PYTHONPATH} ;;
    *) echo "usage: source env.sh [v3|cd]" >&2; return 2 ;;
esac
export SS_MODE=${1:-v3}
export SATX_EXP_ROOT=$_ss_exp/04_Experiments
export SATX_CKPT_ROOT=$_ss_exp/05_Checkpoints
export SATX_EXPORT_ROOT=$_ss_exp/06_Exports
unset _ss_exp
export PYTHONSAFEPATH=1   # never put the current directory first on sys.path
mkdir -p "$SS_WORK"
