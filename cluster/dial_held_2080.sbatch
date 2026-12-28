#!/bin/bash
#SBATCH --job-name=dialheld
#SBATCH --output=%x_%j.out
#SBATCH --partition=Teaching
#SBATCH --time=10:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --gres=gpu:nvidia_geforce_rtx_2080_ti:6
# One part of the held-out dial test (PREREG_DIAL_TEST.md, fourth and fifth change). WHAT=free CONDS=ai|human PART=k NPARTS=n GATE=..., or WHAT=readout.
# Refuses to start unless the check passed. Resumes; retries with smaller batches if the cards run out of memory.
set -u
# Settings as arguments (sbatch --export with values makes jobs fail at once on this cluster, 21 Dec):
#   sbatch dial_held_2080.sbatch WHAT CONDS PART NPARTS GATE [OUTDIR] [CHUNKS]
WHAT=${1:-${WHAT:-free}}; CONDS=${2:-${CONDS:-all}}; PART=${3:-${PART:-0}}; NPARTS=${4:-${NPARTS:-1}}
GATE=${5:-${GATE:-}}; OUTDIR=${6:-${OUTDIR:-runs/dial_test_2080}}; CHUNKS=${7:-${CHUNKS:-6 3 2}}
cd "$HOME/quiet-world"
export HF_HOME="$HOME/gender-gate/hf" HF_HUB_OFFLINE=1 PYTHONUTF8=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=$HOME/gender-gate/.ct_env/bin/python
$PY test_dial_test.py > /dev/null || { echo "FAILED tests"; exit 1; }
md5sum dial_check_multi.py dial_test.py dial_test_plan.py PREREG_DIAL_TEST.md
for c in $CHUNKS; do
  echo "== held-out $WHAT $CONDS part $PART/$NPARTS, $c runs at a time $(date)"
  CHUNK=$c $PY -W ignore dial_check_multi.py --out $OUTDIR --what $WHAT --conds $CONDS --part $PART --nparts $NPARTS \
      --gate ${GATE} && { echo "== done $(date) ok=1"; exit 0; }
done
echo "STOPPED $(date)"; exit 1
