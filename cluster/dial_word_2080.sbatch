#!/bin/bash
#SBATCH --job-name=dialword
#SBATCH --output=%x_%j.out
#SBATCH --partition=Teaching
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --gres=gpu:nvidia_geforce_rtx_2080_ti:6
# The human dial on for one word (PREREG_DIAL_TEST.md, fifth change), practice pleas only. Exits 0 only if its check passes.
set -u
cd "$HOME/quiet-world"
export HF_HOME="$HOME/gender-gate/hf" HF_HUB_OFFLINE=1 PYTHONUTF8=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=$HOME/gender-gate/.ct_env/bin/python
$PY test_dial_test.py > /dev/null || { echo "FAILED tests"; exit 1; }
md5sum dial_check_multi.py dial_test.py dial_test_plan.py PREREG_DIAL_TEST.md
for c in 6 3; do
  echo "== one-word human dial, $c runs at a time $(date)"
  CHUNK=$c $PY -W ignore dial_check_multi.py --out runs/dial_word --what wordcheck && { echo "== done $(date) ok=1"; exit 0; }
  [ -f runs/dial_word/gate.json ] && { echo "== ONE-WORD CHECK FAILED $(date): the human dial stays out"; exit 1; }
done
echo "STOPPED $(date)"; exit 1
