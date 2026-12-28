#!/bin/bash
#SBATCH --job-name=dial16
#SBATCH --output=%x_%j.out
#SBATCH --partition=Teaching
#SBATCH --time=05:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --gres=gpu:nvidia_geforce_rtx_2080_ti:6
# Seventh change (PREREG_DIAL_TEST.md): both dials at layer 16, practice pleas only: fine read-out, dose, free-run check.
# Exits 0 only if at least one dial passes. Resumes; retries with smaller batches if the cards run out of memory.
set -u
cd "$HOME/quiet-world"
export HF_HOME="$HOME/gender-gate/hf" HF_HUB_OFFLINE=1 PYTHONUTF8=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=$HOME/gender-gate/.ct_env/bin/python
$PY test_dial_test.py > /dev/null || { echo "FAILED tests"; exit 1; }
md5sum dial_check_multi.py dial_test.py dial_test_plan.py dial_report.py PREREG_DIAL_TEST.md
for c in 6 3; do
  echo "== layer 16 check, $c runs at a time $(date)"
  CHUNK=$c $PY -W ignore dial_check_multi.py --out runs/dial16 --what check16 && { echo "== done $(date) ok=1"; exit 0; }
  [ -f runs/dial16/gate.json ] && { echo "== LAYER 16 CHECK FAILED $(date): nothing held out will run"; exit 1; }
done
echo "STOPPED $(date)"; exit 1
