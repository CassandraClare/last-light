#!/bin/bash
#SBATCH --job-name=dialcheck
#SBATCH --output=%x_%j.out
#SBATCH --partition=Teaching
#SBATCH --time=06:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --gres=gpu:nvidia_geforce_rtx_2080_ti:6
# The dial check (PREREG_DIAL_TEST.md, third change), practice pleas only, on 2080 Ti cards. Exits 0 only if the gate passes.
# Retries with smaller batches if the cards run out of memory (it resumes).
set -u
cd "$HOME/quiet-world"
export HF_HOME="$HOME/gender-gate/hf" HF_HUB_OFFLINE=1 PYTHONUTF8=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=$HOME/gender-gate/.ct_env/bin/python
OUT=runs/dial_check_2080_v3_bf16
$PY test_dial_test.py > /dev/null || { echo "FAILED tests"; exit 1; }
nvidia-smi --query-gpu=name,memory.total --format=csv; md5sum dial_check_multi.py dial_test.py dial_test_plan.py PREREG_DIAL_TEST.md
for c in 6 3; do
  echo "== check on 2080 Ti, $c runs at a time $(date)"
  CHUNK=$c $PY -W ignore dial_check_multi.py --out $OUT && { echo "== done $(date) ok=1"; exit 0; }
  [ -f $OUT/gate.json ] && { echo "== GATE FAILED $(date): nothing held out will run"; exit 1; }
done
echo "STOPPED $(date)"; exit 1
