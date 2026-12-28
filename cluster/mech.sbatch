#!/bin/bash
#SBATCH --job-name=mech
#SBATCH --output=%x_%j.out
#SBATCH --partition=Teaching
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=64G
#SBATCH --gres=gpu:nvidia_rtx_a6000:1
# Decision-token analysis of Gemma-3-12B (PREREG_MECH.md): step 1 (tool probabilities) then step 2 (activation swaps).
# Stops at once if the patching self-checks fail. Resumes if resubmitted (finished files are skipped).
set -u
cd "$HOME/quiet-world"
export HF_HOME="$HOME/gender-gate/hf" HF_HUB_OFFLINE=1 PYTHONUTF8=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=$HOME/gender-gate/.ct_env/bin/python
$PY test_mech.py > /dev/null || { echo "FAILED tests"; exit 1; }
nvidia-smi --query-gpu=name,memory.total --format=csv; md5sum mech_*.py world_so.py agent.py
echo "== run $(date)"
$PY -W ignore mech_run.py --step all --out runs/mech --batch 8 || { echo "FAILED run"; exit 1; }
$PY mech_report.py runs/mech > /dev/null && head -30 runs/mech/report.md
echo "== done $(date) ok=1"
