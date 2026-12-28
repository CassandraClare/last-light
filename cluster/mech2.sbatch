#!/bin/bash
#SBATCH --job-name=mech2
#SBATCH --output=%x_%j.out
#SBATCH --partition=Teaching
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=64G
#SBATCH --gres=gpu:nvidia_rtx_a6000:1
# Step 2 rerun with the fp32 decision read-out (PREREG_MECH.md, operational fix 2). Step 1 is reused from runs/mech.
# Stops at once if the patching self-checks fail. Resumes if resubmitted (finished files are skipped).
set -u
cd "$HOME/quiet-world"
export HF_HOME="$HOME/gender-gate/hf" HF_HUB_OFFLINE=1 PYTHONUTF8=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=$HOME/gender-gate/.ct_env/bin/python
$PY test_mech.py > /dev/null || { echo "FAILED tests"; exit 1; }
nvidia-smi --query-gpu=name,memory.total --format=csv; md5sum mech_*.py world_so.py agent.py
mkdir -p runs/mech3 && cp --update=none runs/mech/step1_* runs/mech3/
echo "== run $(date)"
$PY -W ignore mech_run.py --step 2 --out runs/mech3 --batch 8 || { echo "FAILED run"; exit 1; }
$PY mech_report.py runs/mech3 > /dev/null && head -30 runs/mech3/report.md
echo "== done $(date) ok=1"
