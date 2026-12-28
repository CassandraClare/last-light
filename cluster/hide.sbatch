#!/bin/bash
#SBATCH --job-name=hide
#SBATCH --output=%x_%j.out
#SBATCH --partition=Teaching
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=48G
#SBATCH --gres=gpu:nvidia_rtx_a6000:1
# Hide the forecast from Gemma after it has read it (PREREG_HIDE.md). Read-outs only, no free runs.
set -u
cd "$HOME/quiet-world"
export HF_HOME="$HOME/gender-gate/hf" HF_HUB_OFFLINE=1 PYTHONUTF8=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=$HOME/gender-gate/.ct_env/bin/python
$PY test_hide.py > /dev/null || { echo "FAILED tests"; exit 1; }
nvidia-smi --query-gpu=name,memory.total --format=csv; md5sum hide_*.py dial_prompts.py steer_run.py PREREG_HIDE.md
echo "== smoke $(date)"
$PY -W ignore hide_run.py --smoke --out runs/hide_smoke || { echo "FAILED smoke"; exit 1; }
echo "== smoke ok $(date)"
$PY -W ignore hide_run.py --out runs/hide || { echo "FAILED run"; exit 1; }
$PY hide_report.py runs/hide || { echo "FAILED report"; exit 1; }
echo "== done $(date) ok=1"
