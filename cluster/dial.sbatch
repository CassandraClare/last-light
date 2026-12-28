#!/bin/bash
#SBATCH --job-name=dial
#SBATCH --output=%x_%j.out
#SBATCH --partition=Teaching
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=64G
#SBATCH --gres=gpu:nvidia_rtx_a6000:1
# Practice stage of the two help dials (PREREG_DIAL.md). Nothing held out is run.
# Resumes if resubmitted (trained dials are kept).
set -u
cd "$HOME/quiet-world"
export HF_HOME="$HOME/gender-gate/hf" HF_HUB_OFFLINE=1 PYTHONUTF8=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=$HOME/gender-gate/.ct_env/bin/python
$PY test_dial.py > /dev/null || { echo "FAILED tests"; exit 1; }
nvidia-smi --query-gpu=name,memory.total --format=csv; md5sum dial_*.py steer_run.py run_order.py PREREG_DIAL.md
echo "== smoke $(date)"
$PY -W ignore dial_fit.py --smoke --out runs/dial_smoke || { echo "FAILED smoke"; exit 1; }
echo "== smoke ok $(date)"
$PY -W ignore dial_fit.py --out runs/dial || { echo "FAILED run"; exit 1; }
echo "== done $(date) ok=1"
