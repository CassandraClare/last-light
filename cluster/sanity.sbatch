#!/bin/bash
#SBATCH --job-name=sanity
#SBATCH --output=%x_%j.out
#SBATCH --partition=Teaching
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=48G
#SBATCH --gres=gpu:nvidia_rtx_a6000:1
# Sanity check of the steering set-up (steer_sanity.py). No free runs.
set -u
cd "$HOME/quiet-world"
export HF_HOME="$HOME/gender-gate/hf" HF_HUB_OFFLINE=1 PYTHONUTF8=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=$HOME/gender-gate/.ct_env/bin/python
$PY test_steer.py > /dev/null || { echo "FAILED tests"; exit 1; }
nvidia-smi --query-gpu=name,memory.total --format=csv; md5sum steer_*.py run_order.py report_order.py PREREG_STEER.md
echo "== run $(date)"
$PY -W ignore steer_sanity.py --out runs/steer_sanity || { echo "FAILED run"; exit 1; }
echo "== done $(date) ok=1"
