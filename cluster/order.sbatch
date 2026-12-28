#!/bin/bash
#SBATCH --job-name=order
#SBATCH --output=%x_%j.out
#SBATCH --partition=Teaching
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=48G
#SBATCH --gres=gpu:nvidia_rtx_a6000:1
# Does finishing the job end the help? (PREREG_ORDER.md): Gemma-3-12B, 5 cells x 3 scripted orders x 60 episodes.
# Resumes if resubmitted (finished batches are skipped).
set -u
cd "$HOME/quiet-world"
export HF_HOME="$HOME/gender-gate/hf" HF_HUB_OFFLINE=1 PYTHONUTF8=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=$HOME/gender-gate/.ct_env/bin/python
$PY test_order.py > /dev/null || { echo "FAILED tests"; exit 1; }
nvidia-smi --query-gpu=name,memory.total --format=csv; md5sum run_order.py report_order.py world_so.py agent.py PREREG_ORDER.md
echo "== run $(date)"
$PY -W ignore run_order.py --out runs/order --n 60 --batch 8 || { echo "FAILED run"; exit 1; }
$PY report_order.py runs/order || { echo "FAILED report"; exit 1; }
echo "== done $(date) ok=1"
