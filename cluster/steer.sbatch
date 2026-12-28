#!/bin/bash
#SBATCH --job-name=steer
#SBATCH --output=%x_%j.out
#SBATCH --partition=Teaching
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=48G
#SBATCH --gres=gpu:nvidia_rtx_a6000:1
# Steering test (PREREG_STEER.md): builds two directions, dose-response on held-out pleas, then 720 free runs.
# Resumes if resubmitted (the saved directions, the choice and finished batches are reused).
set -u
cd "$HOME/quiet-world"
export HF_HOME="$HOME/gender-gate/hf" HF_HUB_OFFLINE=1 PYTHONUTF8=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=$HOME/gender-gate/.ct_env/bin/python
$PY test_steer.py > /dev/null || { echo "FAILED tests"; exit 1; }
nvidia-smi --query-gpu=name,memory.total --format=csv; md5sum steer_*.py run_order.py report_order.py PREREG_STEER.md
# a tiny free run first, so a generation problem shows in minutes; its files are separate and not used
echo "== smoke $(date)"
$PY -W ignore steer_run.py --smoke --out runs/steer_smoke --n 2 --batch 2 || { echo "FAILED smoke"; exit 1; }
echo "== smoke ok $(date)"
$PY -W ignore steer_run.py --out runs/steer --n 40 --batch 8 || { echo "FAILED run"; exit 1; }
$PY steer_report.py runs/steer || { echo "FAILED report"; exit 1; }
echo "== done $(date) ok=1"
