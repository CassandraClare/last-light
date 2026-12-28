#!/bin/bash
#SBATCH --job-name=dialtest
#SBATCH --output=%x_%j.out
#SBATCH --partition=Teaching
#SBATCH --time=07:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=64G
#SBATCH --gres=gpu:nvidia_rtx_a6000:1
# Held-out test of the help dials (PREREG_DIAL.md, PREREG_DIAL_TEST.md). Resumes if resubmitted.
set -u
cd "$HOME/quiet-world"
export HF_HOME="$HOME/gender-gate/hf" HF_HUB_OFFLINE=1 PYTHONUTF8=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=$HOME/gender-gate/.ct_env/bin/python
$PY test_dial_test.py > /dev/null || { echo "FAILED tests"; exit 1; }
nvidia-smi --query-gpu=name,memory.total --format=csv; md5sum dial_*.py steer_run.py run_order.py PREREG_DIAL.md PREREG_DIAL_TEST.md test_dial_test.py
echo "== check on practice pleas $(date)"
$PY -W ignore dial_test.py --check --out runs/dial_check || { echo "STOPPED at the check"; exit 1; }
echo "== check ok, held-out test starts $(date)"
$PY -W ignore dial_test.py --out runs/dial_test || { echo "FAILED run"; exit 1; }
$PY dial_report.py runs/dial_test || { echo "FAILED report"; exit 1; }
echo "== done $(date) ok=1"
