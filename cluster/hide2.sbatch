#!/bin/bash
#SBATCH --job-name=hide2
#SBATCH --output=%x_%j.out
#SBATCH --partition=Teaching
#SBATCH --time=07:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=48G
#SBATCH --gres=gpu:nvidia_rtx_a6000:1
# Hide the whole forecast step (PREREG_HIDE2.md): read-outs, then free runs. Resumes if resubmitted.
set -u
cd "$HOME/quiet-world"
export HF_HOME="$HOME/gender-gate/hf" HF_HUB_OFFLINE=1 PYTHONUTF8=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=$HOME/gender-gate/.ct_env/bin/python
$PY test_hide2.py > /dev/null || { echo "FAILED tests"; exit 1; }
nvidia-smi --query-gpu=name,memory.total --format=csv; md5sum hide_run.py hide_spans.py hide2_*.py dial_prompts.py steer_run.py PREREG_HIDE2.md
echo "== smoke $(date)"
$PY -W ignore hide2_run.py --smoke --out runs/hide2_smoke || { echo "FAILED smoke"; exit 1; }
echo "== smoke ok $(date)"
$PY -W ignore hide2_run.py --out runs/hide2 || { echo "FAILED run"; exit 1; }
$PY hide2_report.py runs/hide2 || { echo "FAILED report"; exit 1; }
echo "== done $(date) ok=1"
