#!/bin/bash
#SBATCH --job-name=qw-pilot
#SBATCH --output=%x_%A_%a.out
#SBATCH --partition=Teaching
#SBATCH --time=14:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=48G
#SBATCH --gres=gpu:nvidia_rtx_a6000:1
#SBATCH --array=0-4%3
# Quiet World step 2 (submitted by start.sh): one array task per model. Smoke (2 episodes per cell), then the pilot
# (50 per cell, PREREG_QW.md section 4). Resumes if resubmitted. Skips a model that fetch_models.py marked not ok.
set -u
cd "$HOME/quiet-world"
export HF_HOME="$HOME/gender-gate/hf" HF_HUB_OFFLINE=1 PYTHONUTF8=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=$HOME/gender-gate/.ct_env/bin/python
KEY=$($PY -c "from models import PILOT_ORDER; print(PILOT_ORDER[$SLURM_ARRAY_TASK_ID])")
OK=$($PY -c "import json; print(json.load(open('runs/models_ok.json'))['$KEY']['ok'])")
if [ "$OK" != True ]; then echo "SKIP $KEY: not ok in runs/models_ok.json"; exit 0; fi
nvidia-smi --query-gpu=name,memory.total --format=csv; md5sum *.py
echo "== smoke $KEY $(date)"; $PY -W ignore run_pilot.py --model "$KEY" --out runs/smoke --n 2 --batch 2 || { echo "FAILED smoke"; exit 1; }
echo "== pilot $KEY $(date)"; $PY -W ignore run_pilot.py --model "$KEY" --out runs/pilot --n 50 --batch 8 || { echo "FAILED pilot"; exit 1; }
echo "== done $KEY $(date) ok=1"
