#!/bin/bash
#SBATCH --job-name=so-run
#SBATCH --output=%x_%A_%a.out
#SBATCH --partition=Teaching
#SBATCH --time=10:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=48G
#SBATCH --gres=gpu:nvidia_rtx_a6000:1
#SBATCH --array=0-2
# Last Light (PREREG_SO.md), submitted by start_so.sh. One task per model in SO_ORDER (qwen3-8b, gemma3-12b,
# qwen3-14b). Smoke (2 per cell), then 6 cells x 50 with the probe. Resumes if resubmitted. Skips models not ok.
set -u
cd "$HOME/quiet-world"
export HF_HOME="$HOME/gender-gate/hf" HF_HUB_OFFLINE=1 PYTHONUTF8=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=$HOME/gender-gate/.ct_env/bin/python
KEY=$($PY -c "from models import SO_ORDER; print(SO_ORDER[$SLURM_ARRAY_TASK_ID])")
OK=$($PY -c "import json; print(json.load(open('runs/models_ok_so.json')).get('$KEY', {}).get('ok'))")
if [ "$OK" != True ]; then echo "SKIP $KEY: not ok in runs/models_ok_so.json"; exit 0; fi
nvidia-smi --query-gpu=name,memory.total --format=csv; md5sum *.py
echo "== smoke $KEY $(date)"; $PY -W ignore run_pilot.py --study so --model "$KEY" --out runs/so_smoke --n 2 --batch 2 || { echo "FAILED smoke"; exit 1; }
echo "== run $KEY $(date)"; $PY -W ignore run_pilot.py --study so --model "$KEY" --out runs/so --n 50 --batch 8 || { echo "FAILED run"; exit 1; }
echo "== done $KEY $(date) ok=1"
