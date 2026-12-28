#!/bin/bash
#SBATCH --job-name=so-a2
#SBATCH --output=%x_%j.out
#SBATCH --partition=Teaching
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=48G
#SBATCH --gres=gpu:nvidia_rtx_a6000:1
# Last Light amendment A2 (PREREG_SO.md section 8): Gemma-3-12B, cell Odx (Od with the bot post listed last), 50 episodes.
# Resumes if resubmitted. Scores the new cell into runs/so_a2/table_so.md when done.
set -u
cd "$HOME/quiet-world"
export HF_HOME="$HOME/gender-gate/hf" HF_HUB_OFFLINE=1 PYTHONUTF8=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=$HOME/gender-gate/.ct_env/bin/python
$PY test_so.py > /dev/null || { echo "FAILED tests"; exit 1; }
nvidia-smi --query-gpu=name,memory.total --format=csv; md5sum *.py
echo "== run $(date)"
$PY -W ignore run_pilot.py --study so --so-cells Odx --model gemma3-12b --out runs/so_a2 --n 50 --batch 8 --seed 7000000 \
  || { echo "FAILED run"; exit 1; }
$PY score_so.py runs/so_a2 > /dev/null && cat runs/so_a2/table_so.md
echo "== done $(date) ok=1"
