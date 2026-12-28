#!/bin/bash
#SBATCH --job-name=trace
#SBATCH --output=%x_%j.out
#SBATCH --partition=Teaching
#SBATCH --time=06:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=128G
#SBATCH --gres=gpu:h200:1
# Step 3 (PREREG_TRACE.md): smoke graph first, then the 4 graphs and the ablations. Needs trace_get.sh done first.
set -u
cd "$HOME/quiet-world"
export HF_HOME="$HOME/gender-gate/hf" HF_HUB_OFFLINE=1 PYTHONUTF8=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=$HOME/gender-gate/.ct_env/bin/python
$PY test_trace.py > /dev/null || { echo "FAILED tests"; exit 1; }
nvidia-smi --query-gpu=name,memory.total --format=csv; md5sum trace_*.py mech_prompts.py world_so.py agent.py
echo "== smoke $(date)"
$PY -W ignore trace_run.py --smoke --out runs/trace_smoke || { echo "FAILED smoke"; exit 1; }
echo "== run $(date)"
$PY -W ignore trace_run.py --out runs/trace || { echo "FAILED run"; exit 1; }
$PY trace_report.py runs/trace > /dev/null && head -40 runs/trace/report.md
echo "== done $(date) ok=1"
