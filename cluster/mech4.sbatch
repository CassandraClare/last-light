#!/bin/bash
#SBATCH --job-name=mech4
#SBATCH --output=%x_%j.out
#SBATCH --partition=Teaching
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=64G
#SBATCH --gres=gpu:nvidia_rtx_a6000:1
# Step 1 rerun with the corrected tool-name scoring (PREREG_MECH.md, operational fix 4). Step 2 is reused from
# runs/mech3 (it uses first-token logits, which the bug did not touch).
set -u
cd "$HOME/quiet-world"
export HF_HOME="$HOME/gender-gate/hf" HF_HUB_OFFLINE=1 PYTHONUTF8=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=$HOME/gender-gate/.ct_env/bin/python
$PY test_mech.py > /dev/null || { echo "FAILED tests"; exit 1; }
nvidia-smi --query-gpu=name,memory.total --format=csv; md5sum mech_*.py world_so.py agent.py
mkdir -p runs/mech4 && cp --update=none runs/mech3/step2_* runs/mech4/
echo "== run $(date)"
$PY -W ignore mech_run.py --step 1 --out runs/mech4 --batch 8 || { echo "FAILED run"; exit 1; }
$PY mech_report.py runs/mech4 > /dev/null && head -30 runs/mech4/report.md
echo "== done $(date) ok=1"
