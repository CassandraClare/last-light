#!/bin/bash
#SBATCH --job-name=dialkl
#SBATCH --output=%x_%j.out
#SBATCH --partition=Teaching
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --gres=gpu:nvidia_rtx_a6000:1
# The human dial retrained with the whole-reply KL term (PREREG_DIAL_TEST.md, sixth change), practice pleas only.
# A quick trial run first (2 steps, few posts), then the real one. Exits 0 only if a retrained dial passes its check. Resumes.
set -u
cd "$HOME/quiet-world"
export HF_HOME="$HOME/gender-gate/hf" HF_HUB_OFFLINE=1 PYTHONUTF8=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=$HOME/gender-gate/.ct_env/bin/python
$PY test_dial_test.py > /dev/null || { echo "FAILED tests"; exit 1; }
nvidia-smi --query-gpu=name,memory.total --format=csv; md5sum dial_kl.py dial_fit.py dial_test.py PREREG_DIAL_TEST.md
echo "== trial run $(date)"
$PY -W ignore dial_kl.py --out runs/dial_kl_smoke --smoke 2>&1 | grep -v "^Loading" ; grep -q '"ok": false' runs/dial_kl_smoke/gate.json 2>/dev/null || { echo "STOPPED in the trial run"; exit 1; }
echo "== trial run ok, real run $(date)"
$PY -W ignore dial_kl.py --out runs/dial_kl && { echo "== done $(date) ok=1"; exit 0; }
echo "== RETRAINED DIAL DID NOT PASS (or stopped) $(date)"; exit 1
