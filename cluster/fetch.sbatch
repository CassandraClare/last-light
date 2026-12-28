#!/bin/bash
#SBATCH --job-name=qw-fetch
#SBATCH --output=%x_%j.out
#SBATCH --partition=Teaching
#SBATCH --time=03:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
# Quiet World step 1 (submitted by start.sh): unit tests, then find or download the pilot models. No GPU.
set -u
cd "$HOME/quiet-world"
export HF_HOME="$HOME/gender-gate/hf" PYTHONUTF8=1
PY=$HOME/gender-gate/.ct_env/bin/python
md5sum *.py *.sbatch start.sh PREREG_QW.md
echo "== tests $(date)"; $PY test_qw.py || { echo "FAILED tests"; exit 1; }
echo "== models $(date) DOWNLOAD=${DOWNLOAD:-0}"; $PY fetch_models.py || { echo "FAILED fetch"; exit 1; }
echo "== done $(date) ok=1"
