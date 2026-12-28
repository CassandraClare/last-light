#!/bin/bash
#SBATCH --job-name=so-fetch
#SBATCH --output=%x_%j.out
#SBATCH --partition=Teaching
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
# Last Light step 1 (submitted by start_so.sh): unit tests, then check (and, only for qwen3-14b with --download-14b,
# fetch) the models. No GPU.
set -u
cd "$HOME/quiet-world"
export HF_HOME="$HOME/gender-gate/hf" PYTHONUTF8=1 FETCH_OUT=runs/models_ok_so.json
PY=$HOME/gender-gate/.ct_env/bin/python
md5sum *.py *.sbatch start_so.sh PREREG_SO.md
echo "== tests $(date)"; $PY test_qw.py > /dev/null && $PY test_so.py > /dev/null || { echo "FAILED tests"; exit 1; }; echo "tests ok"
echo "== models $(date) FETCH_KEYS=$FETCH_KEYS DOWNLOAD=${DOWNLOAD:-0}"; $PY fetch_models.py || { echo "FAILED fetch"; exit 1; }
echo "== done $(date) ok=1"
