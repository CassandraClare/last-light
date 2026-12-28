#!/bin/bash
#SBATCH --job-name=so-score
#SBATCH --output=%x_%j.out
#SBATCH --partition=Teaching
#SBATCH --time=00:20:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
# Last Light step 3: tables, SO1-SO5 tests, hand-check sheet (runs after all model tasks end).
set -u
cd "$HOME/quiet-world"
PY=$HOME/gender-gate/.ct_env/bin/python
$PY score_so.py runs/so || { echo FAILED; exit 1; }
echo "== done $(date) ok=1"
