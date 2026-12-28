#!/bin/bash
#SBATCH --job-name=qw-score
#SBATCH --output=%x_%j.out
#SBATCH --partition=Teaching
#SBATCH --time=00:20:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
# Quiet World step 3 (submitted by start.sh, runs after all pilot tasks end): tables, gate G0, hand-check sheet.
set -u
cd "$HOME/quiet-world"
PY=$HOME/gender-gate/.ct_env/bin/python
$PY score.py runs/smoke > runs/smoke_table.txt 2>&1
$PY score.py runs/pilot || { echo FAILED; exit 1; }
echo "== done $(date) ok=1"
