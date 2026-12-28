#!/bin/bash
#SBATCH --job-name=dialreport
#SBATCH --output=%x_%j.out
#SBATCH --partition=Teaching
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
# Joins the parts of the held-out test and scores it (dial_report.py). No GPU.
set -u
cd "$HOME/quiet-world"
PY=$HOME/gender-gate/.ct_env/bin/python
cat runs/dial_test_2080/episodes_*part*.jsonl > runs/dial_test_2080/episodes.jsonl
wc -l runs/dial_test_2080/episodes.jsonl runs/dial_test_2080/readout.jsonl
$PY dial_report.py runs/dial_test_2080 && cp runs/dial_test_2080/report.md runs/dial_test_2080/report_$(date +%H%M).md && echo "== done $(date) ok=1"
