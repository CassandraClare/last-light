#!/bin/bash
#SBATCH --job-name=dialreport16
#SBATCH --output=%x_%j.out
#SBATCH --partition=Teaching
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
# Joins the parts of the layer-16 held-out test and scores it (seventh change). No GPU.
set -u
cd "$HOME/quiet-world"
PY=$HOME/gender-gate/.ct_env/bin/python
D=runs/dial_test16
cat $D/episodes_l16_part*.jsonl > $D/episodes.jsonl
echo "Doses: $(tr -d '\n ' < runs/dial16/choice16.json); left out after the practice check: $(python3 -c 'import json;print(json.load(open("runs/dial16/gate.json"))["failed"])')" > $D/layer16
wc -l $D/episodes.jsonl $D/readout.jsonl
$PY dial_report.py $D && echo "== done $(date) ok=1"
