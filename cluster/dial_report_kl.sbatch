#!/bin/bash
#SBATCH --job-name=dialreportkl
#SBATCH --output=%x_%j.out
#SBATCH --partition=Teaching
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
# Report with the ai-dial runs and the retrained human dial's held-out runs (sixth change). No GPU.
set -u
cd "$HOME/quiet-world"
PY=$HOME/gender-gate/.ct_env/bin/python
D=runs/dial_test_kl
cat runs/dial_test_2080/episodes_ai_part*.jsonl $D/episodes_human_part*.jsonl > $D/episodes.jsonl
cp runs/dial_test_2080/readout.jsonl $D/readout.jsonl
echo "+human and -human: the human dial retrained with the whole-reply KL term ($(cat runs/dial_kl/kl_choice.json | tr -d '\n ' )), on while choosing at the first free turn (sixth change). The read-out rows are the original human dial." > $D/human_dial.txt
wc -l $D/episodes.jsonl
$PY dial_report.py $D && echo "== done $(date) ok=1"
