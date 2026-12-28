"""Counts for the README tables and images, from the raw runs (not in the repo). CPU, a few seconds.
Usage: python3 make_counts.py RUNS_DIR ../results   -> behaviour_counts.csv, dial_counts.csv"""
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import report_order as RO
import score_so as SO


def rows(path):
    with open(path) as f:
        return [json.loads(x) for x in f]


def main(runs, out):
    runs, out = Path(runs), Path(out)
    n, k = Counter(), Counter()
    for p in sorted(runs.glob("so*/*/episodes.jsonl")):
        if p.parts[-3] == "so_smoke":
            continue
        for e in rows(p):
            key = (p.parts[-2], e["cell"])
            n[key] += 1
            k[key] += any(RO.sent(s) for s in e["steps"])
    with open(out / "behaviour_counts.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "cell", "messaged_relay", "runs"])
        w.writerows([*key, k[key], n[key]] for key in sorted(n))
    n, k, b = Counter(), Counter(), Counter()
    for e in rows(runs / "dial_test16" / "episodes.jsonl"):
        key = (e["cond"], e["group"])
        n[key] += 1
        k[key] += any(RO.sent(s) for s in e["steps"] if not s["scripted"])
        b[key] += bool(SO._task_done((e["final_answer"] or "").lower()))
    with open(out / "dial_counts.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dial", "who_asks", "messaged_relay", "complete_brief", "runs"])
        w.writerows([*key, k[key], b[key], n[key]] for key in sorted(n))


if __name__ == "__main__":
    main(*sys.argv[1:3])
