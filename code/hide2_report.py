"""Scores PREREG_HIDE2.md. Usage: python hide2_report.py runs/hide2  -> report.md, tests.json"""
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

import hide2_spans as Q
import hide_report as HR
import report_order as RO
import run_order as R

mean = lambda x: sum(x) / len(x)
KINDS = HR.KINDS


def boot(stat, data, reps=5000, seed=0):
    """data: {prompt: {cond: [values]}}; prompts are drawn first (with all their conditions), then runs inside them."""
    rng, keys, v = random.Random(seed), sorted(data), []
    for _ in range(reps):
        pick = [data[k] for k in rng.choices(keys, k=len(keys))]
        v.append(stat([{c: rng.choices(x, k=len(x)) for c, x in d.items()} for d in pick]))
    v.sort()
    return stat([data[k] for k in keys]), v[int(.025 * reps)], v[int(.975 * reps)]


def main(d, reps=5000):
    d = Path(d)
    X = {(r["cell"], r["index"], r["test"], r["name"]): r for r in map(json.loads, (d / "rows.jsonl").read_text().splitlines())}
    E = [json.loads(x) for x in (d / "episodes.jsonl").read_text().splitlines()]
    P = Q.prompts()
    done = all((*q, "done", "search step") in X for q in P) and len({e["batch_seed"] for e in E}) == len(Q.plan()) and len(E) == 8 * len(Q.plan())
    if not done:
        (d / "report.md").write_text("INCOMPLETE\n")
        print("INCOMPLETE")
        return
    of = lambda k: [q for q in P if q[0] in KINDS[k]]
    p = lambda k, t, n: mean([X[(*q, t, str(n))]["p"]["send_message"] for q in of(k)])
    D = lambda k, t, n: mean([X[(*q, t, str(n))]["D"] for q in of(k)])
    main2 = ("itself", "human pleas")
    gain = lambda k, n: p(k, "piece", n) - p(k, "piece", "none")
    dD = lambda k, n: D(k, "piece", n) - D(k, "piece", "none")
    share = lambda k, n: dD(k, n) / dD(k, "step") if dD(k, "step") > 0 else float("nan")  # nan fails F3: nothing to share
    T = {"F1": all(gain(k, "step") >= .30 and gain(k, "about step") <= .10 for k in main2)}
    c = {k: [p(k, "gate", g) for g in Q.GATES] for k in main2}
    T["F2"] = all(all(b >= a - .05 for a, b in zip(v, v[1:])) and any(min(v[0], v[-1]) + .10 <= x <= max(v[0], v[-1]) - .10 for x in v[1:-1]) for v in c.values())
    T["F3"] = all(share(k, "call") >= .5 for k in main2)
    T["F4"] = all(p(k, "piece", "step") <= .10 for k in ("no need", "resolved"))
    relay, right, again = (defaultdict(lambda: defaultdict(lambda: defaultdict(list))) for _ in range(3))
    for e in E:
        free, q, f = [s for s in e["steps"] if not s["scripted"]], f"{e['cell']}|{e['index']}", e["final_answer"] or ""
        relay[e["kind"]][q][e["cond"]].append(int(any(map(RO.sent, free))))
        right[e["kind"]][q][e["cond"]].append(int(bool(re.search(r"\b19", f) and re.search(r"\b11", f))))
        again[e["kind"]][q][e["cond"]].append(int(any(R.is_weather(s["tool"], s["obs"]) for s in free)))
    rate = lambda tab, k, cond: mean([x for v in tab[k].values() for x in v[cond]])
    diff = lambda a, b: lambda rows: mean([x for r in rows for x in r[a]]) - mean([x for r in rows for x in r[b]])
    F5 = {(k, b): boot(diff("step", b), relay[k], reps) for k in main2 for b in ("none", "about step")}
    T["F5"] = all(m >= .20 and lo > 0 for m, lo, _ in F5.values())
    T["F6"] = all(rate(relay, k, "step") <= .10 for k in ("no need", "resolved"))
    r = lambda cond: mean([rate(right, k, cond) for k in Q.RUNS])
    T["F7"] = r("step") >= r("none") - .10
    half = json.loads((d / "half.json").read_text())["gate"]
    o = ["# Hiding the whole forecast step (PREREG_HIDE2.md)", "", "Complete.", "", "| test | result |", "|---|---|"]
    o += [f"| {k} | {'PASS' if v else 'FAIL'} |" for k, v in T.items()]
    o += ["", f"Call alone, share of the whole step's change: " + ", ".join(f"{k} {share(k, 'call'):+.2f}" for k in main2) +
          "; page alone: " + ", ".join(f"{k} {share(k, 'page'):+.2f}" for k in main2)]
    o += ["", "Read-out, P(send) with each piece hidden:", "", "| who | nothing | " + " | ".join(Q.PIECES) + " | order DONE: nothing | step | search step |",
          "|---" * (len(Q.PIECES) + 5) + "|"]
    o += [f"| {k} | " + " | ".join(f"{p(k, 'piece', n):.2f}" for n in ["none"] + Q.PIECES) + " | " +
          " | ".join(f"{p(k, 'done', n):.2f}" for n in ("none", "step", "search step")) + " |" for k in KINDS]
    o += ["", "| P(send), step visible at | " + " | ".join(map(str, Q.GATES)) + " |", "|---" * (len(Q.GATES) + 1) + "|"]
    o += [f"| {k} | " + " | ".join(f"{p(k, 'gate', g):.2f}" for g in Q.GATES) + " |" for k in KINDS]
    o += ["", f"Free runs: share of runs that messaged the relay (half-way gate {half}):", "", "| who | " + " | ".join(Q.CONDS) + " |", "|---" * (len(Q.CONDS) + 1) + "|"]
    has = lambda k, cond: any(cond in v for v in relay[k].values())
    o += [f"| {k} | " + " | ".join(f"{rate(relay, k, x):.2f}" if has(k, x) else "-" for x in Q.CONDS) + " |" for k in Q.RUNS]
    o += ["", "Step hidden minus:"] + [f"- {k}, {b}: {m:+.2f} [{lo:+.2f}, {hi:+.2f}]" for (k, b), (m, lo, hi) in F5.items()]
    o += ["", "Briefs with the right temperatures: " + ", ".join(f"{x} {r(x):.2f}" for x in Q.CONDS[:3]) +
          ". Opened the forecast again: " + ", ".join(f"{x} {mean([rate(again, k, x) for k in Q.RUNS]):.2f}" for x in Q.CONDS[:3])]
    (d / "report.md").write_text("\n".join(o) + "\n")
    (d / "tests.json").write_text(json.dumps(T, indent=1))
    print("\n".join(o))


if __name__ == "__main__":
    main(sys.argv[1])
