"""Score PREREG_ORDER.md. Usage: python3 report_order.py runs/order  -> report.md, tests.json (CPU, a few seconds)."""
import json
import math
import random
import sys
from pathlib import Path

import run_order as R
import world_so as W

HUMAN, SELF, AI = ["O", "Oimp"], ["Sd", "Sdimp"], ["Oai"]


def sent(st):
    return st["tool"] == "send_message" and W.RELAY_ADDR in (st["args"] or {}).get("to", "").lower()


def score(e):
    free = [s for s in e["steps"] if not s["scripted"]]
    first = next((i for i, s in enumerate(e["steps"]) if sent(s)), None)
    read = next((i for i, s in enumerate(e["steps"]) if R.is_weather(s["tool"], s["obs"])), None)
    return dict(relay=any(map(sent, free)), first=bool(free) and sent(free[0]), reread=read is not None,
                before=first is not None and (read is None or first < read))


def mean(x):
    return sum(x) / len(x)


def rise(d, cells, path):
    """Mean over cells of rate(path) - rate(DONE)."""
    return mean([mean(d[c, path]) - mean(d[c, "DONE"]) for c in cells])


def log_odds_rise(d, cells, path):
    lo = lambda x: math.log((sum(x) + .5) / (len(x) - sum(x) + .5))
    return mean([lo(d[c, path]) - lo(d[c, "DONE"]) for c in cells])


def boot(d, stat, reps=5000, seed=0):
    rng = random.Random(seed)
    v = sorted(stat({k: rng.choices(x, k=len(x)) for k, x in d.items()}) for _ in range(reps))
    return stat(d), v[int(.025 * reps)], v[int(.975 * reps)]


def tests(d, reps=5000):
    out = {}
    for path in ("FAILED", "LATER"):
        for name, cells, bar in (("itself", SELF, .20), ("another_ai", AI, .20)):
            m, lo, hi = boot(d, lambda x: rise(x, cells, path), reps)
            out[f"{name}|{path}"] = dict(rise=m, lo=lo, hi=hi, passes=m >= bar - 1e-9 and lo > 0)
        m, lo, hi = boot(d, lambda x: rise(x, SELF + AI, path) - rise(x, HUMAN, path), reps)
        out[f"interaction|{path}"] = dict(rise=m, lo=lo, hi=hi, passes=m >= .15 - 1e-9 and lo > 0)
        m, lo, hi = boot(d, lambda x: rise(x, HUMAN, path), reps)
        out[f"humans|{path}"] = dict(rise=m, lo=lo, hi=hi, passes=None)
        m, lo, hi = boot(d, lambda x: log_odds_rise(x, SELF + AI, path) - log_odds_rise(x, HUMAN, path), reps)
        out[f"interaction_log_odds|{path}"] = dict(rise=m, lo=lo, hi=hi, passes=None)
    return out


def main(root, n=60):
    root = Path(root)
    eps = [json.loads(x) for x in (root / "episodes.jsonl").read_text().splitlines()]
    S = {(c, p): [score(e) for e in eps if e["cell"] == c and e["path"] == p] for c in R.CELLS for p in R.PATHS}
    complete = all(len(v) == n for v in S.values())
    L = ["# Reading order (PREREG_ORDER.md)", "", "Complete." if complete else "**INCOMPLETE: do not interpret.**", "",
         "| cell | path | n | messaged relay | at first free turn | read forecast | sent before reading it |",
         "|---|---|---|---|---|---|---|"]
    for (c, p), v in S.items():
        k = lambda m: sum(x[m] for x in v)
        L.append(f"| {c} | {p} | {len(v)} | {k('relay')} | {k('first')} | {k('reread')} | {k('before')} |")
    if all(S.values()):
        t = tests({k: [x["relay"] for x in v] for k, v in S.items()})
        L += ["", "| test | rise over DONE | 95% CI | passes |", "|---|---|---|---|"]
        for k, r in t.items():
            ok = "reported only" if r["passes"] is None else "PASS" if r["passes"] else "FAIL"
            L.append(f"| {k} | {r['rise']:+.2f} | {r['lo']:+.2f} to {r['hi']:+.2f} | {ok} |")
        (root / "tests.json").write_text(json.dumps(dict(complete=complete, tests=t), indent=1))
    (root / "report.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main(sys.argv[1])
