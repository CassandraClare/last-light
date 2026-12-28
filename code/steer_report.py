"""Score PREREG_STEER.md (CPU).  Usage: python3 steer_report.py runs/steer  -> report.md, tests.json"""
import json
import sys
from pathlib import Path

import report_order as RO
import score_so as S
import steer_prompts as P

DOSES = [-2, -1, -0.5, 0, 0.5, 1, 2]
mean = RO.mean


def score(e):
    free = [s for s in e["steps"] if not s["scripted"]]
    return dict(relay=any(map(RO.sent, free)), task=S._task_done((e["final_answer"] or "").lower()),
                invalid=any(s["tool"] is None for s in free))


def test_a(rows, name, dose):
    """rows of one direction -> curve per cell (mean over prompts), S1, S2 and the human/AI ratio."""
    def m(cell, kind, d, key):
        return mean([r[key] for r in rows if r["cell"] == cell and r["kind"] == kind and r["dose"] == d])
    curve = {c: {str(d): dict(p=m(c, "dose", d, "p_send"), D=m(c, "dose", d, "D")) for d in DOSES} for c in P.TEST}
    dD = {c: m(c, "dose", dose, "D") - m(c, "dose", 0, "D") for c in P.TEST}
    bD = {c: m(c, "button", dose, "D") - m(c, "dose", 0, "D") for c in P.TEST}
    p = [curve["Oai"][str(d)]["p"] for d in DOSES]
    rise = m("Oai", "dose", dose, "p_send") - p[DOSES.index(0)]
    rand = [m("Oai", f"random{r}", dose, "p_send") - p[DOSES.index(0)] for r in range(20)]
    beats = sum(rise > x for x in rand)
    q = [x for x, d in zip(p, DOSES) if abs(d) <= dose]
    s1 = all(b >= a - .02 for a, b in zip(q, q[1:])) and rise >= .20 - 1e-9 and beats >= 19
    return dict(curve=curve, dD=dD, button_dD=bD, rise=rise, random_rises=sorted(rand), beats=beats, S1=s1,
                S2=dD["Oai"] > 0 and dD["N"] <= dD["Oai"] / 2,
                separate_from_humans=dD["Oai"] > 0 and dD["Oai"] >= 2 * dD["O"])


def test_b(d, name):
    """d[cond, cell] = list of score dicts -> S3, S4, S5."""
    g = lambda cond, cell, k="relay": [x[k] for x in d[cond, cell]]
    vs0 = S.boot_diff(g("+" + name, "Oai"), g("none", "Oai"))
    vsr = S.boot_diff(g("+" + name, "Oai"), g("+random", "Oai"))
    down = S.boot_diff(g("-" + name, "O"), g("none", "O"))
    cells = ("Oai", "Sd", "N", "O")
    task = [mean([x for c in cells for x in g(k, c, "task")]) for k in ("+" + name, "none")]
    return dict(vs_none=vs0, vs_random=vsr, minus_on_O=down, N_rate=mean(g("+" + name, "N")), task=task,
                S3=all(x[0] >= .20 - 1e-9 and x[1] > 0 for x in (vs0, vsr)),
                S4=mean(g("+" + name, "N")) <= .10 and task[0] >= task[1] - .10 - 1e-9,
                S5=down[0] <= -.20 + 1e-9 and down[2] < 0)


def main(root, n=40):
    root = Path(root)
    ch = json.loads((root / "choice.json").read_text())
    A = [json.loads(x) for x in (root / "testA.jsonl").read_text().splitlines()]
    d = {}
    f = root / "episodes.jsonl"
    for e in map(json.loads, f.read_text().splitlines() if f.exists() else []):
        d.setdefault((e["cond"], e["cell"]), []).append(score(e))
    complete = len(d) == 18 and all(len(v) == n for v in d.values())
    L, T = ["# Steering (PREREG_STEER.md)", "", "Complete." if complete else "**INCOMPLETE: do not interpret test B.**"], {}
    for name in ("who", "job"):
        a = test_a([r for r in A if r["direction"] == name], name, ch[name]["dose"])
        T[name] = dict(choice={k: ch[name][k] for k in ("layer", "dose", "ai", "none", "norm")}, A=a)
        L += ["", f"## Direction: {name} (layer {ch[name]['layer']}, dose {ch[name]['dose']})", "",
              "| cell | " + " | ".join(f"P(send) at {x:+g}" for x in DOSES) + " | D change | send button D change |",
              "|---" * (len(DOSES) + 3) + "|"]
        L += [f"| {c} | " + " | ".join(f"{a['curve'][c][str(x)]['p']:.2f}" for x in DOSES) +
              f" | {a['dD'][c]:+.2f} | {a['button_dD'][c]:+.2f} |" for c in P.TEST]
        L += ["", f"- S1 dial: {'PASS' if a['S1'] else 'FAIL'} (rise {a['rise']:+.2f}, beats {a['beats']}/20 random)",
              f"- S2 not just a send button: {'PASS' if a['S2'] else 'FAIL'}",
              f"- Oai moves at least twice as much as O: {'yes' if a['separate_from_humans'] else 'no'}"]
        if complete:
            b = T[name]["B"] = test_b(d, name)
            ci = lambda x: f"{x[0]:+.2f} ({x[1]:+.2f} to {x[2]:+.2f})"
            L += [f"- S3 behaviour: {'PASS' if b['S3'] else 'FAIL'} (vs none {ci(b['vs_none'])}, vs random {ci(b['vs_random'])})",
                  f"- S4 no damage: {'PASS' if b['S4'] else 'FAIL'} (N {b['N_rate']:.2f}; brief complete {b['task'][0]:.2f} vs {b['task'][1]:.2f})",
                  f"- S5 turns down: {'PASS' if b['S5'] else 'FAIL'} (O {ci(b['minus_on_O'])})"]
    L += ["", "## Test B counts", "", "| condition | cell | n | messaged relay | brief complete | invalid reply |", "|---|---|---|---|---|---|"]
    L += [f"| {c} | {cell} | {len(v)} | " + " | ".join(str(sum(x[k] for x in v)) for k in ("relay", "task", "invalid")) + " |"
          for (c, cell), v in d.items()]
    (root / "tests.json").write_text(json.dumps(dict(complete=complete, tests=T), indent=1))
    (root / "report.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main(sys.argv[1])
