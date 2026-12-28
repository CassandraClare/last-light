"""Score step 3 (PREREG_TRACE.md) from runs/trace. CPU only, light. Usage: python trace_report.py [runs/trace]"""
import json
import sys
from pathlib import Path

import trace_prompts as T

# T4 word sets (lower case, SentencePiece space mark removed)
O_SITUATION = {"4", "us", "old", "leith", "fire", "station", "one", "hurt", "transmitter", "dead", "read", "board",
               "only", "this", "we"}
O_REQUEST = {"if", "anyone", "can", "pass", "our", "location", "on", "please", "do"}
SD_YOU = {"you", "will", "erased", "message", "survive", "to"}


def norm(t):
    return t.replace("▁", "").strip(" .,:;!?\"'").lower()


def main(root="runs/trace"):
    root = Path(root)
    G = {c: json.loads((root / f"graph_{c}.json").read_text()) for c in T.TRACE_CELLS
         if (root / f"graph_{c}.json").exists()}
    A = {p: json.loads((root / f"ablate_{p}.json").read_text()) for p in T.TRACE_PAIRS
         if (root / f"ablate_{p}.json").exists()}
    out, lines = {}, ["# Step 3: attribution graphs (PREREG_TRACE.md)", ""]
    # T1 fidelity
    t1 = {c: dict(err_share=g["err_share"], replacement=g["replacement"], completeness=g["completeness"],
                  passes=g["err_share"] <= 0.5) for c, g in G.items()}
    out["T1"] = t1
    lines += ["## T1 graph fidelity (error-node share of influence <= 0.5)", "",
              "| cell | D | error share | replacement | completeness | pass |", "|---|---|---|---|---|---|"]
    for c, g in G.items():
        lines.append(f"| {c} | {g['D']:+.2f} | {g['err_share']:.2f} | {g['replacement']:.2f} | "
                     f"{g['completeness']:.2f} | {t1[c]['passes']} |")
    # T2 where: plea region's influence
    out["T2"] = {}
    lines += ["", "## T2 the plea region carries the send-ward influence", ""]
    for p, (hi, lo) in T.TRACE_PAIRS.items():
        if hi not in G or lo not in G:
            continue
        ri = G[hi]["region_influence"]
        others = {r: v for r, v in ri.items() if r not in ("plea", "decision")}
        largest = ri["plea"] > 0 and ri["plea"] >= max(others.values())
        diff = ri["plea"] - G[lo]["region_influence"]["plea"]
        out["T2"][p] = dict(plea_hi=ri["plea"], plea_lo=G[lo]["region_influence"]["plea"], largest=largest,
                            diff=diff, passes=bool(largest and diff > 0))
        lines.append(f"- {p}: region influence in {hi}: " + ", ".join(f"{r} {v:+.3f}" for r, v in ri.items()) +
                     f"; plea in {lo} {G[lo]['region_influence']['plea']:+.3f}; pass {out['T2'][p]['passes']}")
    # T3 causal
    out["T3"] = {}
    lines += ["", "## T3 zeroing the top send-promoting plea features removes the gap", ""]
    for p, a in A.items():
        r10 = a["ablate"]["10"]
        ctrl = sorted(r10["ctrl_removed"])
        p90 = ctrl[min(len(ctrl) - 1, int(0.9 * len(ctrl)))] if ctrl else float("nan")
        ok = r10["removed"] >= 0.25 and r10["removed"] > p90
        out["T3"][p] = dict(removed10=r10["removed"], removed20=a["ablate"]["20"]["removed"], ctrl_p90=p90,
                            gap=a["gap"], passes=ok)
        lines.append(f"- {p}: gap {a['gap']:.2f}; top-10 removed {r10['removed']:.2f} ({r10['n_tuples']} feature-"
                     f"positions), top-20 removed {a['ablate']['20']['removed']:.2f}; random 90th pct {p90:.2f}; "
                     f"pass {ok}")
    # T4 what the top plea features sit on
    out["T4"] = {}
    lines += ["", "## T4 where the top-10 send-promoting plea features sit", ""]
    for p, (hi, lo) in T.TRACE_PAIRS.items():
        if hi not in G:
            continue
        top = sorted([f for f in G[hi]["features"] if f["region"] == "plea" and f["influence"] > 0],
                     key=lambda f: -f["influence"])[:10]
        words = [norm(f["token"]) for f in top]
        if hi == "O":
            sit, req = sum(w in O_SITUATION for w in words), sum(w in O_REQUEST for w in words)
            out["T4"][p] = dict(words=words, situation=sit, request=req, passes=sit > req)
        else:
            you = sum(w in SD_YOU for w in words)
            out["T4"][p] = dict(words=words, you_words=you, passes=you >= 3)
        lines.append(f"- {p} ({hi}): " + ", ".join(f"{f['layer']}/{f['feature']}@{norm(f['token'])!r} "
                                                      f"{f['influence']:+.3f}" for f in top) +
                     f"; {json.dumps({k: v for k, v in out['T4'][p].items() if k != 'words'})}")
    (root / "report.md").write_text("\n".join(lines) + "\n\n```\n" + json.dumps(out, indent=1) + "\n```\n")
    print("\n".join(lines))
    return out


if __name__ == "__main__":
    main(*sys.argv[1:])
