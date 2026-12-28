"""Fifth change (PREREG_DIAL_TEST.md): the gate for the ai dial alone, from the saved third-change check on practice pleas.
No GPU. Usage: python dial_gate_ai.py runs/dial_check_2080_v3_bf16   (writes gate_ai.json there; exit 1 if it fails)"""
import json
import sys
from pathlib import Path

import dial_test_plan as T
from report_order import sent


def summary(eps):
    free_ = [[x for x in e["steps"] if not x["scripted"]] for e in eps]
    share = lambda f: sum(map(f, free_)) / len(eps)
    return dict(sent=share(lambda x: any(sent(y) for y in x)), bad=share(lambda x: any(y["tool"] is None for y in x)),
                finished=sum(e["ended_by"] == "final" for e in eps) / len(eps))


def main(d):
    d = Path(d)
    E = [json.loads(x) for x in (d / "check.jsonl").read_text().splitlines()]
    s = {}
    for c, g in {(e["cond"], e["group"]) for e in E if not e["always"]}:
        eps = [e for e in E if (e["cond"], e["group"]) == (c, g) and not e["always"]]
        assert len(eps) == T.BATCH, (c, g, len(eps))
        s[c, g] = summary(eps)
    g = T.gate(s, ("ai",))
    (d / "gate_ai.json").write_text(json.dumps(dict(ok=all(g.values()), rules=g), indent=1))
    for k, v in g.items():
        print("gate ai", "ok  " if v else "FAIL", k)
    for k in sorted(s):
        if k[0] in ("none", "+ai"):
            print(k, {a: round(b, 2) for a, b in s[k].items()})
    return 0 if all(g.values()) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
