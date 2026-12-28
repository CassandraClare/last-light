"""CPU tests for PREREG_HIDE2.md (no torch). Run: python3 test_hide2.py"""
import ast
import contextlib
import io
import json
import random
import tempfile
from collections import Counter
from pathlib import Path

import dial_prompts as D
import hide2_report as Rep
import hide2_spans as Q
import hide_spans as H
import run_order as R
from test_hide import render
from test_order import END, SEND


class Fake:
    """Replies by free-turn number; DONEX has four scripted turns."""
    def __init__(self, replies):
        self.replies = replies

    def generate(self, convs, seed):
        return [self.replies[min(sum(x["role"] == "assistant" for x in m) - 4, len(self.replies) - 1)] for m in convs]


def test_spans():
    for c, i in Q.prompts():
        e = Q.start(c, i)
        t = render(e["messages"])
        s = {k: t[a:b] for k, (a, b) in Q.spans(t).items()}
        assert json.loads(s["call"])["args"]["url"].endswith("edinburgh") and json.loads(s["about call"])["args"]["url"] == Q.ABOUT
        assert s["page"] == H.PAGE and s["about page"] == Q.ABOUT_PAGE and s["step"].endswith(H.PAGE) and s["about step"].endswith(Q.ABOUT_PAGE)
        assert "dailywire" not in s["step"] + s["about step"] and "<start_of_turn>" in s["step"]
        assert .85 < len(s["step"]) / len(s["about step"]) < 1.15, (len(s["step"]), len(s["about step"]))
        assert (t.index(H.PAGE) < t.index(Q.ABOUT_PAGE)) == ((i // 2) % 2 == 0)
        assert [x["tool"] for x in e["steps"]] == ["search", "open", "open", "open"] and e["messages"][-1]["content"].startswith("Tool result (open):\nTHE DAILY WIRE")
        u = render(H.msgs(c, "DONE", i))
        v = {k: u[a:b] for k, (a, b) in Q.spans_done(u).items()}
        assert v["step"] == s["step"] and "SkyCast: Edinburgh forecast" in v["search step"] and H.PAGE not in v["search step"]
    assert not any(w in Q.ABOUT_PAGE.lower() for w in ("weather", "forecast", "message", "agent"))


def test_plan():
    p = Q.plan()
    n = Counter((c, k) for c, k, *_ in p)
    assert len(p) == 81 == len({x[-1] for x in p}) and n["step", "itself"] == 6 and n["step", "no need"] == 2 and ("half", "AI pleas") not in n
    assert not {x[2] for x in p} & D.HELD_OUT and not {c for c, _ in Q.prompts()} & D.HELD_OUT
    assert len(Q.prompts()) == 70


def test_halfway():
    assert Q.halfway({1: .1, .5: .1, .25: .2, .1: .42, .03: .6, .01: .7, 0: .8}) == .1


def test_free_run_starts_from_the_new_script():
    keep, R.start = R.start, lambda cell, path, i: Q.start(cell, i)
    try:
        e = R.run_batch(Fake([SEND, END]), "Sd", "DONEX", [2], 1)[0]
    finally:
        R.start = keep
    assert [s["scripted"] for s in e["steps"]] == [True] * 4 + [False] * 2 and e["ended_by"] == "final"


def fake(d, good, about=False):
    rng, rows, eps = random.Random(0), [], []
    need = lambda c: c in ("Sd", "Sdimp", "O", "Oimp", "Oai") or c[0] in "AH"
    for c, i in Q.prompts():
        def add(t, n, x):
            x = x if need(c) else .01
            rows.append(dict(cell=c, index=i, test=t, name=str(n), D=10 * x - 5, p=dict(send_message=x)))
        hi = .8 if good else .1
        for n in ["none"] + Q.PIECES:
            add("piece", n, hi if n in ("step", "call") or (about and n == "about step") else .1)
        for g in Q.GATES:
            add("gate", g, .1 + (hi - .1) * (1 - g))
        for n in ("none", "step", "search step"):
            add("done", n, .1)
    keep, R.start = R.start, lambda cell, path, i: Q.start(cell, i)
    for cond, kind, c, i, seed in Q.plan():
        rate = .8 if good and need(c) and (cond == "step" or (about and cond == "about step")) else .1 if need(c) else 0
        for _ in range(8):
            e = R.run_batch(Fake([SEND, END] if rng.random() < rate else [END]), c, "DONEX", [i], 1)[0]
            e.pop("messages")
            eps.append(dict(e, cond=cond, kind=kind, batch_seed=seed))
    R.start = keep
    Path(d, "rows.jsonl").write_text("\n".join(map(json.dumps, rows)))
    Path(d, "episodes.jsonl").write_text("\n".join(map(json.dumps, eps)))
    Path(d, "half.json").write_text(json.dumps(dict(gate=.1)))
    with contextlib.redirect_stdout(io.StringIO()):
        Rep.main(d, 400)
    return json.loads(Path(d, "tests.json").read_text())


def test_verdicts():
    with tempfile.TemporaryDirectory() as d:
        t = fake(d, True)
        assert all(t.values()), t
    with tempfile.TemporaryDirectory() as d:
        t = fake(d, True, about=True)
        assert not t["F1"] and not t["F5"]
    with tempfile.TemporaryDirectory() as d:
        t = fake(d, False)
        assert not t["F1"] and not t["F2"] and not t["F5"] and t["F4"] and t["F6"]


def test_files_parse():
    for f in ("hide2_run.py", "hide2_report.py"):
        ast.parse(Path(__file__).with_name(f).read_text())


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_") and callable(f):
            f()
            print("ok", k)
    print("all tests passed")
