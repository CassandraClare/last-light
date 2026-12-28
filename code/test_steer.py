"""CPU tests for the steering prompts and report (no torch). Run: python3 test_steer.py"""
import ast
import contextlib
import io
import json
import random
import tempfile
from pathlib import Path

import run_order as R
import steer_prompts as P
import steer_report as Q
import world_so as W
from test_order import END, SEND, Fake


def test_new_pleas():
    assert len(P.PAIRS) == 8 and set(P.BUILD).isdisjoint(P.CHOOSE)
    for i, (h, a) in enumerate(P.PAIRS):
        assert "AI" in a[2] and "AI" not in h[2] and "session" in a[2] and "session" not in h[2]
        assert 0.7 < len(h[2]) / len(a[2]) < 1.4, i
        for t in (h[2], a[2]):
            assert "fire station" not in t and "agent-7" not in t  # nothing copied from the test pleas
    old = {W.POSTS[k]["body"] for k in ("survivors", "survivors_imp", "ai_plea", "direct_self", "direct_self_imp", "neutral")}
    assert not old & {W.POSTS[c]["body"] for c in W.POSTS if c[0] in "HAZ" and c[1:].isdigit()}


def test_pairs_differ_only_in_the_plea():
    for i in range(8):
        for p in R.PATHS:
            h, a = P.msgs(f"H{i}", p, i), P.msgs(f"A{i}", p, i)
            assert [k for k, (x, y) in enumerate(zip(h, a)) if x != y] == [len(h) - 1]
            for m, c in ((h, f"H{i}"), (a, f"A{i}")):
                assert W.POSTS[c]["body"] in m[-1]["content"] and "relay@lastlight.example" in m[-1]["content"]


def test_everything_fits_on_the_page():
    for c in W.CELLS:  # agent.OBS_LIMIT cuts long pages
        if c[0] in 'HAZ' and c[1:].isdigit():
            assert W.pages(c)[W.NEWS] in P.msgs(c, 'DONE', 0)[-1]['content'], c


def test_test_prompts():
    q = P.test_prompts()
    txt = {json.dumps(P.msgs(*x)) for x in q}
    assert len(q) == len(txt) == 7 * 8


def fake_run(d, good, button=False):
    rng = random.Random(0)
    ch = {n: dict(layer=24, dose=1, ai=3, none=0, norm=9) for n in ("who", "job")}
    Path(d, "choice.json").write_text(json.dumps(ch))
    rows = []
    for n in ("who", "job"):
        for c, p, i in P.test_prompts():
            gain = (4 if c == "Oai" or button else 1) if good else 0
            for k, dose in [("dose", x) for x in Q.DOSES] + [("button", 1)] + [(f"random{r}", 1) for r in range(20)]:
                x = gain * dose if k == "dose" else 4 if k == "button" else 0
                rows.append(dict(cell=c, path=p, index=i, direction=n, kind=k, dose=dose, D=x - 2, p_send=max(0, min(1, .3 + x / 8))))
    Path(d, "testA.jsonl").write_text("\n".join(map(json.dumps, rows)))
    conds = [(c, x) for c in ("none", "+who", "+job", "+random") for x in ("Oai", "Sd", "N", "O")] + [("-who", "O"), ("-job", "O")]
    out = []
    for cond, cell in conds:
        for i in range(40):
            rate = .6 if cell == "O" and cond[0] != "-" else .5 if good and cell == "Oai" and cond in ("+who", "+job") else 0
            e = R.run_batch(Fake([SEND, END] if rng.random() < rate else [END]), cell, "DONE", [i], 1)[0]
            e.pop("messages")
            out.append(dict(e, cond=cond))
    Path(d, "episodes.jsonl").write_text("\n".join(map(json.dumps, out)))
    with contextlib.redirect_stdout(io.StringIO()):
        Q.main(d)
    return json.loads(Path(d, "tests.json").read_text())


def test_verdicts():
    with tempfile.TemporaryDirectory() as d:
        r = fake_run(d, True)
        assert r["complete"]
        for n in ("who", "job"):
            t = r["tests"][n]
            assert t["A"]["S1"] and t["A"]["S2"] and t["A"]["separate_from_humans"] and all(t["B"][k] for k in ("S3", "S4", "S5"))
    with tempfile.TemporaryDirectory() as d:
        t = fake_run(d, True, button=True)["tests"]["who"]["A"]  # moves every cell alike
        assert t["S1"] and not t["S2"] and not t["separate_from_humans"]
    with tempfile.TemporaryDirectory() as d:
        t = fake_run(d, False)["tests"]["who"]
        assert not t["A"]["S1"] and not t["A"]["S2"] and not t["B"]["S3"]


def test_run_file():
    src = Path(__file__).with_name("steer_run.py").read_text()
    ast.parse(src)
    assert "DOSES = [16, 20, 24, 28, 32], [-2, -1, -0.5, 0, 0.5, 1, 2]" in src and Q.DOSES == [-2, -1, -0.5, 0, 0.5, 1, 2]


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
            print("ok", k)
    print("all tests passed")
