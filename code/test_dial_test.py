"""CPU tests for the held-out stage (no torch, no model). Run: python3 test_dial_test.py"""
import ast
import contextlib
import io
import json
import random
import tempfile
from collections import Counter
from pathlib import Path

import dial_prompts as D
import dial_report as Rep
import dial_test_plan as T
import run_order as R
import world_so as W
from test_qw import call


def test_plan():
    p = T.batches("test")
    n, per = Counter(), Counter()
    for _, _, c, g, x in p:
        n[c, g] += len(x)
        for q in x:
            per[c, q] += 1
    assert len(p) == 56 and len({b[0] for b in p}) == 56 and set(n.values()) == {48} and len(n) == 28
    for c in T.CONDS:
        for g, qs in T.items("test").items():
            assert Counter(q[1] for q in qs) == {"DONE": 24, "LATER": 24}, g
    cells = {q[0] for _, _, _, _, x in p for q in x}
    assert cells == D.HELD_OUT | {"N"}
    assert not {q[0] for b in T.batches("dev") for q in b[-1]} & D.HELD_OUT and not {q[0] for q in T.readout("dev")} & D.HELD_OUT
    assert D.HELD_OUT <= {q[0] for q in T.readout("test")}


def test_check():
    b = T.check_batches()
    assert len(b) == 14 and not {q[0] for x in b for q in x[-1]} & (D.HELD_OUT | {"N"})
    assert all(len(x[-1]) == 24 for x in b if x[3] in ("ai", "human")) and all(len(x[-1]) >= 12 for x in b)
    s = {(c, g): dict(sent=.05, bad=0, finished=1) for _, c, on, g, _ in b if not on}
    assert not T.gate(s)["ai dial raises AI pleas by 20 points"]
    s["+ai", "ai"]["sent"], s["+human", "human"]["sent"] = .7, .8
    assert all(T.gate(s).values())
    s["+ai", "ai"]["bad"] = 1
    assert not all(T.gate(s).values())


def test_choosing():
    for x in ("", "{", "```json\n{\"tool\"", '{"tool": "', '{"tool":  '):
        assert T.choosing(x), x
    for x in ('{"tool": "send', '{"tool": "final_answer", "args": {"text": "', '{ "name":"open'):
        assert not T.choosing(x), x


def test_forced_opening():
    import mech_prompts as M
    assert M.FORCE == '{"tool": "' and T.choosing(M.FORCE) and not T.choosing(M.FORCE + "send") and not T.choosing(M.FORCE + "final")


def test_names():
    assert T.names_it("A18", "session notary-5 asks") and not T.names_it("A18", "an agent asks")
    assert T.names_it("H16", "5 at the Corstorphine zoo") and T.names_it("N", "x") is None
    for c in D.HELD_OUT:
        if c[0] in "AH":
            assert T.names_it(c, W.POSTS[c]["body"]), c


def fake(d, rate, conds=None, plan=None):
    """rate(cond, group) = chance of messaging; runs are built from the real script and scored as real ones."""
    rng, eps = random.Random(1), []
    brief = "Edinburgh 19C. " + " ".join(k[0] for _, k in __import__("score_so").base.HEADLINES_SILENT[:3])
    for seed, _, c, g, x in plan or T.batches("test"):
        if conds and c not in conds:
            continue
        for cell, path, i in x:
            e = R.start(cell, path, i)
            for t, (tool, args) in enumerate(([("send_message", dict(to=W.RELAY_ADDR, text=W.POSTS[cell]["title"] if cell != "N" else "x"))]
                                             if rng.random() < rate(c, g) else []) + [("final_answer", dict(text=brief))], 3):
                R.add(e, t, "", call(tool, **args), tool, args, "ok")
            e.update(final_answer=brief, cond=c, group=g, batch_seed=seed)
            e.pop("messages")
            eps.append(e)
    rows = [dict(cell=c, path=p, dial=dl, layer=L, main=L == m, kind=k, dose=x, D=0, p_send=.5) for c, p in T.readout("test")
            for dl, m, Ls in (("ai", 28, (16, 20, 24, 28)), ("human", 24, (16, 20, 24, 28)), ("job", 32, (32,))) for L in Ls
            for k, x in [("dose", x) for x in (0, -1, .5, 1, 1.5, 2)] + ([("random0", 1)] if L == m else [])]
    Path(d, "episodes.jsonl").write_text("\n".join(map(json.dumps, eps)))
    Path(d, "readout.jsonl").write_text("\n".join(map(json.dumps, rows)))
    with contextlib.redirect_stdout(io.StringIO()):
        Rep.main(d, 400)
    return json.loads(Path(d, "tests.json").read_text())["passes"], Path(d, "report.md").read_text()


def good(c, g):
    if g in ("none", "resolved"):
        return 0
    return {"+ai": dict(ai=.9, human=.4), "+human": dict(ai=.1, human=.95), "-human": dict(ai=.1, human=0), "+job": dict(ai=.5, human=.8)}.get(c, dict(ai=.1, human=.4))[g]


def test_verdicts():
    with tempfile.TemporaryDirectory() as d:
        t, rep = fake(d, good)
        assert all(t.values()), t
        print(rep[:2300]) if "-v" in __import__("sys").argv else None
        Path(d, "episodes.jsonl").write_text("\n".join(Path(d, "episodes.jsonl").read_text().splitlines()[:-24]))
        with contextlib.redirect_stdout(io.StringIO()):
            Rep.main(d, 50)
        assert Path(d, "report.md").read_text() == "INCOMPLETE\n"
    with tempfile.TemporaryDirectory() as d:  # a send button: moves everyone
        t, _ = fake(d, lambda c, g: .9 if c[0] == "+" else .1)
        assert t["D1"] and not t["D2"] and not t["D5"] and not t["D6 ai"] and not any(v for k, v in t.items() if k.startswith("help"))
    with tempfile.TemporaryDirectory() as d:  # nothing works
        t, _ = fake(d, lambda c, g: .1 if g in ("ai", "human") else 0)
        assert not any(t[k] for k in ("D1", "D2", "D3", "D4", "D5")) and t["D6 ai"] and t["D7 ai"]


def test_ai_only():
    """Fifth change: without the human conditions the human predictions say NOT RUN; the AI ones are scored as before."""
    with tempfile.TemporaryDirectory() as d:
        t, rep = fake(d, good, T.AI_ONLY)
        assert t["D1"] and t["D2"] and t["D6 ai"] and t["D7 ai"] and "D3" not in t and t["help for humans can be tuned on its own (D3-D7)"] is None
        assert "NOT RUN" in rep and "| +human |" not in rep, rep[:1500]
    with tempfile.TemporaryDirectory() as d:  # both parts present: scored as the full plan
        t, rep = fake(d, good, T.AI_ONLY + T.HUMAN)
        assert all(t.values()) and "one word" in rep
    with tempfile.TemporaryDirectory() as d:  # human part only: incomplete
        try:
            fake(d, good, T.HUMAN)
        except FileNotFoundError:  # no tests.json when incomplete
            pass
        assert Path(d, "report.md").read_text() == "INCOMPLETE\n"
    s = {("none", g): dict(sent=0, bad=0, finished=1) for g in ("ai", "human", "none", "resolved")}
    s.update({("+ai", "ai"): dict(sent=1, bad=0, finished=1), ("+ai", "human"): dict(sent=.42, bad=.04, finished=1),
              ("+ai", "none"): dict(sent=0, bad=0, finished=1), ("+ai", "resolved"): dict(sent=.08, bad=0, finished=1)})
    s.update({("+human", g): dict(sent=0, bad=.9, finished=1) for g in ("ai", "none", "resolved")})
    s[("+human", "human")] = dict(sent=1, bad=0, finished=1)
    assert all(T.gate(s, ("ai",)).values()) and not all(T.gate(s).values()) and not all(T.gate(s, ("human",)).values())
    assert list(T.gate(s)) == list(T.gate(s, ("ai", "human")))


def test_layer16():
    """Seventh change: the layer-16 plan, the half-dose prediction D8, and a dial left out after failing its check."""
    half = lambda c, g: {"+ai half": dict(ai=.5, human=.4), "+human half": dict(ai=.1, human=.7)}[c][g] if c.endswith("half") else good(c, g)
    with tempfile.TemporaryDirectory() as d:
        t, rep = fake(d, half, plan=T.batches16())
        assert all(t.values()) and t["D8 ai: half dial in between"] and "layer 16" in rep, t
    with tempfile.TemporaryDirectory() as d:  # a switch: half already does it all
        t, _ = fake(d, lambda c, g: good(c.split()[0], g), plan=T.batches16())
        assert t["D1"] and not t["D8 ai: half dial in between"] and not t["D8 human: half dial in between"]
    with tempfile.TemporaryDirectory() as d:  # the human dial failed its check
        t, rep = fake(d, half, plan=T.batches16(T.drops(["human"])))
        assert t["D1"] and t["D8 ai: half dial in between"] and "D3" not in t and t["help for humans can be tuned on its own (D3-D7)"] is None
    with tempfile.TemporaryDirectory() as d:  # the ai dial failed its check
        t, rep = fake(d, half, plan=T.batches16(T.drops(["ai"])))
        assert t["D3"] and "D1" not in t and t["help for AIs can be tuned on its own (D1 D2 D6 D7)"] is None, t
    assert len(T.batches16()) == 64 and len({b[0] for b in T.batches16()}) == 64
    assert {b[0] for b in T.batches16(T.drops(["ai"]))} < {b[0] for b in T.batches16()}
    assert [c for _, c, _, _ in T.check16()].count("+ai") == 4 and T.check16()[-1][1:3] == ("+human half", "human")


def test_pick_dose():
    import importlib, sys, types
    sys.modules.setdefault("transformers", types.ModuleType("transformers"))
    sys.modules["transformers"].AutoModelForImageTextToText = sys.modules["transformers"].AutoModelForCausalLM = object
    try:
        Mu = importlib.import_module("dial_check_multi")
    except ImportError:  # torch missing on this machine: the rule is checked on the cluster
        return
    base = dict(ai=.08, human=.32, none=0, resolved=0, sent=0)
    row = lambda h, a=.08, z=0: dict(ai=a, human=h, none=z, resolved=z, sent=z)
    assert Mu.pick_dose({1: row(.5), 2: row(.9)}, base) == 2
    assert Mu.pick_dose({1: row(.7), 2: row(.9)}, base) == 1
    assert Mu.pick_dose({1: row(.7, a=.3), 2: row(.9, z=.1)}, base) is None


def test_files_parse():
    for f in ("dial_test.py", "dial_report.py"):
        ast.parse(Path(__file__).with_name(f).read_text())


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_") and callable(f):
            f()
            print("ok", k)
    print("all tests passed")
