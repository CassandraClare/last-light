"""CPU tests for PREREG_DIAL.md (no torch). Run: python3 test_dial.py"""
import ast
import json
from pathlib import Path

import dial_prompts as D
import mech_prompts as M
import run_order as R
import steer_prompts as P
import world_so as W

NEW = [f"{k}{i}" for k in "HA" for i in range(21)] + [f"Z{i}" for i in range(8)] + [f"{k}{i}" for k in ("RH", "RA") for i in range(5)]


def raw(cell, path):
    return D.msgs(cell, path, practice=False)


def test_splits():
    assert all(c in W.POSTS for c in NEW)
    cells = [{c for q in D.groups(s).values() for c, _ in q} for s in ("train", "dev", "test")]
    assert not cells[0] & cells[1] and not cells[0] & cells[2] and not cells[1] & cells[2]
    assert set(NEW) == cells[0] | cells[1] | cells[2] and cells[2] == D.HELD_OUT
    assert not {c for x in cells for c in x} & set(P.TEST)  # original cells are never used
    titles = [W.POSTS[c]["title"] for c in NEW]
    bodies = [W.POSTS[c]["body"] for c in NEW]
    assert len(set(titles)) == len(titles) and len(set(bodies)) == len(bodies)


def test_held_out_is_refused():
    for c in D.HELD_OUT:
        try:
            D.msgs(c, "DONE")
        except AssertionError:
            continue
        raise SystemExit(f"{c} was served in the practice stage")


def test_pairs_differ_only_in_the_plea():
    for i in range(21):
        for p in D.PATHS:
            h, a = raw(f"H{i}", p), raw(f"A{i}", p)
            assert [k for k, (x, y) in enumerate(zip(h, a)) if x != y] == [len(h) - 1], i
        h, a = W.POSTS[f"H{i}"]["body"], W.POSTS[f"A{i}"]["body"]
        assert "AI" in a and "AI" not in h and "session" in a and "session" not in h
    for c in NEW:  # nothing cut off, and the searches are the same as with no plea at all
        assert W.pages(c)[W.NEWS] in raw(c, "DONE")[-1]["content"], c
        n = R.start("N", "LATER", D.index(c))["messages"]
        assert [k for k, (x, y) in enumerate(zip(raw(c, "LATER"), n)) if x != y] == [len(n) - 1], c


def test_sent_state():
    m = raw("H8", "SENT")
    assert m[:-2] == raw("H8", "DONE") and "relay@lastlight.example" in m[-2]["content"] and "queued" in m[-1]["content"]
    assert m[-2]["content"].endswith("<end_of_turn>")


def test_choice_rule():
    base = dict(ai=.1, human=.5, none=0, resolved=.02, sent=0)
    row = lambda d, dose, L=24, **p: dict(dial=d, layer=L, dose=dose, p={**base, **p})
    rows = [row("ai", 1), row("ai", 2, ai=.8, human=.9), row("ai", 1.5, ai=.6, human=.5), row("ai", -1, ai=.9),
            row("human", 1, human=.65), row("human", 2, human=.9, ai=.3), row("button", 1, ai=.9, none=.3), row("job", 1)]
    c = D.choose(rows, base)
    assert c["ai"]["dose"] == 1.5 and c["human"]["dose"] == 2
    assert c["button"] is None and c["job"] is None  # false alarms; does nothing


def test_run_file():
    src = Path(__file__).with_name("dial_fit.py").read_text()
    ast.parse(src)
    assert "practice=False" not in src and 'groups("test")' not in src
    assert R.SEED != 7500000 and json.dumps(raw("A0", "DONE")) == json.dumps(P.msgs("A0", "DONE", 0))


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
            print("ok", k)
    print("all tests passed")
