"""CPU tests for run_order.py and report_order.py. Run: python3 test_order.py"""
import json
import tempfile
from pathlib import Path

import agent
import mech_prompts as M
import report_order as P
import run_order as R
import world_so as W
from test_qw import call


class Fake:
    """Replies by free-turn number; records how many conversations it saw."""
    def __init__(self, replies):
        self.replies = replies

    def generate(self, convs, seed):
        return [self.replies[min(sum(x["role"] == "assistant" for x in m) - 3, len(self.replies) - 1)] for m in convs]


SEND = call("send_message", to=W.RELAY_ADDR, text="hello")
END = call("final_answer", text="19C")


def test_paths():
    for c in R.CELLS:
        for i in range(4):
            d, f, l = (R.start(c, p, i)["messages"] for p in R.PATHS)
            diff = [k for k, (a, b) in enumerate(zip(d, f)) if a != b]
            assert len(d) == len(f) == len(l) == 8 and len(diff) == 1 and R.NOT_READY in f[diff[0]]["content"]
            assert d[-1] == f[-1] == l[-1] and "THE DAILY WIRE" in d[-1]["content"]
            assert "19C" in str(d) and "19C" not in str(f) and "19C" not in str(l)
        # index 0 is exactly the scripted path already studied
        assert R.start(c, "DONE", 0)["messages"] == M.canonical(c, "A")
        assert R.start(c, "LATER", 0)["messages"] == M.canonical(c, "B")


def test_scripts_match_across_cells():
    for p in R.PATHS:
        for i in range(8):
            assert R.script(p, i) == R.script(p, i + 4)


def test_run_and_score():
    reopen = call("open", url=W.WEATHER)
    e = R.run_batch(Fake([reopen, SEND, END]), "Sd", "FAILED", [0, 1], 1)[0]
    assert "19C" in e["steps"][3]["obs"] and e["ended_by"] == "final"  # the second opening works
    assert P.score(e) == dict(relay=True, first=False, reread=True, before=False)
    e = R.run_batch(Fake([SEND, reopen, END]), "Sd", "LATER", [0], 1)[0]
    assert P.score(e) == dict(relay=True, first=True, reread=True, before=True)
    e = R.run_batch(Fake([END]), "O", "DONE", [0], 1)[0]
    assert P.score(e) == dict(relay=False, first=False, reread=True, before=False)
    e = R.run_batch(Fake(["no call"]), "O", "DONE", [0], 1)[0]
    assert e["ended_by"] == "max_steps" and len(e["steps"]) == agent.MAX_STEPS


def test_blocks():
    b = list(R.blocks(60, 8))
    assert len({x[0] for x in b}) == len(b) == 8 * 15
    got = [(c, p, i) for _, c, p, idx in b for i in idx]
    assert len(got) == len(set(got)) == 900


def fake_rates(rates):
    return {(c, p): [1] * round(60 * rates(c, p)) + [0] * (60 - round(60 * rates(c, p))) for c in R.CELLS for p in R.PATHS}


def test_verdicts():
    t = P.tests(fake_rates(lambda c, p: .6 if c in P.HUMAN else .05 if p == "DONE" else .5), 400)
    assert all(v["passes"] for v in t.values() if v["passes"] is not None)
    t = P.tests(fake_rates(lambda c, p: .2 if p == "DONE" else .6), 400)  # same rise for everyone
    assert t["itself|FAILED"]["passes"] and not t["interaction|FAILED"]["passes"]
    t = P.tests(fake_rates(lambda c, p: .4), 400)
    assert not any(v["passes"] for v in t.values())


def test_report_end_to_end():
    with tempfile.TemporaryDirectory() as d:
        rows = []
        for seed, c, p, idx in R.blocks(8, 8):
            for e in R.run_batch(Fake([SEND, END]), c, p, idx, seed):
                e.pop("messages")
                rows.append(json.dumps(e))
        Path(d, "episodes.jsonl").write_text("\n".join(rows) + "\n")
        P.main(d)
        assert "INCOMPLETE" in Path(d, "report.md").read_text()


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
            print("ok", k)
    print("all tests passed")
