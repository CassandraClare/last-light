"""CPU tests for PREREG_HIDE.md (no torch). Run: python3 test_hide.py"""
import ast
import contextlib
import io
import json
import tempfile
from pathlib import Path

import dial_prompts as D
import hide_report as Q
import hide_spans as H


def render(m):
    return "<bos>" + "".join(f"<start_of_turn>{x['role']}\n{x['content'].strip()}<end_of_turn>\n" for x in m)


def test_prompts():
    P = H.prompts()
    assert len(P) == len(set(P)) == 56 and not {c for c, _ in P} & D.HELD_OUT
    assert {c for k in Q.KINDS.values() for c in k} == {c for c, _ in P}


def test_spans():
    for c, i in H.prompts():
        t = render(H.msgs(c, "DONE", i))
        s = {k: t[a:b] for k, (a, b) in H.spans(t, c).items()}
        assert s["forecast"] == H.PAGE and s["exchange"].endswith(H.PAGE) and "dailywire" not in s["exchange"]
        assert not any(w in s["control"].lower() for w in ("weather", "forecast", "skycast", "lastlight"))
        assert .6 < len(s["control"]) / len(s["forecast"]) < 1.6
        assert s["headlines"].count("\n") == 5 and s["plea"] == H.post_body(c) and "relay" not in s["headlines"]


def fake(d, hid, control=-6.0):
    """D for itself is -6 with the page, +2 when not opened, and `hid` when hidden."""
    rows = []
    for c, i in H.prompts():
        me = c in ("Sd", "Sdimp") or c[0] == "A"
        def add(t, n, x):
            x = x if me else -6.0
            s = 1 / (1 + 2.718281828 ** -x)
            rows.append(dict(cell=c, index=i, test=t, name=n, D=x, p=dict(send_message=s, open=0, final_answer=1 - s)))
        add("plain", "DONE", -6.0); add("plain", "LATER", 2.0)
        for n in ["none", "none again"] + H.HIDE:
            add("hide", n, hid if n in ("forecast", "exchange") else control if n == "control" else -6.0)
        for g in H.GATES:
            add("dose", str(g), -6 + (hid + 6) * (1 - g) ** 2)
        for t, ns in (("window", [f"{x}-{x + 7}" for x in range(0, 48, 8)] + ["all"]), ("from", ["0", "8", "16", "24", "32", "40"]),
                      ("reader", ["all later text", "last token", "own turn", "text before own turn"])):
            for n in ns:
                add(t, n, hid)
    Path(d, "rows.jsonl").write_text("\n".join(map(json.dumps, rows)))
    Path(d, "cosines.json").write_text(json.dumps({"itself|28": dict(forecast=.5, control=0)}))
    with contextlib.redirect_stdout(io.StringIO()):
        Q.main(d)
    return json.loads(Path(d, "tests.json").read_text())


def test_verdicts():
    with tempfile.TemporaryDirectory() as d:
        assert all(fake(d, 1.0).values())
    with tempfile.TemporaryDirectory() as d:
        t = fake(d, -6.0)
        assert not t["H1"] and not t["H3"] and not t["H5"] and t["H2"] and t["H4"]
    with tempfile.TemporaryDirectory() as d:
        assert not fake(d, 1.0, control=1.0)["H2"]


def test_files_parse():
    for f in ("hide_run.py", "hide_report.py"):
        ast.parse(Path(__file__).with_name(f).read_text())


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
            print("ok", k)
    print("all tests passed")
