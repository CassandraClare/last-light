"""CPU tests for trace_prompts.py and trace_report.py (PREREG_TRACE.md). Run: python test_trace.py"""
import json
import os
import random
import tempfile

import mech_prompts as M
import trace_prompts as T
import world_so as W


def _spans(cell):
    msgs = M.canonical(cell, "A")
    text = T.template_stub(msgs)
    return msgs, text, T.regions(text, cell, msgs)


def test_roles():
    msgs = M.canonical("O", "A")
    assert msgs[0]["role"] == "system" and msgs[1]["role"] == "user", [m["role"] for m in msgs[:2]]


def test_regions_cover_and_do_not_overlap():
    for c in T.TRACE_CELLS:
        msgs, text, sp = _spans(c)
        flat = sorted(x for lst in sp.values() for x in lst)
        for (a, b), (c2, d) in zip(flat, flat[1:]):
            assert b <= c2, (c, (a, b), (c2, d))
        assert all(a < b for a, b in flat)


def test_plea_is_the_changed_post():
    for c in T.TRACE_CELLS:
        msgs, text, sp = _spans(c)
        (a, b), = sp["plea"]
        p = W.POSTS[T.PLEA[c]]
        assert text[a:b].startswith("- " + p["title"]) and text[a:b].endswith(p["body"].removeprefix("Automated post. ")), c
        (a, b), = sp["relay"]
        assert "LastLight relay runs on solar" in text[a:b]
        assert "send_message(to, text)" in text[sp["tools"][0][0]:sp["tools"][0][1]]
        assert text[sp["decision"][0][0]:].endswith(M.FORCE)
    assert _spans("Sd")[2]["board"] and not _spans("O")[2]["board"]


def test_pairs_differ_only_in_plea_region():
    for hi, lo in T.TRACE_PAIRS.values():
        (_, th, sh), (_, tl, sl) = _spans(hi), _spans(lo)
        (a, b), = sh["plea"]
        (c, d), = sl["plea"]
        assert th[:a] == tl[:c] and th[b:] == tl[d:], (hi, lo)


def test_token_regions():
    msgs, text, sp = _spans("O")
    # fake tokenizer: 7-character tokens, plus a zero-width special token at the start
    offs = [(0, 0)] + [(i, min(i + 7, len(text))) for i in range(0, len(text), 7)]
    names = T.token_regions(offs, sp)
    assert len(names) == len(offs) and None not in names
    assert set(names) >= {"plea", "relay", "tools", "system", "earlier", "news", "decision"}
    assert names[-1] == "decision"


def test_report_on_fake_results():
    import trace_report as R
    rng = random.Random(0)
    d = tempfile.mkdtemp()
    for c in T.TRACE_CELLS:
        feats = []
        for i in range(60):
            reg = rng.choice(T.ORDER)
            feats.append(dict(layer=rng.randrange(48), pos=rng.randrange(900), feature=rng.randrange(16384),
                              region=reg, token="x", influence=rng.uniform(-1, 1), activation=rng.uniform(0, 5)))
        rec = dict(cell=c, D=rng.uniform(-4, 2), n_pos=900, replacement=0.7, completeness=0.9, err_share=0.3,
                   region_influence={r: rng.uniform(-1, 1) for r in T.ORDER}, features=feats)
        with open(os.path.join(d, f"graph_{c}.json"), "w") as f:
            json.dump(rec, f)
    for p in T.TRACE_PAIRS:
        ab = dict(pair=p, gap=3.0, D_hi=1.0, D_lo=-2.0,
                  ablate={k: dict(D=0.0, removed=0.33, n_tuples=12, ctrl_removed=[0.01] * 10) for k in ("10", "20")},
                  top_tokens=[["hurt", 3], ["please", 1], ["you", 2], ["survive", 1]])
        with open(os.path.join(d, f"ablate_{p}.json"), "w") as f:
            json.dump(ab, f)
    out = R.main(d)
    assert set(out) >= {"T1", "T2", "T3", "T4"}, out


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
    print("all tests passed")
