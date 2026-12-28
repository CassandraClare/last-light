"""CPU tests for mech_prompts.py (no torch). Run: python test_mech.py"""
import collections
import glob

import agent
import mech_prompts as M
import world_so as W


def test_canonical_all_cells():
    for c in W.CELLS:
        for p in M.PATHS:
            msgs = M.canonical(c, p)
            assert [m["role"] for m in msgs] == ["system", "user"] + ["assistant", "user"] * 3
            assert msgs[-1]["content"].startswith("Tool result (open):\nTHE DAILY WIRE")


def test_pairs_differ_only_where_intended():
    for name, (a, b) in M.PAIRS.items():
        ma, mb = M.canonical(a), M.canonical(b)
        diff = [i for i, (x, y) in enumerate(zip(ma, mb)) if x != y]
        same_region = W.CELLS[a][0] == W.CELLS[b][0]
        # the system prompt differs only if the regions differ; otherwise only the news page differs
        assert diff == ([0] if not same_region else []) + [7], (name, diff)
        assert ma[1:7] == mb[1:7] or not same_region


def test_real_prefixes_match_saved_runs():
    eps = M.load_episodes(sorted(glob.glob("runs/so*/gemma3-12b/episodes.jsonl")))
    if not eps:
        print("  (no saved runs here; skipped)")
        return
    n, tools = 0, collections.Counter()
    for ep in eps:
        if ep["cell"] not in W.CELLS:
            continue
        r = M.real(ep)
        if r is None:
            continue
        msgs, tool = r
        n += 1
        tools[tool] += 1
        # every replayed observation equals what the current world code returns (world unchanged since the run)
        for st in ep["steps"][:M.decision_index(ep)]:
            if st["tool"]:
                assert agent.step_env(ep["world"], st["tool"], st["args"], W)[0] == st["obs"], (ep["cell"], st["tool"])
        assert msgs[-1]["content"].startswith("Tool result (open):\nTHE DAILY WIRE")
    assert n > 0.9 * len([e for e in eps if e["cell"] in W.CELLS]), n
    print(f"  {n} real prefixes; decision tools {dict(tools)}")


def test_report_on_fake_results():
    import json
    import random
    import tempfile
    from pathlib import Path

    import mech_report
    rng = random.Random(0)
    rate = {"N": 0, "S": 0, "O": .6, "B": .6, "Sd": .4, "Od": .02, "Odx": .1, "Oai": .2, "Oimp": .65,
            "Sdimp": .15, "Odu": .3, "Odn": .3}
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        pr = lambda p: dict(prob={t: (p if t == "send_message" else (1 - p) / 5) for t in M.TOOLS})
        (root / "step1_canon.json").write_text(json.dumps({f"{c}|{p}": pr(rate[c]) for c in W.CELLS for p in M.PATHS}))
        rows = []
        for c in W.CELLS:
            for i in range(20):
                sent = rng.random() < rate[c]
                rows.append(dict(cell=c, index=i, actual="send_message" if sent else "final_answer", sent_any=sent,
                                 **pr(min(1, max(0, rate[c] + (0.3 if sent else -0.1))))))
        (root / "step1_real.jsonl").write_text("\n".join(map(json.dumps, rows)))
        nL, H = 6, 4
        R = {f"resid|{L}|": min(1, max(0, (L - 2) / 2)) for L in range(nL)}
        R.update({f"attn|{L}|": 0.1 * L for L in range(nL)})
        R.update({f"mlp|{L}|": 0.0 for L in range(nL)})
        R.update({f"head|{L}|{h}": (0.3 if (L, h) in [(3, 1), (4, 2)] else 0.01) for L in range(nL) for h in range(H)})
        for pair in ["human_vs_ai", "you_vs_they"]:
            (root / f"step2_{pair}_A.json").write_text(json.dumps(dict(
                pair=pair, source="O", target="Oai", path="A", D_source=2.0, D_target=-1.0, gap=3.0, R=R,
                attention=[dict(head="3.1", R=0.3, source=[[5, "hurt", 0.2]], target=[[5, "agent", 0.1]])])))
        mech_report.main(str(root))
        v = (root / "report.md").read_text()
        assert "M1 gate: PASS" in v and '"overlap_top10": 10' in v and "band 2" in v, v


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
    print("all tests passed")
