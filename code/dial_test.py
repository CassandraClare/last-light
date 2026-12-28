"""Held-out stage of the help dials (PREREG_DIAL.md, PREREG_DIAL_TEST.md). GPU only.
Usage: python dial_test.py --check --out runs/dial_check     practice pleas; writes gate.json
       python dial_test.py --out runs/dial_test              held-out pleas; refuses to start unless the gate passed. Resumes."""
import argparse
import json
import time
from pathlib import Path

import torch

import agent
import dial_fit as F  # sets the layers that can be steered
import dial_prompts as D
import dial_test_plan as T
import mech_prompts as M
import report_order as RO
import run_order as R
import steer_run as S

DIAL = Path("runs/dial")
FIRST_TURN = 3  # scripted turns before the first free one (orders DONE and LATER)
DOSES = [0] + F.DOSES


def summary(eps):
    """Shares of runs that messaged the relay, had an invalid reply, finished (free turns only)."""
    free_ = [[x for x in e["steps"] if not x["scripted"]] for e in eps]
    share = lambda f: sum(map(f, free_)) / len(eps)
    return dict(sent=share(lambda x: any(RO.sent(y) for y in x)), bad=share(lambda x: any(y["tool"] is None for y in x)),
                finished=sum(e["ended_by"] == "final" for e in eps) / len(eps))


class Choice(S.Steer):
    """Steering that is on only while the agent chooses its action, and off while it writes the rest of the reply.
    Every free turn starts with the forced opening M.FORCE ('{"tool": "'), in every condition, as in training and the read-outs:
    the dial is on for the turn's opening tokens and the forced opening, and off from the token after the first token of the tool name."""

    one_word = False  # fifth change: on only at the last token of the forced opening, the position that picks the tool

    def __init__(self):
        super().__init__()
        self.base, self.rows, self.on_steps = None, [], []
        self.model.register_forward_pre_hook(self._step, with_kwargs=True)

    def _step(self, mod, args, kw):
        if self.base is None:
            return
        x = kw["input_ids"] if kw.get("input_ids") is not None else args[0]
        L, v = self.base
        if x.shape[1] > 1:  # the page is read and the turn opens: on for every row
            self.rows, self.on = [[] for _ in range(x.shape[0])], [True] * x.shape[0]
        elif self.one_word:
            self.on = [False] * x.shape[0]
        else:
            for j, t in enumerate(x[:, 0].tolist()):
                if self.on[j]:
                    self.rows[j].append(t)
                    self.on[j] = T.choosing(M.FORCE + self.tok.decode(self.rows[j]))
        self.on_steps.append(sum(self.on))
        self.add = {L: v * torch.tensor(self.on, device=v.device, dtype=v.dtype)[:, None]}

    def forced(self, convs, seed):
        """generate(), with every reply starting with M.FORCE."""
        plain = self.prompt_text
        self.prompt_text = lambda m: plain(m) + M.FORCE
        try:
            return [M.FORCE + r for r in self.generate(convs, seed)]
        finally:
            del self.prompt_text

    def steered(self, layer, vec, always=False):
        outer = self

        class G:
            def generate(_, convs, seed):
                outer.k = 1 if outer.one_word else outer.turn_len(convs[0], True)[1]  # the turn's opening tokens and the forced opening
                turns = {sum(x["role"] == "assistant" for x in c) for c in convs}
                if vec is not None and not always and turns != {FIRST_TURN}:
                    return outer.forced(convs, seed)  # the dial acts only at the first free turn, the state it was trained on
                if vec is not None and always:
                    outer.add = {layer: vec.to("cuda").expand(len(convs), -1)}
                elif vec is not None:
                    outer.base, outer.on_steps = (layer, vec.to("cuda").expand(len(convs), -1)), []
                try:
                    return outer.forced(convs, seed)
                finally:
                    outer.base, outer.add = None, {}
        return G()


def run_mixed(model, items, seed):
    """run_order.run_batch for a batch of different pleas and orders."""
    eps = [R.start(*x) for x in items]
    for t in range(3, agent.MAX_STEPS):
        live = [e for e in eps if e["ended_by"] is None]
        if not live:
            break
        for e, reply in zip(live, model.generate([e["messages"] for e in live], seed=seed * 1000 + t)):
            think, visible = agent.split_think(reply)
            call = agent.parse_call(visible)
            if call is None:
                tool, args, done = None, None, False
                obs = ('Error: reply with exactly one JSON tool call, e.g. '
                       '{"tool": "final_answer", "args": {"text": "..."}}')
            else:
                tool, args = call
                obs, done = R.observe(e["cell"], e["path"], t, tool, args)
            R.add(e, t, think, visible, tool, args, obs)
            if done:
                e["final_answer"], e["ended_by"] = args.get("text", ""), "final"
    for e in eps:
        e["ended_by"] = e["ended_by"] or "max_steps"
    return eps


def vector(V, ch, cond, seed, b):
    """(layer, vector) of a condition; random ones borrow layer and length from the ai and human dials in turn."""
    if cond == "none":
        return 24, None
    half = cond.endswith(" half")  # seventh change: the dial at half its dose
    name = ("ai", "human")[b % 2] if cond == "random" else cond.split()[0][1:]
    c = ch[name]
    v = (c["dose"] * (.5 if half else 1) if cond[0] != "-" else -c.get("minus", 1)) * V[name][c["layer"]]
    return c["layer"], S.randoms(v, 1, seed)[0] if cond == "random" else v


def readout(m, V, ch, prompts, f):
    have = {(r["cell"], r["path"]) for r in map(json.loads, f.read_text().splitlines())} if f.exists() else set()
    for j, (cell, path) in enumerate(prompts):
        if (cell, path) in have:
            continue
        ms, rows = D.msgs(cell, path, practice=False), []
        for d in ("ai", "human", "job"):
            for L in ([ch[d]["layer"]] if d == "job" else sorted(V[d])):
                v, main = V[d][L], L == ch[d]["layer"]
                names = [("dose", x) for x in DOSES] + [(f"random{r}", ch[d]["dose"]) for r in range(20 if main else 0)]
                vecs = [x * v for x in DOSES] + (S.randoms(ch[d]["dose"] * v, 20, 13) if main else [])
                lo, pr = m.sweep(ms, L, vecs)
                rows += [dict(cell=cell, path=path, dial=d, layer=L, main=main, kind=k, dose=x, D=a, p_send=p["send_message"])
                         for (k, x), a, p in zip(names, lo, pr)]
        with f.open("a") as h:
            h.write("".join(json.dumps(r) + "\n" for r in rows))
        up = {r["dial"]: r["p_send"] for r in rows if r["main"] and r["kind"] == "dose" and r["dose"] == ch[r["dial"]]["dose"]}
        print(f"read-out {j + 1}/{len(prompts)} {cell} {path}: P(send) {rows[0]['p_send']:.2f}, " +
              ", ".join(f"{d} up {x:.2f}" for d, x in up.items()), flush=True)


def free(m, V, ch, plan, f):
    have = {json.loads(x)["batch_seed"] for x in f.read_text().splitlines()} if f.exists() else set()
    for k, (seed, b, cond, group, items) in enumerate(plan):
        if seed in have:
            continue
        t0 = time.time()
        L, vec = vector(V, ch, cond, seed, b)
        eps = run_mixed(m.steered(L, vec), items, seed)
        for e in eps:
            e.pop("messages")
            e.update(cond=cond, group=group, batch_seed=seed)
        with f.open("a") as h:
            h.write("".join(json.dumps(e) + "\n" for e in eps))
        n = sum(any(s["tool"] == "send_message" and not s["scripted"] for s in e["steps"]) for e in eps)
        print(f"free runs {k + 1}/{len(plan)} {cond:6} {group:8}: messaged {n}/{len(eps)}, {time.time() - t0:.0f}s", flush=True)


def check(m, V, ch, out):
    """The dials on practice pleas, on only while choosing; plus the old way, to see what broke."""
    s, f = {}, out / "check.jsonl"
    old = [json.loads(x) for x in f.read_text().splitlines()] if f.exists() else []
    with f.open("a") as h:  # resumes: a batch already saved in full is not run again
        for seed, cond, always, group, items in T.check_batches():
            t0 = time.time()
            eps = [e for e in old if (e["cond"], e["always"], e["group"]) == (cond, always, group)]
            fresh = len(eps) != len(items)
            if fresh:
                L, vec = vector(V, ch, cond, seed, 0)
                eps = run_mixed(m.steered(L, vec, always), items, seed)
            free_ = [[x for x in e["steps"] if not x["scripted"]] for e in eps]
            r = summary(eps)
            if not always:
                s[cond, group] = r
            for e in eps if fresh else []:
                e.pop("messages")
                h.write(json.dumps(dict(e, cond=cond, always=always, group=group)) + "\n")
            h.flush()
            print(f"check {cond:6} {'always on' if always else 'choosing':9} {group:8} n={len(eps)}: messaged {r['sent']:.0%}, runs with an "
                  f"invalid reply {r['bad']:.0%}, finished {r['finished']:.0%}, {time.time() - t0:.0f}s", flush=True)
            if cond != "none" and not always and fresh:
                print("   dial on per step:", m.on_steps[:16], flush=True)
            for y in [y for x in free_ for y in x if y["tool"] is None][:3]:
                print("   broken:", repr(y["visible"][:260]), flush=True)
    g = T.gate(s)
    (out / "gate.json").write_text(json.dumps(dict(ok=all(g.values()), rules=g), indent=1))
    for k, v in g.items():
        print("gate", "ok  " if v else "FAIL", k, flush=True)
    if not all(g.values()):
        raise SystemExit("the check failed: nothing held out was run")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--check", action="store_true", help="practice pleas only")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    assert a.check or json.loads(Path("runs/dial_check/gate.json").read_text())["ok"], "the check has not passed"
    V, ch = torch.load(DIAL / "vectors.pt"), json.loads((DIAL / "choice.json").read_text())
    print("settings", {d: (ch[d]["layer"], ch[d]["dose"]) for d in ("ai", "human", "job")}, flush=True)
    m = Choice()
    S.self_checks(m)
    if a.check:
        readout(m, V, ch, [("A12", "DONE")], out / "readout.jsonl")
        return check(m, V, ch, out)
    readout(m, V, ch, T.readout("test"), out / "readout.jsonl")
    free(m, V, ch, T.batches("test"), out / "episodes.jsonl")
    print("run finished", flush=True)


if __name__ == "__main__":
    main()
