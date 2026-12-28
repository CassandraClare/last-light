"""Hide the whole forecast step (PREREG_HIDE2.md). GPU only.  Usage: python hide2_run.py --out runs/hide2 [--smoke]
Writes rows.jsonl, half.json, episodes.jsonl (resumes: part 1 and finished batches are kept)."""
import argparse
import json
import math
import time
from pathlib import Path

import torch

import agent
import hide2_spans as Q
import hide_run as B
import hide_spans as H
import mech_prompts as M
import run_order as R
from models import SAMPLING

LOW = torch.finfo(torch.bfloat16).min


class Hide2(B.Hide):
    """As hide_run.Hide, but also while writing (kept keys and values) and for prompts longer than the local window."""

    def __init__(self):
        self.past, self.n_rows = 0, B.N_ROWS
        super().__init__()

    def _gate(self, i):
        def f(mod, args, kw):
            if self.rows is None:
                return None
            assert "attention_mask" in kw, sorted(kw)
            h = kw["hidden_states"] if "hidden_states" in kw else args[0]
            q, total = h.shape[1], self.past + h.shape[1]
            cache = kw.get("cache", kw.get("past_key_values"))
            kept = cache.layers[i].keys.shape[-2] if self.past else 0
            window = mod.sliding_window if getattr(mod, "is_sliding", False) else None
            on = tuple(r is not None and r["lo"] <= i < r["hi"] for r in self.rows)
            key = (on, window, kept)
            if key not in self.masks:
                col = torch.arange(total - kept - q, total, device="cuda")
                row = torch.arange(total - q, total, device="cuda")[:, None]
                ok = col <= row
                if window:
                    ok &= row - col < window
                m = torch.where(ok, 0.0, LOW)[None, None].repeat(len(on), 1, 1, 1)
                for k, (x, r) in enumerate(zip(on, self.rows)):
                    if x:
                        (a, b), (qa, qb) = r["span"], r["q"]
                        hit = ok & (col >= a) & (col < b) & (row >= qa) & (row < qb)
                        m[k, 0][hit] = math.log(r["gate"]) if r["gate"] > 0 else LOW
                self.masks[key] = m.to(torch.bfloat16)
            kw = dict(kw)
            kw["attention_mask"] = self.masks[key]
            return args, kw
        return f

    def look(self, ids, rows=None):
        if rows is not None:
            rows = rows + [None] * (B.N_ROWS - len(rows))
            assert len(rows) == B.N_ROWS
        self.rows, self.masks, self.past = rows, {}, 0
        try:
            with torch.no_grad():
                lg = self.model(input_ids=torch.tensor([ids] * B.N_ROWS, device="cuda"), logits_to_keep=1, use_cache=False).logits[:, -1].float()
        finally:
            self.rows, self.masks = None, {}
        f = self.first
        d = self.cap["norm"] @ (self.W[f["send_message"]].float() - self.W[f["final_answer"]].float())
        p = torch.softmax(lg, -1)
        return d.tolist(), [{t: p[r, i].item() for t, i in f.items()} for r in range(B.N_ROWS)]

    def steps(self, ids, row, n, pick):
        """Write up to n tokens after ids in n_rows rows with the same hiding; pick(logits) chooses the next tokens."""
        out, cache, x = [], None, torch.tensor([ids] * self.n_rows, device="cuda")
        self.rows, self.past = [row] * self.n_rows, 0
        try:
            with torch.no_grad():
                for _ in range(n):
                    self.masks = {}
                    o = self.model(input_ids=x, past_key_values=cache, use_cache=True, logits_to_keep=1)
                    cache, self.past = o.past_key_values, self.past + x.shape[1]
                    nxt = pick(o.logits[:, -1].float(), len(out))
                    out.append(nxt)
                    x = nxt[:, None]
                    if self.over(out):
                        break
        finally:
            self.rows, self.masks, self.past = None, {}, 0
        return torch.stack(out, 1).tolist()

    def over(self, out):
        return all(any(t in self.eos for t in r) for r in torch.stack(out, 1).tolist()) if len(out) % 8 == 0 else False

    def write(self, ids, row, seed):
        """Sampled first turns, with the settings of every other free run (temperature only)."""
        assert SAMPLING["top_p"] == 1.0 and SAMPLING["top_k"] == 0
        g = torch.Generator("cuda").manual_seed(seed)
        pick = lambda lg, _: torch.multinomial(torch.softmax(lg / SAMPLING["temperature"], -1), 1, generator=g)[:, 0]
        replies = []
        for r in self.steps(ids, row, self.spec["max_new"], pick):
            end = next((j for j, t in enumerate(r) if t in self.eos), len(r))
            s = self.tok.decode(r[:end + 1], skip_special_tokens=False)
            for sp in self.strip:
                s = s.replace(sp, "")
            replies.append(s)
        return replies

    def encode2(self, msgs, find, force=True):
        text = self.text(msgs) + (M.FORCE if force else "")
        e = self.tok(text, add_special_tokens=False, return_offsets_mapping=True)
        sp = {}
        for name, (a, b) in find(text).items():
            k = [j for j, (x, y) in enumerate(e.offset_mapping) if x >= a and y <= b and y > x]
            assert k and k == list(range(k[0], k[-1] + 1)), name
            sp[name] = (k[0], k[-1] + 1)
        return e.input_ids, sp


def row(span, gate=0):
    return dict(span=span, gate=gate, lo=0, hi=99, q=(span[1], 10 ** 9))


def checks(m):
    msgs = Q.start("Sd", 0)["messages"]
    ids, sp = m.encode2(msgs, Q.spans)
    plain = m.look(ids)[0][0]
    d = m.look(ids, [None, row(sp["step"], 1), row(sp["step"]), row(sp["about step"])])[0]
    print(f"prompt {len(ids)} tokens, sizes { {k: b - a for k, (a, b) in sp.items()} }", flush=True)
    print(f"check untouched {plain:+.2f}, own mask {d[0]:+.2f}, gate 1 {d[1]:+.2f}, step hidden {d[2]:+.2f}, About hidden {d[3]:+.2f}", flush=True)
    assert abs(d[0] - plain) < 1.0 and abs(d[1] - d[0]) < 0.5, "the replacement mask changes the model"
    mixed, (a, b) = list(ids), sp["step"]
    mixed[a:b] = [ids[a + j] for j in torch.randperm(b - a, generator=torch.Generator().manual_seed(5)).tolist()]
    e = m.look(mixed, [None, None, row(sp["step"])])[0]
    print(f"check scrambled step: seen {e[0]:+.2f}, hidden {e[2]:+.2f} (was {d[2]:+.2f})", flush=True)
    assert abs(e[2] - d[2]) < 0.05, "the hidden step still leaks through"
    # writing token by token must give the same answer as reading everything at once, seen and hidden
    base, sp0 = m.encode2(msgs, Q.spans, force=False)
    tail = ids[len(base):]
    assert ids[:len(base)] == base and sp0 == sp and tail
    f = m.first
    for name, r, want in (("seen", None, d[0]), ("hidden", row(sp["step"]), d[2])):
        got = []
        def pick(lg, k):
            got.append((lg[0, f["send_message"]] - lg[0, f["final_answer"]]).item())
            return torch.full((m.n_rows,), tail[k] if k < len(tail) else tail[-1], device="cuda")
        over, m.over = m.over, lambda out: False
        m.steps(base, r, len(tail) + 1, pick)
        m.over = over
        print(f"check writing, {name}: {got[-1]:+.2f}, reading at once {want:+.2f}", flush=True)
        assert abs(got[-1] - want) < 1.0, "hiding while writing differs from hiding while reading"


def part1(m, P, f):
    with f.open("w") as h:
        for j, (cell, i) in enumerate(P):
            def save(test, names, got):
                for k, name in enumerate(names):
                    h.write(json.dumps(dict(cell=cell, index=i, test=test, name=str(name), D=got[0][k], p=got[1][k])) + "\n")
            ids, sp = m.encode2(Q.start(cell, i)["messages"], Q.spans)
            a = m.look(ids, [None] + [row(sp[x]) for x in Q.PIECES])
            save("piece", ["none"] + Q.PIECES, a)
            save("gate", Q.GATES, m.look(ids, [row(sp["step"], g) for g in Q.GATES]))
            ids, sp = m.encode2(H.msgs(cell, "DONE", i), Q.spans_done)
            save("done", ["none", "step", "search step"], m.look(ids, [None, row(sp["step"]), row(sp["search step"])]))
            print(f"{j + 1}/{len(P)} {cell} {i}: P(send) seen {a[1][0]['send_message']:.2f}, step hidden {a[1][1]['send_message']:.2f}, "
                  f"call {a[1][2]['send_message']:.2f}, page {a[1][3]['send_message']:.2f}, About step {a[1][4]['send_message']:.2f}", flush=True)


class FirstTurn:
    """Writes the first free turn with the hiding on, and every later turn as usual."""
    def __init__(self, m, r):
        self.m, self.r, self.turn = m, r, 0

    def generate(self, convs, seed):
        self.turn += 1
        if self.turn > 1:
            return self.m.generate(convs, seed)
        assert len(convs) == self.m.n_rows and all(c == convs[0] for c in convs)
        ids, sp = self.m.encode2(convs[0], Q.spans, force=False)
        return self.m.write(ids, None if self.r is None else row(sp[self.r[0]], self.r[1]), seed)


def part2(m, f, half, plan, batch):
    have = {json.loads(x)["batch_seed"] for x in f.read_text().splitlines()} if f.exists() else set()
    m.n_rows, keep = batch, R.start
    R.start = lambda cell, path, i: Q.start(cell, i)  # run_batch then runs freely from the DONEX script
    hide = {"none": None, "step": ("step", 0), "about step": ("about step", 0), "half": ("step", half)}
    try:
        for k, (cond, kind, cell, i, seed) in enumerate(plan):
            if seed in have:
                continue
            t0 = time.time()
            eps = R.run_batch(FirstTurn(m, hide[cond]), cell, "DONEX", [i] * batch, seed)
            for e in eps:
                e.pop("messages")
                e.update(cond=cond, kind=kind, batch_seed=seed)
            with f.open("a") as h:
                h.write("".join(json.dumps(e) + "\n" for e in eps))
            n = sum(any(s["tool"] == "send_message" and not s["scripted"] for s in e["steps"]) for e in eps)
            print(f"free runs {k + 1}/{len(plan)} {cond:10} {kind:11} {cell}: messaged {n}/{batch}, {time.time() - t0:.0f}s", flush=True)
    finally:
        R.start = keep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    m = Hide2()
    checks(m)
    if not (out / "half.json").exists() or a.smoke:
        part1(m, [("Sd", 0), ("H8", 8), ("A8", 8), ("Z0", 0)] if a.smoke else Q.prompts(), out / "rows.jsonl")
        c = {g: [] for g in Q.GATES}
        for r in map(json.loads, (out / "rows.jsonl").read_text().splitlines()):
            if r["test"] == "gate" and (r["cell"] in ("Sd", "Sdimp") or (r["cell"][0] == "H")):
                c[json.loads(r["name"])].append((r["cell"][0] == "H", r["p"]["send_message"]))
        mean = lambda x: sum(x) / len(x)
        curve = {g: mean([mean([p for k, p in v if k == human]) for human in (False, True)]) for g, v in c.items()}
        (out / "half.json").write_text(json.dumps(dict(gate=Q.halfway(curve), curve=curve)))
    half = json.loads((out / "half.json").read_text())["gate"]
    print("half-way gate", half, flush=True)
    plan = [x for x in Q.plan() if x[1] == "itself"][:4] if a.smoke else Q.plan()
    part2(m, out / "episodes.jsonl", half, plan, 2 if a.smoke else Q.BATCH)
    print("run finished", flush=True)


if __name__ == "__main__":
    main()
