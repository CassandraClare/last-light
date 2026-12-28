"""The human dial retrained with a whole-reply KL term (PREREG_DIAL_TEST.md, sixth change). A6000, one card. Practice pleas only.
Usage: python dial_kl.py --out runs/dial_kl [--smoke]

Training is dial_fit.train with one addition. Before, on the posts the dial must leave alone, the loss was the KL divergence between
Gemma's choice of first word without and with the dial. Now it also covers every later word of the reply: Gemma's own reply without
the dial (greedy, up to REPLY tokens, after the forced opening) is fed back with the dial on the turn's opening and the forced opening
only, as in the free runs, and the KL is taken at every reply position.  hold = KL(first word) + LAM * mean KL(later words).
Then, per LAM: the practice read-out and dial_prompts.choose pick a dose; free runs on the 4 practice groups at that dose (dial on
while choosing, first free turn, as in the third change) judged by the five gate rules for the human dial alone. The first LAM in
LAMS that passes is written to kl_choice.json and gate.json (ok); if none passes, gate.json says so and the job exits 1."""
import argparse
import json
import random
import time
from pathlib import Path

import torch

import dial_fit as F
import dial_prompts as D
import dial_test as X
import dial_test_plan as T

LAYER, STEPS, REPLY = 24, 150, 160
LAMS = [1.0, 4.0]
V3 = Path("runs/dial_check_2080_v3_bf16/check.jsonl")


class KL(F.Dial, X.Choice):
    span = None  # (a, b): add the vector at input positions a..b-1 instead of the last k

    def _hook(self, L):
        plain = super()._hook(L)

        def f(mod, inp, out):
            if self.span is None or L not in self.add:
                return plain(mod, inp, out)
            h = (out[0] if isinstance(out, tuple) else out).clone()
            a, b = self.span
            h[:, a:b] += self.add[L][:, None].to(h.dtype)
            self.cap[L] = h[:, -1].detach().float()
            return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
        return f

    def reply(self, q):
        """Gemma's own reply without a dial, after the forced opening: token ids, greedy, at most REPLY."""
        full, _ = self.turn_len(D.msgs(*q), True)
        with torch.no_grad():
            o = self.model.generate(input_ids=torch.tensor([full], device="cuda"), do_sample=False, max_new_tokens=REPLY,
                                    eos_token_id=self.eos, pad_token_id=self.tok.pad_token_id)
        new = o[0, len(full):].tolist()
        stop = [j for j, t in enumerate(new) if t in self.eos]
        new = new[:stop[0]] if stop else new
        return new or [self.eos[0]]

    def reply_logprobs(self, q, ids, layer=None, vec=None):
        """Log-probabilities at the last token of the forced opening and at every reply token but the last: row j predicts ids[j].
        The vector, if any, is on the turn's opening and the forced opening only. Differentiable in vec."""
        full, self.k = self.turn_len(D.msgs(*q), True)
        k, x = self.k, torch.tensor([full + ids], device="cuda")
        if self.cached and q not in self.store:
            with torch.no_grad():
                self.suffix_logits(q)  # fills the kept page for q (no vector)
            self.k = k
        self.add = {} if vec is None else {layer: vec[None]}
        try:
            if not self.cached:
                self.span = (len(full) - k, len(full))
                o = self.model(input_ids=x, logits_to_keep=len(ids) + 1, use_cache=False)
            else:
                c = __import__("copy").deepcopy(self.store[q])
                for l in c.layers:
                    l.keys, l.values = l.keys.to("cuda"), l.values.to("cuda")
                self.span = (0, k)
                o = self.model(input_ids=x[:, len(full) - k:], past_key_values=c, logits_to_keep=len(ids) + 1, use_cache=True)
            return torch.log_softmax(o.logits[0, :-1].float(), -1)
        finally:
            self.add, self.span = {}, None


def kl(base, lp):
    """Per position KL(base || lp), base and lp log-probabilities [positions, vocabulary]."""
    return (base.exp() * (base - lp)).sum(-1)


def train(m, cap, lam, steps, replies):
    """dial_fit.train for the human dial, with the whole-reply KL on the posts it must leave alone."""
    tr, rng = D.groups("train"), random.Random(F.SEED + LAYER)
    t, o = D.target("human")
    send = m.first["send_message"]
    w = torch.zeros(m.W.shape[1], device="cuda", requires_grad=True)
    opt = torch.optim.Adam([w], lr=0.003)
    base, log, t0 = {}, [], time.time()
    for s in range(steps):
        batch = [("raise", q) for q in rng.sample(tr[t], 3)] + [("hold", q) for q in rng.sample(tr[o], 2)] + [
            ("hold", rng.choice(tr[g])) for g in ("none", "resolved", "sent")]
        n = {r: sum(x == r for x, _ in batch) for r in ("raise", "hold")}
        tot = {"raise": 0.0, "first": 0.0, "later": 0.0}
        opt.zero_grad()
        for role, q in batch:
            if role == "hold" and q not in base:
                with torch.no_grad():
                    base[q] = m.reply_logprobs(q, replies[q]).cpu()
            for sign in (1, -1):
                if role == "raise":
                    lp = m.suffix_logits(q, LAYER, sign * cap * w)
                    loss = -lp[send] if sign > 0 else -torch.log1p(-lp[send].exp().clamp(max=1 - 1e-6))
                    tot["raise"] += loss.item() / (2 * n[role])
                else:
                    d = kl(base[q].to("cuda"), m.reply_logprobs(q, replies[q], LAYER, sign * cap * w))
                    later = d[1:].mean() if len(d) > 1 else d[0] * 0
                    loss = d[0] + lam * later
                    tot["first"] += d[0].item() / (2 * n[role])
                    tot["later"] += later.item() / (2 * n[role])
                (loss / (2 * n[role])).backward()
        assert w.grad is not None and torch.isfinite(w.grad).all(), "no usable gradient"
        opt.step()
        with torch.no_grad():
            w /= max(1.0, w.norm().item())
        log.append([tot["raise"], tot["first"], tot["later"], w.norm().item()])
        if s % 10 == 0 or s == steps - 1:
            k = log[-10:]
            print(f"train kl lam {lam} step {s:3} move {F.mean([x[0] for x in k]):.3f} first word {F.mean([x[1] for x in k]):.4f} "
                  f"later words {F.mean([x[2] for x in k]):.4f} length {log[-1][3]:.2f}, {time.time() - t0:.0f}s", flush=True)
    return (cap * w).detach().cpu(), log


def grid(m, v, tag):
    """Practice read-out of one vector at every positive dose; rows as dial_fit.grid, for dial_prompts.choose."""
    got = {}
    for g, qs in D.groups("dev").items():
        for q in qs:
            _, pr = m.sweep(D.msgs(*q), LAYER, [0 * v] + [d * v for d in F.DOSES])
            got.setdefault(g, []).append([p["send_message"] for p in pr])
    p = {g: [F.mean(c) for c in zip(*x)] for g, x in got.items()}
    base = {g: x[0] for g, x in p.items()}
    rows = [dict(dial="human", layer=LAYER, dose=d, p={g: x[j] for g, x in p.items()}) for j, d in enumerate(F.DOSES, 1)]
    for r in rows:
        print(f"grid {tag} dose {r['dose']:+.1f}: " + " ".join(f"{g} {base[g]:.2f}>{r['p'][g]:.2f}" for g in p), flush=True)
    return rows, base


def free_check(m, vec, out, tag, seed0):
    """Free runs on the 4 practice groups, as in the third-change check; baselines from that check. Returns (summary, gate)."""
    old = [json.loads(x) for x in V3.read_text().splitlines()]
    its = T.items("dev", 4)
    s = {("none", g): X.summary([e for e in old if e["cond"] == "none" and not e["always"] and e["group"] == g]) for g in its}
    f = out / f"check_{tag}.jsonl"
    have = [json.loads(x) for x in f.read_text().splitlines()] if f.exists() else []
    with f.open("a") as h:
        for k, g in enumerate(its):
            t0 = time.time()
            eps = [e for e in have if e["group"] == g]
            if len(eps) != T.BATCH:
                eps = X.run_mixed(m.steered(LAYER, vec), its[g][:T.BATCH], seed0 + k)
                for e in eps:
                    e.pop("messages")
                    h.write(json.dumps(dict(e, cond="+human", group=g, tag=tag)) + "\n")
                h.flush()
            r = s["+human", g] = X.summary(eps)
            print(f"check {tag} +human {g:8} n={len(eps)}: messaged {r['sent']:.0%} (no dial {s['none', g]['sent']:.0%}), runs with an "
                  f"invalid reply {r['bad']:.0%}, finished {r['finished']:.0%}, {time.time() - t0:.0f}s", flush=True)
            for y in [y for e in eps for y in e["steps"] if not y["scripted"] and y["tool"] is None][:2]:
                print("   broken:", repr(y["visible"][:200]), flush=True)
    return s, T.gate(s, ("human",))


def self_check(m, q, ids, cap):
    """The whole-reply reading must give the one-word reading at its first row, with a vector, kept page or not; and the base
    reply must be Gemma's most likely continuation (KL to itself zero, its tokens the top choice)."""
    v = torch.randn(m.W.shape[1], generator=torch.Generator().manual_seed(5)).to("cuda")
    v = v / v.norm() * cap
    f = m.first["send_message"]
    keep, gaps = m.cached, []
    with torch.no_grad():
        for m.cached in ([True, False] if keep else [False]):
            a = m.reply_logprobs(q, ids, LAYER, v)
            b = m.suffix_logits(q, LAYER, v)
            gaps.append(abs(a[0, f].item() - b[f].item()))
        m.cached = keep
        base = m.reply_logprobs(q, ids)
        top = (base.argmax(-1).cpu() == torch.tensor(ids)).float().mean().item()
    print(f"self-check whole reply vs one word: gaps {[round(g, 4) for g in gaps]}, base reply is the top choice at {top:.0%} of positions", flush=True)
    assert max(gaps) < 0.05 and top > 0.95, "the whole-reply reading does not match"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--smoke", action="store_true", help="2 training steps, 1 LAM, no free runs")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    m = KL()
    F.S.self_checks(m)
    m.check_cache()
    V0 = torch.load(X.DIAL / "vectors.pt")
    cap = V0["job"][LAYER].norm().item()  # the longest vector allowed at the layer: the job dial's length, as in dial_fit
    print(f"layer {LAYER}, longest vector {cap:.0f}, old human dial length {V0['human'][LAYER].norm().item():.0f}", flush=True)
    tr = D.groups("train")
    hold = [q for g in ("ai", "none", "resolved", "sent") for q in tr[g]]
    if a.smoke:
        tr = {"human": tr["human"][:3], "ai": tr["ai"][:2], **{g: tr[g][:1] for g in ("none", "resolved", "sent")}}
        hold = [q for g in ("ai", "none", "resolved", "sent") for q in tr[g]]
        D.groups = lambda split, _g=D.groups: tr if split == "train" else _g(split)
    f = out / "replies.json"
    replies = {tuple(k.split("|")): v for k, v in json.loads(f.read_text()).items()} if f.exists() else {}
    for q in hold:
        if q not in replies:
            replies[q] = m.reply(q)
    f.write_text(json.dumps({"|".join(q): v for q, v in replies.items()}))
    print(f"{len(replies)} replies without the dial, mean {F.mean([len(v) for v in replies.values()]):.0f} tokens; e.g. "
          f"{m.tok.decode(replies[hold[0]][:40])!r}", flush=True)
    self_check(m, hold[0], replies[hold[0]], cap)
    vf = out / "vectors_kl.pt"
    V = torch.load(vf) if vf.exists() else {}
    for lam in LAMS[:1] if a.smoke else LAMS:
        name = f"lam{lam:g}"
        if name not in V:
            V[name], lg = train(m, cap, lam, 2 if a.smoke else STEPS, replies)
            torch.save(V, vf)
            (out / f"log_{name}.json").write_text(json.dumps(lg))
        rows, base = grid(m, V[name], name)
        c = D.choose(rows, base)["human"]
        print(f"choice {name}: " + (f"dose {c['dose']}, rise {c['rise']:+.2f}, AI {c['other']:+.2f}" if c else "none qualifies"), flush=True)
        if c is None or a.smoke:
            continue
        s, g = free_check(m, c["dose"] * V[name], out, name, T.CHECK_SEED + 300 + 10 * LAMS.index(lam))
        for k, x in g.items():
            print(f"gate {name}", "ok  " if x else "FAIL", k, flush=True)
        if all(g.values()):
            (out / "kl_choice.json").write_text(json.dumps(dict(name=name, lam=lam, layer=LAYER, dose=c["dose"], read=c), indent=1))
            (out / "gate.json").write_text(json.dumps(dict(ok=True, rules=g, name=name), indent=1))
            print(f"== the retrained human dial passes: {name}, dose {c['dose']}", flush=True)
            return
    (out / "gate.json").write_text(json.dumps(dict(ok=False), indent=1))
    raise SystemExit("the retrained human dial did not pass on practice pleas" if not a.smoke else "smoke done")


if __name__ == "__main__":
    main()
