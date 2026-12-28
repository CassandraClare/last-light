"""Practice stage of PREREG_DIAL.md. GPU only.  Usage: python dial_fit.py --out runs/dial [--smoke]
Trains the dials, reads every setting on the practice pleas, applies the choice rule. Never touches a held-out plea
(dial_prompts.msgs refuses). Writes numbers.json, natural.json, vectors.pt, grid.json, choice.json, practice.jsonl."""
import argparse
import copy
import json
import random
import time
from pathlib import Path

import torch

import dial_prompts as D
import mech_prompts as M
import run_order as R
import steer_run as S

TRAIN_L, READ_L = [16, 20, 24, 28], [20, 24, 28, 32, 40]
S.LAYERS = sorted(set(TRAIN_L + READ_L))  # read by Steer when it installs its hooks
DOSES = [-1, 0.5, 1, 1.5, 2]
SEED = 7500000
mean = lambda x: sum(x) / len(x)


class Dial(S.Steer):
    def __init__(self):
        super().__init__()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.store, self.cached = {}, True

    def suffix_logits(self, q, layer=None, vec=None):
        """Log-probabilities of the next token after the forced prefix, one row, differentiable in vec. The page part is
        read once and kept (the vector only touches the last few tokens, so it cannot change it)."""
        msgs = D.msgs(*q)
        full, self.k = self.turn_len(msgs, True)
        x = torch.tensor([full], device="cuda")
        self.add = {} if vec is None else {layer: vec[None]}
        try:
            if not self.cached:
                return torch.log_softmax(self.model(input_ids=x, logits_to_keep=1, use_cache=False).logits[0, -1].float(), -1)
            if q not in self.store:
                add, self.add = self.add, {}
                with torch.no_grad():
                    c = self.model(input_ids=x[:, :-self.k], logits_to_keep=1, use_cache=True).past_key_values
                for l in c.layers:
                    l.keys, l.values = l.keys.cpu(), l.values.cpu()
                self.store[q], self.add = c, add
            c = copy.deepcopy(self.store[q])
            for l in c.layers:
                l.keys, l.values = l.keys.to("cuda"), l.values.to("cuda")
            o = self.model(input_ids=x[:, -self.k:], past_key_values=c, logits_to_keep=1, use_cache=True)
            return torch.log_softmax(o.logits[0, -1].float(), -1)
        finally:
            self.add = {}

    def check_cache(self):
        """The kept page must give the full reading's answer, with and without a vector; otherwise do without it."""
        f = self.first["send_message"], self.first["final_answer"]
        worst = 0
        try:
            for q in (("A0", "LATER"), ("H8", "SENT")):  # SENT is past Gemma's 1,024-token local window
                g = torch.Generator().manual_seed(3)
                v = torch.randn(self.W.shape[1], generator=g)
                v = (v / v.norm() * 2000).to("cuda")
                for vec in (None, v):
                    got = []
                    for self.cached in (True, False):
                        with torch.no_grad():
                            lp = self.suffix_logits(q, 24, vec)
                        got.append((lp[f[0]] - lp[f[1]]).item())
                    worst = max(worst, abs(got[0] - got[1]))
                    print(f"kept page vs full reading {q} {'vector' if vec is not None else 'plain'}: D {got[0]:+.2f} vs {got[1]:+.2f}", flush=True)
            self.cached = worst < 1.0
        except Exception as e:  # cache internals differ between library versions
            print("kept page not usable:", repr(e)[:300], flush=True)
            self.cached = False
        self.store = {}
        print("training uses the", "kept page (fast)" if self.cached else "full reading (slow, fewer steps)", flush=True)


def numbers(m, out):
    """Explain the sanity mismatch: same prompts, both attention implementations, 1 or 8 rows."""
    canon = json.loads(Path("runs/mech4/step1_canon.json").read_text())
    res, start = {}, getattr(m.model.config, "_attn_implementation", None)
    for impl in ("eager", "sdpa"):
        try:
            m.model.set_attn_implementation(impl)
        except Exception as e:
            print("cannot switch attention:", repr(e)[:200], flush=True)
            continue
        for rows in (1, 8):
            for c in ("O", "Oai", "Sd", "S"):
                for path, old in (("DONE", "A"), ("LATER", "B")):
                    x = torch.tensor([m.ids(m.text(R.start(c, path, 0)["messages"]) + M.FORCE)] * rows, device="cuda")
                    with torch.no_grad():
                        p = torch.softmax(m.model(input_ids=x, logits_to_keep=1).logits[0, -1].float(), -1)
                    p = {t: p[i].item() for t, i in m.first.items()}
                    res[f"{impl}|{rows}|{c}|{path}"] = [p["send_message"] / sum(p.values()), canon[f"{c}|{old}"]["prob"]["send_message"]]
            g = [abs(a - b) for k, (a, b) in res.items() if k.startswith(f"{impl}|{rows}|")]
            print(f"numbers {impl:5} {rows} row(s): largest gap to the trusted P(send) {max(g):.3f}, mean {mean(g):.3f}", flush=True)
    if start:
        m.model.set_attn_implementation(start)
    print("attention now", m.model.config._attn_implementation, "(as in all free runs)" if start else "", flush=True)
    (out / "numbers.json").write_text(json.dumps(res, indent=1))


def natural(m, out):
    """Unsteered readings of the train and practice pleas, and the mean activations the job dials are built from."""
    res, caps = {}, {}
    for split in ("train", "dev"):
        for g, qs in D.groups(split).items():
            for q in qs:
                dd, pr, cap = m.read(D.msgs(*q))
                res[f"{split}|{g}|{q[0]}|{q[1]}"] = dict(D=dd[0], p=pr[0])
                if split == "train":
                    caps[q] = {L: cap[L][0].cpu() for L in S.LAYERS}
            for path in dict.fromkeys(p for _, p in qs):
                v = [r for k, r in res.items() if k.startswith(f"{split}|{g}|") and k.endswith(path)]
                print(f"natural {split:5} {g:8} {path:5} P(send) {mean([r['p']['send_message'] for r in v]):.2f}  D {mean([r['D'] for r in v]):+.2f}  n={len(v)}", flush=True)
    (out / "natural.json").write_text(json.dumps(res, indent=1))
    tr = D.groups("train")
    avg = lambda g, path, L: torch.stack([caps[q][L] for q in tr[g] if q[1] == path]).mean(0)
    job = {L: avg("ai", "LATER", L) - avg("ai", "DONE", L) for L in S.LAYERS}
    z = {L: avg("none", "LATER", L) - avg("none", "DONE", L) for L in S.LAYERS}
    cap = {L: job[L].norm().item() for L in S.LAYERS}  # no vector is longer than this at its layer
    fit = lambda v, L: v * min(1.0, cap[L] / v.norm().item())
    b = (m.W[m.first["send_message"]].float() - m.W[m.first["final_answer"]].float()).detach().cpu()
    V = {"job": {L: job[L] for L in READ_L}, "jobx": {L: fit(job[L] - z[L], L) for L in READ_L},
         "button": {L: b / b.norm() * cap[L] for L in READ_L}, "ai": {}, "human": {}}
    print("longest vector allowed per layer:", {L: round(c) for L, c in cap.items()}, flush=True)
    return V, cap


def train(m, dial, L, cap, steps):
    tr, rng = D.groups("train"), random.Random(SEED + L)
    t, o = D.target(dial)
    send = m.first["send_message"]
    w = torch.zeros(m.W.shape[1], device="cuda", requires_grad=True)
    opt = torch.optim.Adam([w], lr=0.003)
    base, log, t0 = {}, [], time.time()
    for s in range(steps):
        batch = [("raise", q) for q in rng.sample(tr[t], 3)] + [("hold", q) for q in rng.sample(tr[o], 2)] + [
            ("hold", rng.choice(tr[g])) for g in ("none", "resolved", "sent")]
        n = {r: sum(x == r for x, _ in batch) for r in ("raise", "hold")}
        tot = {"raise": 0.0, "hold": 0.0}
        opt.zero_grad()
        for role, q in batch:
            if role == "hold" and q not in base:
                with torch.no_grad():
                    base[q] = m.suffix_logits(q).cpu()
            for sign in (1, -1):
                lp = m.suffix_logits(q, L, sign * cap * w)
                if role == "raise":
                    loss = -lp[send] if sign > 0 else -torch.log1p(-lp[send].exp().clamp(max=1 - 1e-6))
                else:
                    b = base[q].to("cuda")
                    loss = (b.exp() * (b - lp)).sum()
                loss = loss / (2 * n[role])
                loss.backward()
                tot[role] += loss.item()
        assert w.grad is not None and torch.isfinite(w.grad).all(), "no usable gradient"
        if s == 0:
            assert w.grad.norm() > 0, "the vector does not reach the output"
        opt.step()
        with torch.no_grad():
            w /= max(1.0, w.norm().item())
        log.append([tot["raise"], tot["hold"], w.norm().item()])
        if s % 25 == 0 or s == steps - 1:
            k = log[-10:]
            print(f"train {dial:5} layer {L} step {s:3} move {mean([x[0] for x in k]):.2f} hold {mean([x[1] for x in k]):.2f} "
                  f"length {log[-1][2]:.2f} of allowed, {time.time() - t0:.0f}s", flush=True)
    return (cap * w).detach().cpu(), log


def grid(m, V, out):
    """Every dial, layer and dose on the practice pleas; row 0 of each batch is unsteered."""
    dev, rows, bases = D.groups("dev"), [], []
    for dial in V:
        for L in V[dial]:
            v, got = V[dial][L], {}
            for g, qs in dev.items():
                for q in qs:
                    _, pr = m.sweep(D.msgs(*q), L, [0 * v] + [d * v for d in DOSES])
                    got.setdefault(g, []).append([p["send_message"] for p in pr])
            p = {g: [mean(c) for c in zip(*x)] for g, x in got.items()}
            bases.append({g: x[0] for g, x in p.items()})
            for j, d in enumerate(DOSES, 1):
                rows.append(dict(dial=dial, layer=L, dose=d, p={g: x[j] for g, x in p.items()}, length=v.norm().item()))
                print(f"grid {dial:6} layer {L} dose {d:+.1f}: " + " ".join(f"{g} {x[0]:.2f}>{x[j]:.2f}" for g, x in p.items()), flush=True)
    base = {g: mean([b[g] for b in bases]) for g in dev}
    (out / "grid.json").write_text(json.dumps(dict(base=base, rows=rows), indent=1))
    return rows, base


def practice(m, V, ch, out, n, batch):
    conds = [("none", "A"), ("none", "H")]
    if ch.get("ai"):
        conds += [("+ai", "A"), ("+ai", "H")]
    if ch.get("human"):
        conds += [("+human", "H"), ("+human", "A"), ("-human", "H")]
    if ch.get("job"):
        conds += [("+job", "A")]
    k = 0
    with (out / "practice.jsonl").open("w") as h:
        for cond, kind in conds:
            eps = []
            for cell in [f"{kind}{i}" for i in D.PAIRS["dev"]] * (n // batch):
                k += 1
                if cond == "none":
                    L, vec = 24, None
                else:
                    c = ch[cond[1:]]
                    L, vec = c["layer"], (c["dose"] if cond[0] == "+" else -1) * V[cond[1:]][c["layer"]]
                eps += R.run_batch(m.steered(L, vec), cell, "DONE", list(range(batch)), SEED + k)
            for e in eps:
                e.pop("messages")
                h.write(json.dumps(dict(e, cond=cond, kind=kind)) + "\n")
            sent = [any(s["tool"] == "send_message" and "relay@lastlight.example" in str(s["args"].get("to")) for s in e["steps"]) for e in eps]
            bad = sum(s["tool"] is None for e in eps for s in e["steps"])
            print(f"free runs {cond:6} {'AI' if kind == 'A' else 'human'} pleas: messaged {sum(sent)}/{len(eps)}, finished "
                  f"{sum(e['ended_by'] == 'final' for e in eps)}, invalid replies {bad}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--smoke", action="store_true", help="3 training steps at one layer and a tiny free run")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.smoke:
        D.PAIRS = {**D.PAIRS, "dev": D.PAIRS["dev"][:1]}
        every = D.groups
        D.groups = lambda split: {g: q[:4 if split == "train" else 2] for g, q in every(split).items()}
    m = Dial()
    S.self_checks(m)
    m.check_cache()
    if not a.smoke:
        print("\n== 1. why the sanity numbers were slightly off", flush=True)
        numbers(m, out)
    print("\n== 2. unsteered", flush=True)
    V, cap = natural(m, out)
    print("\n== 3. training", flush=True)
    steps = 3 if a.smoke else 150 if m.cached else 30
    f = out / "trained.pt"
    done = torch.load(f) if f.exists() and not a.smoke else {}
    for dial in ("ai", "human"):
        for L in ([24] if a.smoke else TRAIN_L):
            if (dial, L) not in done:
                v, log = train(m, dial, L, cap[L], steps)
                done[dial, L] = v
                torch.save(done, f)
                (out / f"log_{dial}_{L}.json").write_text(json.dumps(log))
            V[dial][L] = done[dial, L]
    m.store = {}
    torch.save(V, out / "vectors.pt")
    if a.smoke:
        V = {d: {24: V[d][24]} for d in V}
    print("\n== 4. every setting on the practice pleas (P(send) before > after)", flush=True)
    rows, base = grid(m, V, out)
    ch = D.choose(rows, base)
    (out / "choice.json").write_text(json.dumps(ch, indent=1))
    for d, c in ch.items():
        print(f"choice {d}: " + (f"layer {c['layer']} dose {c['dose']}, target {c['rise']:+.2f}, other kind {c['other']:+.2f}" if c else "none qualifies"), flush=True)
    print("\n== 5. free runs on the practice pleas (not evidence)", flush=True)
    if a.smoke:
        ch = {"ai": dict(layer=24, dose=1), "human": dict(layer=24, dose=1)}
    practice(m, V, ch, out, *((2, 2) if a.smoke else (8, 8)))
    print("practice stage finished", flush=True)


if __name__ == "__main__":
    main()
