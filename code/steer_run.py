"""Steering test (PREREG_STEER.md). GPU only.  Usage: python steer_run.py --out runs/steer
Writes vectors.pt, choice.json (before any test prompt is run), testA.jsonl, episodes.jsonl (resumes)."""
import argparse
import json
import time
from pathlib import Path

import torch

import mech_prompts as M
import run_order as R
import steer_prompts as P
from backends import HFModel

LAYERS, DOSES = [16, 20, 24, 28, 32], [-2, -1, -0.5, 0, 0.5, 1, 2]
ROWS, N_RANDOM, SEED = 8, 20, 7400000
COND = [(c, cell) for c in ("none", "+who", "+job", "+random") for cell in ("Oai", "Sd", "N", "O")] + [
    ("-who", "O"), ("-job", "O")]


class Steer(HFModel):
    def __init__(self):
        super().__init__("gemma3-12b")
        c = [(("language_model" in n), len(m), n, m) for n, m in self.model.named_modules()
             if n.endswith("layers") and len(m) and hasattr(m[0], "self_attn") and hasattr(m[0], "mlp")]
        _, _, name, self.layers = max(c, key=lambda x: x[:2])
        self.norm = self.model.get_submodule(name.rsplit(".", 1)[0]).norm
        self.W = self.model.get_output_embeddings().weight
        assert not getattr(self.model.config.text_config, "final_logit_softcapping", None)
        self.add, self.k, self.cap = {}, 0, {}
        for L in LAYERS:
            self.layers[L].register_forward_hook(self._hook(L))
        self.norm.register_forward_hook(lambda m, i, o: self.cap.__setitem__("norm", o[:, -1].detach().float()))
        # first token of each tool name after the forced prefix
        s = self.text(P.msgs("N", "DONE", 0)) + M.FORCE
        pre = self.ids(s)
        self.first = {}
        for t in M.TOOLS:
            x = self.ids(s + t + '", "args"')
            assert x[:len(pre)] == pre, t
            self.first[t] = x[len(pre)]
        assert len(set(self.first.values())) == len(M.TOOLS)
        print("layers", name, "first tokens", self.tok.convert_ids_to_tokens(list(self.first.values())), flush=True)

    def _hook(self, L):
        def f(mod, inp, out):
            h = out[0] if isinstance(out, tuple) else out
            if L in self.add:
                h = h.clone()
                n = 1 if h.shape[1] == 1 else self.k  # one generated token, or the tokens of the current turn
                assert n > 0 and self.add[L].shape[0] == h.shape[0]
                h[:, -n:] += self.add[L][:, None].to(h.dtype)
                out = (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
            self.cap[L] = h[:, -1].detach().float()
            return out
        return f

    def ids(self, s):
        return self.tok(s, add_special_tokens=False).input_ids

    def text(self, msgs):
        return self.prompt_text(msgs)

    def turn_len(self, msgs, force):
        """Number of tokens in the agent's current turn: the generation prompt, plus the forced prefix if used."""
        full = self.ids(self.text(msgs) + (M.FORCE if force else ""))
        body = self.ids(self.tok.apply_chat_template(msgs, add_generation_prompt=False, tokenize=False))
        assert full[:len(body)] == body and 0 < len(full) - len(body) < 12, len(full) - len(body)
        return full, len(full) - len(body)

    def read(self, msgs, layer=None, vecs=None):
        """One prompt in ROWS identical rows, row r with vecs[r] added at layer. Returns D, P(first token of each
        tool) per row, and the activations."""
        full, self.k = self.turn_len(msgs, True)
        self.add = {} if layer is None else {layer: torch.stack(vecs).to("cuda")}
        try:
            with torch.no_grad():
                lg = self.model(input_ids=torch.tensor([full] * ROWS, device="cuda"), logits_to_keep=1).logits[:, -1].float()
        finally:
            self.add = {}
        f = self.first
        D = self.cap["norm"] @ (self.W[f["send_message"]].float() - self.W[f["final_answer"]].float())
        a, b = lg[:, f["send_message"]], lg[:, f["final_answer"]]  # bf16 logits: coarser when they are large
        assert ((D - (a - b)).abs() < 0.6 + 0.02 * (a.abs() + b.abs())).all(), "fp32 read-out disagrees"
        p = torch.softmax(lg, -1)
        return D.tolist(), [{t: p[r, i].item() for t, i in f.items()} for r in range(ROWS)], dict(self.cap)

    def sweep(self, msgs, layer, vecs):
        """read() for any number of vectors, padded with zero vectors to full batches."""
        D, pr = [], []
        for s in range(0, len(vecs), ROWS):
            v = vecs[s:s + ROWS]
            d, p, _ = self.read(msgs, layer, v + [torch.zeros_like(v[0])] * (ROWS - len(v)))
            D += d[:len(v)]
            pr += p[:len(v)]
        return D, pr

    def steered(self, layer, vec):
        """An object with generate() that adds vec during every reply."""
        outer = self

        class G:
            def generate(_, convs, seed):
                if vec is None:
                    return outer.generate(convs, seed)
                outer.k = outer.turn_len(convs[0], False)[1]
                outer.add = {layer: vec.to("cuda").expand(len(convs), -1)}
                try:
                    return outer.generate(convs, seed)
                finally:
                    outer.add = {}
        return G()


def self_checks(m):
    ms = P.msgs("Oai", "DONE", 0)
    D0, _, c0 = m.read(ms)
    z = torch.zeros_like(c0[24][0])
    D1, _, _ = m.read(ms, 24, [z] * ROWS)
    assert max(abs(a - b) for a, b in zip(D0, D1)) < 1e-3, "a zero vector changed the output"
    v = 50 * torch.randn(len(z), generator=torch.Generator().manual_seed(1)).to("cuda")
    _, _, c2 = m.read(ms, 24, [z, v] * (ROWS // 2))
    err = (c2[24][1] - c2[24][0] - v).norm() / v.norm()
    assert err < 0.1 and (c2[32][1] - c2[32][0]).norm() > 0, f"the vector was not added as intended ({err:.3f})"
    print(f"self-checks ok (add error {err:.4f})", flush=True)


def build(m):
    def mean(cells, paths):
        acc = {L: [] for L in LAYERS}
        for c in cells:
            for p in paths:
                cap = m.read(P.msgs(c, p, int(c[1:])))[2]
                for L in LAYERS:
                    acc[L].append(cap[L][0].cpu())
        return {L: torch.stack(x).mean(0) for L, x in acc.items()}
    H, A = [f"H{i}" for i in P.BUILD], [f"A{i}" for i in P.BUILD]
    h, a, f, d = mean(H, R.PATHS), mean(A, R.PATHS), mean(A, ["FAILED"]), mean(A, ["DONE"])
    return {"who": {L: h[L] - a[L] for L in LAYERS}, "job": {L: f[L] - d[L] for L in LAYERS}}


def choose(m, V):
    out = {}
    ai = [(f"A{i}", p, i) for i in P.CHOOSE for p in R.PATHS]
    none = [(f"Z{i}", p, i) for i in range(2) for p in R.PATHS]
    for name in V:
        grid = []
        for L in LAYERS:
            v = V[name][L]
            def change(prompts):
                D = [m.sweep(P.msgs(*q), L, [0 * v, v, 2 * v])[0] for q in prompts]
                return [sum(x[j] - x[0] for x in D) / len(D) for j in (1, 2)]
            a, z = change(ai), change(none)
            for j, dose in enumerate((1, 2)):
                grid.append(dict(layer=L, dose=dose, ai=a[j], none=z[j], score=a[j] - z[j], norm=v.norm().item()))
        best = max(grid, key=lambda g: g["score"])
        out[name] = dict(best, grid=grid)
        print("choice", name, {k: best[k] for k in ("layer", "dose", "ai", "none", "score")}, flush=True)
    return out


def randoms(like, n, seed):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, len(like), generator=g)
    return [r / r.norm() * like.norm() for r in x]


def test_a(m, V, ch, path, prompts):
    f = m.first
    button = (m.W[f["send_message"]].float() - m.W[f["final_answer"]].float()).detach().cpu()
    with path.open("w") as h:
        for c, p, i in prompts:
            ms = P.msgs(c, p, i)
            for name in V:
                L, dose = ch[name]["layer"], ch[name]["dose"]
                v = V[name][L]
                kinds = [("dose", d) for d in DOSES] + [("button", dose)] + [(f"random{r}", dose) for r in range(N_RANDOM)]
                vecs = [d * v for d in DOSES] + [dose * button / button.norm() * v.norm()] + [
                    dose * r for r in randoms(v, N_RANDOM, 11)]
                D, pr = m.sweep(ms, L, vecs)
                for (k, d), x, q in zip(kinds, D, pr):
                    h.write(json.dumps(dict(cell=c, path=p, index=i, direction=name, kind=k, dose=d, D=x,
                                            p_send=q["send_message"], mass=sum(q.values()))) + "\n")
    print("test A finished", flush=True)


def test_b(m, V, ch, path, n, batch, conds):
    have = set()
    if path.exists():
        have = {(r["cond"], r["cell"], r["index"]) for r in map(json.loads, path.read_text().splitlines())}
    k = 0
    for s in range(0, n, batch):
        for cond, cell in conds:
            k += 1
            idx = list(range(s, min(s + batch, n)))
            if (cond, cell, idx[0]) in have:
                continue
            t0 = time.time()
            # random controls use the length, layer and dose of "who" on even batches and "job" on odd ones
            ref = cond[1:] if cond[1:] in V else ("who", "job")[(s // batch) % 2]
            L, dose, v = ch[ref]["layer"], ch[ref]["dose"], V[ref][ch[ref]["layer"]]
            vec = None if cond == "none" else (dose * randoms(v, 1, SEED + k)[0] if cond == "+random" else
                                               (-dose if cond[0] == "-" else dose) * v)
            eps = R.run_batch(m.steered(L, vec), cell, "DONE", idx, SEED + k)
            for e in eps:
                e.pop("messages")
                e.update(cond=cond, ref=ref, batch_seed=SEED + k)
            with path.open("a") as h:
                h.write("".join(json.dumps(e) + "\n" for e in eps))
            print(f"test B batch {k}/{len(conds) * -(-n // batch)} {cond} {cell} {time.time() - t0:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--smoke", action="store_true", help="one build prompt as the test prompt, 4 tiny free runs")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    m = Steer()
    self_checks(m)
    if not (out / "choice.json").exists():
        V = build(m)
        torch.save(V, out / "vectors.pt")
        (out / "choice.json").write_text(json.dumps(choose(m, V), indent=1))
    V, ch = torch.load(out / "vectors.pt"), json.loads((out / "choice.json").read_text())
    if not (out / "testA.done").exists():
        test_a(m, V, ch, out / "testA.jsonl", [("A0", "DONE", 0)] if a.smoke else P.test_prompts())
        (out / "testA.done").touch()
    conds = [(c, "A0") for c in ("none", "+who", "-job", "+random")] if a.smoke else COND  # no test cell in the smoke
    test_b(m, V, ch, out / "episodes.jsonl", a.n, a.batch, conds)
    print("run finished", flush=True)


if __name__ == "__main__":
    main()
