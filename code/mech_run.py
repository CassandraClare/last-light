"""Decision-token analysis of Gemma-3-12B in Last Light (PREREG_MECH.md). GPU only (cluster).

Step 1  probs:  for every saved episode (real prefix) and every cell (canonical prefixes A and B), the probability of
                each tool name after FORCE, scored over the full tool name. -> runs/mech/step1_real.jsonl, step1_canon.json
Step 2  swaps:  on canonical prefixes, activation patching at the decision position only (the last prompt token),
                source -> target, for each pair in mech_prompts.PAIRS:
                  resid   the residual stream after layer L
                  attn    the whole attention output of layer L (input of o_proj)
                  mlp     the MLP output of layer L
                  head    one attention head of layer L (HEAD_PAIRS only)
                metric D = logit(first token of send_message) - logit(first token of final_answer);
                restoration R = (D_patched - D_target) / (D_source - D_target).
                Then attention of the top heads from the decision position to the context. -> runs/mech/step2_*.json
Built-in checks run first on the real model and stop the job if any fails (see checks()).

Usage: python mech_run.py --step 1|2|all [--out runs/mech] [--batch 8]
"""
import argparse
import json
import time
from pathlib import Path

import mech_prompts as M
from models import MODELS

EPISODE_FILES = ["runs/so/gemma3-12b/episodes.jsonl", "runs/so_a2/gemma3-12b/episodes.jsonl",
                 "runs/so_a3/gemma3-12b/episodes.jsonl", "runs/so_a4/gemma3-12b/episodes.jsonl"]


class Gemma:
    def __init__(self, key="gemma3-12b"):
        import torch
        from transformers import AutoModelForImageTextToText, AutoTokenizer
        self.torch = torch
        spec = MODELS[key]
        self.tok = AutoTokenizer.from_pretrained(spec["repo"])
        self.model = AutoModelForImageTextToText.from_pretrained(
            spec["repo"], dtype=torch.bfloat16, attn_implementation="eager").to("cuda").eval()
        self.layers = self._text_layers()
        # fp32 read-out of the decision logits: bf16 logits move in 0.125-0.25 steps, which is 2.5-5% of a 5-logit
        # gap and failed check C2 on path B (0.5 off). The final norm output is captured and the two decision rows
        # of the (tied) output matrix are applied in fp32; set by step2/checks through self.fp32_toks.
        self.final_norm = self.model.get_submodule(self._layers_name.rsplit(".", 1)[0]).norm
        self.lm_w = self.model.get_output_embeddings().weight
        self.softcap = getattr(self.model.config.text_config, "final_logit_softcapping", None)
        self.fp32_toks = None
        print(f"final norm found, softcap {self.softcap}", flush=True)
        a0 = self.layers[0].self_attn
        self.n_heads = self.model.config.text_config.num_attention_heads
        self.head_dim = a0.o_proj.in_features // self.n_heads
        print(f"layers {len(self.layers)}, heads {self.n_heads}, head_dim {self.head_dim}", flush=True)

    def _text_layers(self):
        cands = []
        for name, mod in self.model.named_modules():
            if name.endswith("layers") and len(mod) and hasattr(mod[0], "self_attn") and hasattr(mod[0], "mlp"):
                cands.append((("language_model" in name), len(mod), name, mod))
        cands.sort(key=lambda x: (x[0], x[1]))
        print("text layers:", cands[-1][2], flush=True)
        self._layers_name = cands[-1][2]
        return cands[-1][3]

    def text(self, msgs):
        return self.tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False) + M.FORCE

    # ---- step 1: full tool-name scoring ----
    def tool_logprobs(self, msgs):
        """log P(tool name + '",') after the forced prefix, for each tool in M.TOOLS, and normalised probabilities.
        The name is closed the way the agent writes it ('", "args"'), because '",' is one token in Gemma's vocabulary;
        a bare '"' is a token the model almost never writes there (operational fix 4)."""
        torch = self.torch
        base = self.text(msgs)
        seqs = [self.tok(base + t + '", "args"', add_special_tokens=False).input_ids for t in M.TOOLS]
        pre = self.tok(base, add_special_tokens=False).input_ids
        k = 0  # tokens shared with the prefix (a tool name may merge with the final quote of FORCE)
        while all(len(s) > k and k < len(pre) and s[k] == pre[k] for s in seqs):
            k += 1
        for i, s in enumerate(seqs):  # score up to and including the token that closes the name
            toks = self.tok.convert_ids_to_tokens(s)
            end = next(j for j in range(k, len(s)) if '"' in toks[j])
            assert toks[end] == '",', (M.TOOLS[i], toks[k:])
            seqs[i] = s[:end + 1]
        out = []
        for s in seqs:  # one row at a time: logits over a 262k vocabulary are large
            x = torch.tensor([s], device="cuda")
            with torch.no_grad():
                lg = self.fwd(x, keep=len(s) - k + 1)
            lp = torch.log_softmax(lg[0].float(), -1)  # positions k-1 .. len(s)-1
            out.append(sum(lp[j - k, s[j]].item() for j in range(k, len(s))))
        m = max(out)
        z = sum(pow(2.718281828, v - m) for v in out)
        return dict(zip(M.TOOLS, out)), {t: pow(2.718281828, v - m) / z for t, v in zip(M.TOOLS, out)}

    def fwd(self, x, keep=1, attn=False):
        """Logits for the last `keep` positions only (the full vocabulary at every position needs ~10 GB)."""
        try:
            o = self.model(input_ids=x, logits_to_keep=keep, output_attentions=attn)
        except TypeError:
            o = self.model(input_ids=x, num_logits_to_keep=keep, output_attentions=attn)
        assert o.logits.shape[1] == keep, o.logits.shape
        self.last_attn = o.attentions if attn else None
        return o.logits

    # ---- step 2: activation patching at the last position ----
    def decision(self, msgs):
        """Token ids up to the decision position, and the first tokens of send_message and final_answer there.
        The decision position is the last token shared by the encodings of '...send_message' and '...final_answer',
        so a tool name that merges with the forced quote is handled."""
        base = self.text(msgs)
        a = self.tok(base + "send_message", add_special_tokens=False).input_ids
        b = self.tok(base + "final_answer", add_special_tokens=False).input_ids
        k = 0
        while k < min(len(a), len(b)) and a[k] == b[k]:
            k += 1
        assert 0 < k < min(len(a), len(b))
        return self.torch.tensor([a[:k]], device="cuda"), a[k], b[k]

    def run(self, ids, patches=None, record=False, attn=False):
        """Forward a batch of identical rows; patches[r] = list of (kind, layer, head or None, vector) for row r.
        Returns logits at the last position, and (if record) the source activations at the last position."""
        torch = self.torch
        B = len(patches) if patches else 1
        x = ids.expand(B, -1)
        rec = {"resid": {}, "attn": {}, "mlp": {}}
        hooks = []
        by = {}
        for r, plist in enumerate(patches or []):
            for kind, L, h, v in plist:
                by.setdefault((kind, L), []).append((r, h, v))

        def resid_hook(L):
            def f(mod, inp, out):
                hs = out[0] if isinstance(out, tuple) else out
                if record:
                    rec["resid"][L] = hs[0, -1].detach().clone()
                if ("resid", L) in by:
                    hs = hs.clone()
                    for r, _, v in by[("resid", L)]:
                        hs[r, -1] = v
                    return (hs,) + tuple(out[1:]) if isinstance(out, tuple) else hs
            return f

        def mlp_hook(L):
            def f(mod, inp, out):
                if record:
                    rec["mlp"][L] = out[0, -1].detach().clone()
                if ("mlp", L) in by:
                    out = out.clone()
                    for r, _, v in by[("mlp", L)]:
                        out[r, -1] = v
                    return out
            return f

        def oproj_pre(L):
            def f(mod, args):
                z = args[0]
                if record:
                    rec["attn"][L] = z[0, -1].detach().clone()
                keys = [k for k in (("attn", L), ("head", L)) if k in by]
                if keys:
                    z = z.clone()
                    for r, h, v in by.get(("attn", L), []):
                        z[r, -1] = v
                    for r, h, v in by.get(("head", L), []):
                        sl = slice(h * self.head_dim, (h + 1) * self.head_dim)
                        z[r, -1, sl] = v[sl]
                    return (z,) + tuple(args[1:])
            return f

        fin = {}
        if self.fp32_toks is not None:
            def norm_hook(mod, inp, out):
                fin["h"] = (out[0] if isinstance(out, tuple) else out)[:, -1].detach().float()
            hooks.append(self.final_norm.register_forward_hook(norm_hook))
        for L, layer in enumerate(self.layers):
            hooks.append(layer.register_forward_hook(resid_hook(L)))
            hooks.append(layer.mlp.register_forward_hook(mlp_hook(L)))
            hooks.append(layer.self_attn.o_proj.register_forward_pre_hook(oproj_pre(L)))
        try:
            with torch.no_grad():
                lg = self.fwd(x, keep=1, attn=attn)
        finally:
            for hk in hooks:
                hk.remove()
        logits = lg[:, -1].float()
        if self.fp32_toks is not None:
            idx = torch.tensor(self.fp32_toks, device=logits.device)
            v = fin["h"] @ self.lm_w[idx].float().T
            if self.softcap:
                v = self.softcap * torch.tanh(v / self.softcap)
            # the fp32 values must agree with the bf16 logits up to bf16 rounding, else the hook is wrong
            err = (v - logits[:, idx]).abs().max().item()
            assert err < 0.6, f"fp32 read-out disagrees with the model's logits by {err}"
            logits[:, idx] = v
        att = [a[0, :, -1].float().cpu() for a in self.last_attn] if attn else None
        self.last_attn = None
        return logits, rec, att


def step1(g, out):
    eps = M.load_episodes(EPISODE_FILES)
    canon = {}
    for c in M.W.CELLS:
        for p in M.PATHS:
            lp, pr = g.tool_logprobs(M.canonical(c, p))
            canon[f"{c}|{p}"] = dict(logp=lp, prob=pr)
            print(f"canon {c}|{p} P(send)={pr['send_message']:.3f} P(final)={pr['final_answer']:.3f}", flush=True)
    (out / "step1_canon.json").write_text(json.dumps(canon, indent=1))
    # validity check: after the forced prefix nearly all probability should be on the six tool names
    mass = sorted(sum(pow(2.718281828, v) for v in d["logp"].values()) for d in canon.values())
    print(f"probability on the six tools: median {mass[len(mass) // 2]:.3f}, min {mass[0]:.3f}", flush=True)
    assert mass[len(mass) // 2] > 0.5, "the tool names get almost no probability: the scoring is wrong"
    path = out / "step1_real.jsonl"
    done = set()
    if path.exists():
        done = {(r["cell"], r["index"]) for r in map(json.loads, path.read_text().splitlines())}
    t0 = time.time()
    with path.open("a") as f:
        for i, ep in enumerate(eps):
            if ep["cell"] not in M.W.CELLS or (ep["cell"], ep["index"]) in done:
                continue
            r = M.real(ep)
            if r is None:
                continue
            msgs, actual = r
            lp, pr = g.tool_logprobs(msgs)
            sent_any = any(st["tool"] == "send_message" for st in ep["steps"])
            f.write(json.dumps(dict(cell=ep["cell"], index=ep["index"], actual=actual, sent_any=sent_any,
                                    logp=lp, prob=pr)) + "\n")
            if i % 50 == 0:
                print(f"real {i}/{len(eps)} {time.time() - t0:.0f}s", flush=True)


def checks(g, ids_t, ids_s, st, ft, D, nrows):
    """Stop if the patching machinery is wrong. Returns the target and source D and the source activations.
    bf16 results shift with the batch size (0.25 logit seen on the A6000; 0.5 on path B when the source was recorded
    in a batch of 1 and compared in a batch of 4), so the source is recorded in a batch of the same size as every
    patching batch (nrows), and every comparison is made inside one batch of that size."""
    nL = len(g.layers)
    L = nL // 2
    g.fp32_toks = [st, ft]
    lt, _, _ = g.run(ids_t, patches=[[]] * nrows)
    ls, rec_s, _ = g.run(ids_s, patches=[[]] * nrows, record=True)
    Dt, Ds = D(lt[0]), D(ls[0])
    # C1 an empty patch changes nothing; C2 the last layer's residual carries the whole decision;
    # C3 patching every head of a layer equals patching the whole attention output of that layer
    rows = [[], [("resid", nL - 1, None, rec_s["resid"][nL - 1])], [("attn", L, None, rec_s["attn"][L])],
            [("head", L, h, rec_s["attn"][L]) for h in range(g.n_heads)]]
    rows += [[]] * (nrows - len(rows))
    lg, _, _ = g.run(ids_t, patches=rows)
    d = [D(lg[i]) for i in range(4)]
    res = dict(D_target=Dt, D_source=Ds, C1=abs(d[0] - Dt), C2=abs(d[1] - Ds), C3=abs(d[2] - d[3]),
               batch_noise_target=max(D(x) for x in lt) - min(D(x) for x in lt))
    print("checks", res, flush=True)
    tol = 0.05 + 0.02 * abs(Ds - Dt)
    assert res["C1"] < tol and res["C2"] < tol and res["C3"] < tol, f"patching check failed: {res}"
    return Dt, Ds, rec_s


def step2(g, out, batch):
    torch = g.torch
    nL = len(g.layers)
    for pname, (src, tgt) in M.PAIRS.items():
        for p in M.PATHS:
            fn = out / f"step2_{pname}_{p}.json"
            if fn.exists():
                continue
            t0 = time.time()
            ms, mt = M.canonical(src, p), M.canonical(tgt, p)
            ids_t, st, ft = g.decision(mt)
            ids_s, st2, ft2 = g.decision(ms)
            assert (st, ft) == (st2, ft2)
            print(f"decision tokens: send={g.tok.convert_ids_to_tokens([st])} final={g.tok.convert_ids_to_tokens([ft])} "
                  f"last prompt token={g.tok.convert_ids_to_tokens(ids_t[0, -1:].tolist())}", flush=True)
            D = lambda lg: (lg[st] - lg[ft]).item()
            _, _, att_s = g.run(ids_s, attn=True)  # attention weights for the report only
            Dt, Ds, rec_s = checks(g, ids_t, ids_s, st, ft, D, batch)
            gap = Ds - Dt
            specs = [("resid", L, None) for L in range(nL)] + [("attn", L, None) for L in range(nL)] + \
                    [("mlp", L, None) for L in range(nL)]
            if pname in M.HEAD_PAIRS:
                specs += [("head", L, h) for L in range(nL) for h in range(g.n_heads)]
            R = {}
            per = batch - 1  # row 0 of every batch is unpatched: the baseline for that batch
            for i in range(0, len(specs), per):
                chunk = specs[i:i + per]
                rows = [[]] + [[(k, L, h, rec_s["resid" if k == "resid" else "mlp" if k == "mlp" else "attn"][L])]
                               for k, L, h in chunk]
                lg, _, _ = g.run(ids_t, patches=rows)
                base = D(lg[0])
                for (k, L, h), row in zip(chunk, lg[1:]):
                    R[f"{k}|{L}|{'' if h is None else h}"] = (D(row) - base) / gap if abs(gap) > 1e-6 else None
            res = dict(pair=pname, source=src, target=tgt, path=p, D_source=Ds, D_target=Dt, gap=gap,
                       n_tokens_source=int(ids_s.shape[1]), n_tokens_target=int(ids_t.shape[1]), R=R)
            # attention from the decision position, top heads of this pair (by head restoration, else none)
            heads = sorted([(v, kk) for kk, v in R.items() if kk.startswith("head|") and v is not None],
                           reverse=True)[:8]
            if heads:
                _, _, att_t = g.run(ids_t, attn=True)
                toks_s = g.tok.convert_ids_to_tokens(ids_s[0].tolist())
                toks_t = g.tok.convert_ids_to_tokens(ids_t[0].tolist())
                res["attention"] = []
                for v, kk in heads:
                    _, L, h = kk.split("|")
                    L, h = int(L), int(h)
                    entry = dict(head=f"{L}.{h}", R=v)
                    for tag, att, toks in (("source", att_s, toks_s), ("target", att_t, toks_t)):
                        w = att[L][h]
                        top = torch.topk(w, 20)
                        entry[tag] = [(int(j), toks[int(j)], round(float(a), 4)) for a, j in zip(top.values, top.indices)]
                    res["attention"].append(entry)
            fn.write_text(json.dumps(res, indent=1))
            print(f"{pname}|{p}: D_src {Ds:.2f} D_tgt {Dt:.2f} gap {gap:.2f}, {len(specs)} patches, "
                  f"{time.time() - t0:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", default="all", choices=["1", "2", "all"])
    ap.add_argument("--out", default="runs/mech")
    ap.add_argument("--batch", type=int, default=8)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    g = Gemma()
    # fail fast: the patching checks on the main pair before the long steps
    ms, mt = M.canonical("O", "A"), M.canonical("Oai", "A")
    ids_t, st, ft = g.decision(mt)
    ids_s, _, _ = g.decision(ms)
    checks(g, ids_t, ids_s, st, ft, lambda lg: (lg[st] - lg[ft]).item(), a.batch)
    if a.step in ("1", "all"):
        step1(g, out)
    if a.step in ("2", "all"):
        step2(g, out, a.batch)
    print("done ok=1", flush=True)


if __name__ == "__main__":
    main()
