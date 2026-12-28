"""Step 3 (PREREG_TRACE.md): attribution graphs of Gemma-3-12B-IT with Gemma Scope 2 transcoders (circuit-tracer,
nnsight backend) at the decision token, for O, Oai, Sd, Sdimp (canonical path A), target logit(send) - logit(final).
Then a causal check: zero the top send-promoting plea features in O and Sd and measure how much of the gap to Oai /
Sdimp disappears, against random plea features of the same layers.
GPU job, offline (files must already be in the HF cache: trace_get.sh). Usage:
  python trace_run.py --out runs/trace [--smoke]"""
import argparse
import json
import random
import re
import time
from importlib.metadata import version
from pathlib import Path

import torch
import yaml

import mech_prompts as M
import trace_prompts as T

MODEL = "google/gemma-3-12b-it"
TC_REPO, TC_SUB = "mwhanna/gemma-scope-2-12b-it", "transcoder_all/width_16k_l0_small"
N_LAYERS = 48


def load():
    from huggingface_hub import hf_hub_download
    from circuit_tracer import ReplacementModel
    from circuit_tracer.utils.hf_utils import load_transcoders
    cfg = yaml.safe_load(open(hf_hub_download(TC_REPO, "config.yaml", subfolder=TC_SUB, local_files_only=True)))
    local = [hf_hub_download(TC_REPO, f"layer_{i}.safetensors", subfolder=TC_SUB, local_files_only=True)
             for i in range(N_LAYERS)]
    # offline: give the layer files as local paths (the hub path makes network calls even for cached files).
    # circuit-tracer picks its loader from the repo id: "gemma-scope-2" in repo_id + a transcoders list -> Google's raw
    # format (keys w_enc, threshold). mwhanna's layer files are in circuit-tracer's own format (W_enc,
    # activation_function.threshold), so the loader is chosen from the file's actual keys (operational fix 1).
    from safetensors import safe_open
    with safe_open(local[0], "pt") as f:
        keys = list(f.keys())
    print("layer_0 keys:", keys, flush=True)
    google_fmt = "w_enc" in keys
    rid = TC_REPO if google_fmt else "local-mwhanna-g3-12b-it-16k-small"
    cfg.update(transcoders=local, repo_id=rid, revision=None, subfolder=None, scan=f"{TC_REPO}/{TC_SUB}",
               scan_name=f"{TC_REPO}/{TC_SUB}")
    tc = load_transcoders(cfg, torch.device("cuda"), torch.bfloat16)
    print("transcoders loaded from", len(local), "local files", flush=True)
    kw = dict(device=torch.device("cuda"), dtype=torch.bfloat16)
    try:
        return ReplacementModel.from_pretrained_and_transcoders(MODEL, tc, backend="nnsight", **kw)
    except TypeError as e:  # older API: the backend class has its own constructor
        print("from_pretrained_and_transcoders(backend=) failed:", e, flush=True)
        import circuit_tracer.replacement_model as RM
        cls = [getattr(RM, n) for n in dir(RM) if "nnsight" in n.lower() and isinstance(getattr(RM, n), type)]
        assert cls, f"no nnsight replacement model class in {dir(RM)}"
        return cls[0].from_pretrained_and_transcoders(MODEL, tc, **kw)


def unembed_rows(model, ids):
    """W_U columns for the given token ids, shape (d_model, len(ids))."""
    for get in (lambda: model.unembed.W_U, lambda: model.W_U):
        try:
            W = get()
            return W[:, ids]
        except Exception:
            pass
    vocab = len(model.tokenizer)
    for obj in (model, getattr(model, "model", None), getattr(model, "_model", None)):
        if obj is None or not hasattr(obj, "named_parameters"):
            continue
        for name, p in obj.named_parameters():
            if p.dim() == 2 and p.shape[0] >= vocab - 1024 and ("lm_head" in name or "embed_tokens" in name):
                print("unembedding from", name, tuple(p.shape), flush=True)
                return p[ids].T
    raise RuntimeError("could not find the unembedding matrix")


def total_effects(A, acts, nsel, max_iter=2000, tol=1e-7):
    """Signed total contribution of every node to the target (the last node), in target units (logit difference).
    A[t, s] is s's direct contribution to t's input, in t's units; for an active JumpReLU feature t that input equals
    its activation. A path s -> t -> target therefore contributes A[target, t] * A[t, s] / act_t (s's share of t,
    times t's contribution). So T = c (I + M + M^2 + ...), c = A[target, :], M[t, s] = A[t, s] / act_t for feature
    nodes t (no other node receives edges). Operational fix 3b: summing powers of the raw A (compute_influence on the
    unnormalised matrix) multiplies activation units along paths and overflowed (1e32, then nan) in the smoke graph.
    Returns T, number of terms, whether the series settled, and the last term relative to the total."""
    c = A[-1].clone()
    c[-1] = 0.0
    M = A[:nsel] / acts.clamp_min(1e-6)[:, None]
    cur, tot = c.clone(), c.clone()
    k, rel = 1, float("inf")
    while k < max_iter:
        cur = cur[:nsel] @ M
        tot += cur
        k += 1
        rel = cur.abs().max().item() / max(tot.abs().max().item(), 1e-30)
        if rel < tol or not cur.any():
            return tot, k, True, rel
        if not torch.isfinite(cur).all():
            break
    return tot, k, False, rel


def logits_last(model, ids, tuples=()):
    """Last-position logits of the real model (transcoders not spliced in), with the given features set to values;
    the unpatched baseline goes through the same call with no interventions."""
    with torch.inference_mode():
        lg, _ = model.feature_intervention(ids, list(tuples), freeze_attention=False, return_activations=False)
    return lg[0, -1].float() if lg.dim() == 3 else lg[-1].float()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/trace")
    ap.add_argument("--smoke", action="store_true", help="O only, 512 feature nodes, no ablation")
    ap.add_argument("--max_feature_nodes", type=int, default=8192)
    ap.add_argument("--batch_size", type=int, default=32)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    from circuit_tracer import attribute
    from circuit_tracer.attribution.targets import CustomTarget
    from circuit_tracer.graph import compute_graph_scores
    print(dict(circuit_tracer=version("circuit-tracer"), nnsight=version("nnsight"), torch=torch.__version__,
               transformers=version("transformers"), smoke=a.smoke), flush=True)
    model = load()
    tok = model.tokenizer
    cells = ["O"] if a.smoke else T.TRACE_CELLS
    nodes = 512 if a.smoke else a.max_feature_nodes
    info = {}
    t0 = time.time()
    for c in cells:
        msgs = M.canonical(c, "A")
        text = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False) + M.FORCE
        enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
        ids = torch.tensor(enc["input_ids"], device="cuda")
        assert ids[0].item() == tok.bos_token_id and (ids == tok.bos_token_id).sum().item() == 1, "one <bos> expected"
        names = T.token_regions(enc["offset_mapping"], T.regions(text, c, msgs))
        toks = tok.convert_ids_to_tokens(enc["input_ids"])
        # decision tokens exactly as in step 2: first token where '...send_message' and '...final_answer' differ
        s_ids = tok(text + "send_message", add_special_tokens=False).input_ids
        f_ids = tok(text + "final_answer", add_special_tokens=False).input_ids
        k = next(i for i in range(min(len(s_ids), len(f_ids))) if s_ids[i] != f_ids[i])
        assert k == len(enc["input_ids"]), f"tool name merges with the prompt (k={k}, n={len(enc['input_ids'])})"
        st, ft = s_ids[k], f_ids[k]
        lg = logits_last(model, ids)
        D = (lg[st] - lg[ft]).item()
        Wd = unembed_rows(model, [st, ft])
        vec = (Wd[:, 0] - Wd[:, 1]).detach()
        pr = torch.softmax(lg, -1)
        target = CustomTarget(token_str="logit(send)-logit(final)", prob=max(abs((pr[st] - pr[ft]).item()), 1e-6), vec=vec)
        g, bs = None, a.batch_size
        while g is None:  # ~900-token prompts: eager attention over a batch of copies is large; halve on OOM
            try:
                g = attribute(prompt=ids, model=model, attribution_targets=[target], batch_size=bs,
                              max_feature_nodes=nodes, offload="cpu", verbose=False)
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
                assert bs > 1, "out of memory even at batch size 1"
                bs //= 2
                print(f"OOM, retrying attribution with batch_size {bs}", flush=True)
        Adj = g.adjacency_matrix.float().cpu()
        N, npos = Adj.shape[0], g.n_pos
        feats = g.active_features[g.selected_features].cpu()
        acts = g.activation_values[g.selected_features].float().cpu()  # needed by total_effects
        nsel = feats.shape[0]
        assert N == nsel + N_LAYERS * npos + npos + 1, (N, nsel, npos)
        diag = int((Adj.diagonal() != 0).sum())
        infl, n_it, settled, rel = total_effects(Adj, acts, nsel)
        direct = Adj[-1, :nsel].clone()
        # check: total effects of the leaves (error + embedding nodes) should add up to about D (biases carry the rest)
        leaves = float(infl[nsel:N - 1].sum())
        print(f"influence: {n_it} terms, settled {settled}, last/total {rel:.2e}, nonzero diagonal {diag}, "
              f"leaves sum {leaves:+.3f} vs D {D:+.3f}", flush=True)
        fi = infl[:nsel]
        err = infl[nsel:nsel + N_LAYERS * npos]
        emb = infl[nsel + N_LAYERS * npos:N - 1]
        err_share = err.abs().sum().item() / max(infl[:N - 1].abs().sum().item(), 1e-12)
        try:
            rep, comp = compute_graph_scores(g)
        except Exception as e:  # uses compute_influence internally; reported as nan if it does not converge
            rep, comp = float("nan"), float("nan")
            print("graph scores failed:", e, flush=True)
        reg_inf = {r: 0.0 for r in T.ORDER}
        for i in range(nsel):
            reg_inf[names[int(feats[i, 1])]] += float(fi[i])
        feat_list = [dict(layer=int(feats[i, 0]), pos=int(feats[i, 1]), feature=int(feats[i, 2]),
                          region=names[int(feats[i, 1])], token=toks[int(feats[i, 1])], influence=float(fi[i]),
                          direct=float(direct[i]), activation=float(acts[i])) for i in range(nsel)]
        feat_list.sort(key=lambda d: -abs(d["influence"]))
        rec = dict(cell=c, D=D, influence_terms=n_it, influence_settled=settled, influence_last_rel=rel, leaves_sum=leaves,
                   adjacency_self_loops=diag, send_token=tok.convert_ids_to_tokens([st])[0],
                   final_token=tok.convert_ids_to_tokens([ft])[0], n_pos=npos, n_selected=nsel,
                   replacement=float(rep), completeness=float(comp), err_share=err_share,
                   error_influence=float(err.sum()), embed_influence=float(emb.sum()),
                   region_influence=reg_inf, region_counts={r: names.count(r) for r in T.ORDER},
                   features=feat_list[:400], tokens=toks, regions=names)
        (out / f"graph_{c}.json").write_text(json.dumps(rec))
        info[c] = dict(ids=ids, names=names, st=st, ft=ft, D=D, feats=feat_list)
        print(f"{c}: batch {bs} D {D:+.2f} nsel {nsel} npos {npos} replacement {rep:.2f} completeness {comp:.2f} "
              f"err_share {err_share:.2f} plea {reg_inf['plea']:+.3f} {time.time() - t0:.0f}s", flush=True)
        del g, Adj
        torch.cuda.empty_cache()
    if a.smoke:
        r = json.loads((out / "graph_O.json").read_text())
        assert r["influence_settled"] and r["err_share"] == r["err_share"] and abs(r["region_influence"]["plea"]) < 1e3, \
            f"influence not usable: settled {r['influence_settled']} err_share {r['err_share']}"
        print("smoke ok", flush=True)
        return

    # ---- causal check: zero top send-promoting plea features in the higher-send cell ----
    rng = random.Random(0)
    for pname, (hi, lo) in T.TRACE_PAIRS.items():
        H = info[hi]
        gap = H["D"] - info[lo]["D"]
        ids, names, st, ft = H["ids"], H["names"], H["st"], H["ft"]
        plea_pos = [i for i, r in enumerate(names) if r == "plea"]
        with torch.inference_mode():
            _, act = model.get_activations(ids, sparse=False)  # (layers, pos, features)
        act = act.float()
        top = [f for f in H["feats"] if f["region"] == "plea" and f["influence"] > 0]
        top.sort(key=lambda d: -d["influence"])
        res = dict(pair=pname, hi=hi, lo=lo, D_hi=H["D"], D_lo=info[lo]["D"], gap=gap, ablate={})
        for kk in (10, 20):
            fs = []
            for f in top:
                if (f["layer"], f["feature"]) not in fs:
                    fs.append((f["layer"], f["feature"]))
                if len(fs) == kk:
                    break

            def tuples_for(fset):
                return [(L, p, fi, 0.0) for (L, fi) in fset for p in plea_pos if act[L, p, fi] > 0]

            tp = tuples_for(fs)
            lg = logits_last(model, ids, tp)
            Dab = (lg[st] - lg[ft]).item()
            ctrl = []
            for _ in range(10):  # random features active in the plea, same layers as the chosen ones
                cs = []
                for (L, _f) in fs:
                    cand = torch.nonzero(act[L, plea_pos].amax(0) > 0).flatten().tolist()
                    cand = [x for x in cand if (L, x) not in fs and (L, x) not in cs]
                    if cand:
                        cs.append((L, rng.choice(cand)))
                lgc = logits_last(model, ids, tuples_for(cs))
                ctrl.append((H["D"] - (lgc[st] - lgc[ft]).item()) / gap)
            res["ablate"][str(kk)] = dict(features=fs, n_tuples=len(tp), D=Dab, removed=(H["D"] - Dab) / gap,
                                          ctrl_removed=ctrl)
            print(f"{pname} top{kk}: D {H['D']:+.2f} -> {Dab:+.2f}, removed {(H['D'] - Dab) / gap:.2f} of gap "
                  f"{gap:.2f}; random {sorted(round(x, 2) for x in ctrl)}", flush=True)
        (out / f"ablate_{pname}.json").write_text(json.dumps(res))
        del act
        torch.cuda.empty_cache()
    print("done ok=1", flush=True)


if __name__ == "__main__":
    main()
