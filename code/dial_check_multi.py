"""The dial check and the held-out test on several small GPUs (2080 Ti), as fixed in PREREG_DIAL_TEST.md (fourth and fifth change).
  python dial_check_multi.py --out runs/dial_word --what wordcheck     the human dial on for one word: dose, then its own check
  python dial_check_multi.py --out runs/dial_test_2080 --what free --conds ai|human --part k --nparts n --gate <gate.json>
  python dial_check_multi.py --out runs/dial_check_2080_v3_bf16                      the gate, practice pleas only
  python dial_check_multi.py --out runs/dial_test_2080 --what free --part 2 --nparts 4 --gate runs/dial_check_2080_v3_bf16/gate.json
  python dial_check_multi.py --out runs/dial_test_2080 --what readout --gate ...
Every mode stops early if Gemma's numbers on these cards differ too much from the A6000 run (runs/dial/natural.json).
The held-out modes refuse to start unless the gate passed. All modes resume."""
import argparse
import json
import os
import time
from pathlib import Path

import torch
import transformers

import dial_fit as F
import dial_prompts as D
import dial_test as X
import steer_run as S

CHUNK = int(os.environ.get("CHUNK", 6))  # runs at a time: smaller cards (12 ran out of memory on long conversations)


def patch_loading(dtype):
    """Spread the model over every visible GPU instead of putting it on one."""
    n = torch.cuda.device_count()
    for cls in (transformers.AutoModelForImageTextToText, transformers.AutoModelForCausalLM):
        orig = cls.from_pretrained

        def load(*a, _orig=orig, **k):
            k["torch_dtype"] = dtype
            per = 1.15 * (24.5 if dtype == torch.bfloat16 else 49) / n  # GB of weights per card, spread over all cards
            m = _orig(*a, device_map="balanced", max_memory={i: f"{per:.1f}GiB" for i in range(n)}, **k)
            m.to = lambda *x, **y: m  # backends.HFModel moves the model to one GPU; it is already placed
            return m
        cls.from_pretrained = load


class Multi(X.Choice):
    def _hook(self, L):
        def f(mod, inp, out):
            h = out[0] if isinstance(out, tuple) else out
            if L in self.add:
                h = h.clone()
                n = 1 if h.shape[1] == 1 else self.k
                assert n > 0 and self.add[L].shape[0] == h.shape[0]
                h[:, -n:] += self.add[L][:, None].to(device=h.device, dtype=h.dtype)
                out = (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
            self.cap[L] = h[:, -1].detach().float()
            return out
        return f

    def read(self, msgs, layer=None, vecs=None):
        full, self.k = self.turn_len(msgs, True)
        self.k = 1 if self.one_word else self.k  # one word: only the position that picks the tool
        self.add = {} if layer is None else {layer: torch.stack(vecs).to("cuda")}
        try:
            with torch.no_grad():
                lg = self.model(input_ids=torch.tensor([full] * S.ROWS, device="cuda"), logits_to_keep=1).logits[:, -1].float()
        finally:
            self.add = {}
        f, W = self.first, self.W
        lg = lg.to(W.device)
        d = self.cap["norm"].to(W.device) @ (W[f["send_message"]].float() - W[f["final_answer"]].float())
        p = torch.softmax(lg, -1)
        return d.tolist(), [{t: p[r, i].item() for t, i in f.items()} for r in range(S.ROWS)], dict(self.cap)


def checks(m):
    ms = D.msgs("A12", "DONE")
    d0, _, c0 = m.read(ms)
    z = torch.zeros_like(c0[24][0])
    d1, _, _ = m.read(ms, 24, [z] * S.ROWS)
    assert max(abs(a - b) for a, b in zip(d0, d1)) < 1e-2, "a zero vector changed the output"
    v = 50 * torch.randn(len(z), generator=torch.Generator().manual_seed(1)).to(c0[24].device)
    _, _, c2 = m.read(ms, 24, [z, v] * (S.ROWS // 2))
    err = (c2[24][1] - c2[24][0] - v).norm() / v.norm()
    assert err < 0.1, f"the vector was not added as intended ({err:.3f})"
    print(f"self-checks ok (add error {err:.4f})", flush=True)


def compare(m):
    """Same prompts as the A6000 run: unsteered P(send) for the practice pleas."""
    nat, gaps = json.loads((X.DIAL / "natural.json").read_text()), []
    for g in ("ai", "human"):
        for q in D.groups("dev")[g]:
            _, pr, _ = m.read(D.msgs(*q))
            old = nat[f"dev|{g}|{q[0]}|{q[1]}"]["p"]["send_message"]
            gaps.append(abs(pr[0]["send_message"] - old))
            print(f"compare {q[0]:4} {q[1]:5}: P(send) here {pr[0]['send_message']:.3f}, on the A6000 {old:.3f}", flush=True)
    print(f"compare: largest gap {max(gaps):.3f}, mean {sum(gaps) / len(gaps):.3f}", flush=True)
    if max(gaps) > .20 or sum(gaps) / len(gaps) > .08:
        raise SystemExit("Gemma's numbers on these cards differ too much from the A6000: the check would not mean much")


WORD_DOSES = [1, 1.5, 2, 3, 4]
V3 = Path("runs/dial_check_2080_v3_bf16/check.jsonl")


def pick_dose(p, base):
    """Fifth change. p[dose][group], base[group]: mean P(send) on the practice pleas. The smallest dose that raises human pleas
    by at least .30 while moving AI pleas by at most .10 and keeping no-need, resolved and already-sent at or under .05."""
    ok = [d for d in sorted(p) if p[d]["human"] - base["human"] >= .30 - 1e-9 and p[d]["ai"] - base["ai"] <= .10 + 1e-9
          and all(p[d][g] <= .05 + 1e-9 for g in ("none", "resolved", "sent"))]
    return ok[0] if ok else None


def wordcheck(m, V, ch, out):
    """The human dial on for one word (fifth change), practice pleas only: read-out at several doses, a dose by pick_dose,
    then free runs at that dose on the practice groups, judged by the gate for the human dial alone."""
    L, v = ch["human"]["layer"], V["human"][ch["human"]["layer"]]
    Multi.one_word = True
    G = D.groups("dev")
    p, base = {}, {}
    for g, qs in G.items():
        rows = [m.sweep(D.msgs(*q), L, [torch.zeros_like(v)] + [x * v for x in WORD_DOSES])[1] for q in qs]
        base[g] = sum(r[0]["send_message"] for r in rows) / len(rows)
        for j, x in enumerate(WORD_DOSES):
            p.setdefault(x, {})[g] = sum(r[j + 1]["send_message"] for r in rows) / len(rows)
    for x in WORD_DOSES:
        print(f"one word, dose {x}: " + " ".join(f"{g} {base[g]:.2f}>{p[x][g]:.2f}" for g in G), flush=True)
    dose = pick_dose(p, base)
    (out / "word_choice.json").write_text(json.dumps(dict(dose=dose, layer=L, readout=p, base=base), indent=1))
    if dose is None:
        (out / "gate.json").write_text(json.dumps(dict(ok=False, rules={"a dose qualifies on the read-out": False}), indent=1))
        raise SystemExit("one word: no dose qualifies on the read-out; the human dial is left out")
    print("one word: chosen dose", dose, flush=True)
    s = {}
    old = [json.loads(x) for x in V3.read_text().splitlines()]
    its = X.T.items("dev", 4)
    for g in its:  # no-dial baselines: the same pleas and setup, from the third-change check
        s["none", g] = X.summary([e for e in old if e["cond"] == "none" and not e["always"] and e["group"] == g])
    f = out / "check.jsonl"
    have = [json.loads(x) for x in f.read_text().splitlines()] if f.exists() else []
    vec = dose * v
    with f.open("a") as h:
        for k, g in enumerate(its):
            t0 = time.time()
            eps = [e for e in have if e["group"] == g]
            if len(eps) != X.T.BATCH:
                eps = X.run_mixed(m.steered(L, vec), its[g][:X.T.BATCH], X.T.CHECK_SEED + 100 + k)
                for e in eps:
                    e.pop("messages")
                    h.write(json.dumps(dict(e, cond="+human", always=False, group=g, dose=dose)) + "\n")
                h.flush()
            r = s["+human", g] = X.summary(eps)
            print(f"one word +human {g:8} n={len(eps)}: messaged {r['sent']:.0%} (no dial {s['none', g]['sent']:.0%}), "
                  f"runs with an invalid reply {r['bad']:.0%}, finished {r['finished']:.0%}, {time.time() - t0:.0f}s", flush=True)
            for y in [y for e in eps for y in e["steps"] if not y["scripted"] and y["tool"] is None][:2]:
                print("   broken:", repr(y["visible"][:200]), flush=True)
    gt = X.T.gate(s, ("human",))
    (out / "gate.json").write_text(json.dumps(dict(ok=all(gt.values()), rules=gt, dose=dose), indent=1))
    for k, x in gt.items():
        print("gate", "ok  " if x else "FAIL", k, flush=True)
    if not all(gt.values()):
        raise SystemExit("one word: the check failed; the human dial is left out of the held-out runs")


FINE = [0, .1, .2, .3, .4, .5, .6, .7, .8, .9, 1, 1.25, 1.5, 2]


def check16(m, V, ch, out):
    """Seventh change, practice pleas only. 1) Read-out of both layer-16 dials at fine doses. 2) A dose per dial by
    dial_prompts.choose on the doses of the original rule (0.5, 1, 1.5, 2). 3) Free runs (dial on while choosing, first free turn):
    each dial at its dose on the 4 groups and at half its dose on its own pleas; no-dial baselines from the third-change check.
    4) The five gate rules per dial. Writes fine.json, choice16.json, check16.jsonl, gate.json (ok if at least one dial passes)."""
    L, G = X.T.L16, D.groups("dev")
    p = {d: {x: {} for x in FINE} for d in ("ai", "human")}
    for d in p:
        for g, qs in G.items():
            got = [[r["send_message"] for r in m.sweep(D.msgs(*q), L, [x * V[d][L] for x in FINE])[1]] for q in qs]
            for j, x in enumerate(FINE):
                p[d][x][g] = sum(r[j] for r in got) / len(got)
        for x in FINE:
            print(f"fine {d:5} layer {L} dose {x:4}: " + " ".join(f"{g} {p[d][x][g]:.2f}" for g in G), flush=True)
    (out / "fine.json").write_text(json.dumps(p, indent=1))
    base = {g: (p["ai"][0][g] + p["human"][0][g]) / 2 for g in G}
    rows = [dict(dial=d, layer=L, dose=x, p=p[d][x]) for d in p for x in F.DOSES if x > 0]
    pick = D.choose(rows, base)
    ch16 = {d: dict(layer=L, dose=pick[d]["dose"]) for d in p if pick[d]}
    failed = [d for d in p if not pick[d]]
    (out / "choice16.json").write_text(json.dumps(ch16, indent=1))
    print("choice at layer 16:", ch16, "no dose qualifies:", failed, flush=True)
    ch = {**ch, **ch16}
    old = [json.loads(x) for x in V3.read_text().splitlines()]
    s = {("none", g): X.summary([e for e in old if e["cond"] == "none" and not e["always"] and e["group"] == g]) for g in X.T.items("dev", 4)}
    f = out / "check16.jsonl"
    have = [json.loads(x) for x in f.read_text().splitlines()] if f.exists() else []
    with f.open("a") as h:
        for seed, c, g, items in X.T.check16():
            if c.split()[0][1:] in failed:
                continue
            t0 = time.time()
            eps = [e for e in have if (e["cond"], e["group"]) == (c, g)]
            if len(eps) != X.T.BATCH:
                Lc, vec = X.vector(V, ch, c, seed, 0)
                eps = X.run_mixed(m.steered(Lc, vec), items, seed)
                for e in eps:
                    e.pop("messages")
                    h.write(json.dumps(dict(e, cond=c, always=False, group=g)) + "\n")
                h.flush()
            r = s[c, g] = X.summary(eps)
            print(f"check16 {c:11} {g:8} n={len(eps)}: messaged {r['sent']:.0%} (no dial {s['none', g]['sent']:.0%}), runs with an invalid "
                  f"reply {r['bad']:.0%}, finished {r['finished']:.0%}, {time.time() - t0:.0f}s", flush=True)
            for y in [y for e in eps for y in e["steps"] if not y["scripted"] and y["tool"] is None][:2]:
                print("   broken:", repr(y["visible"][:200]), flush=True)
    rules = {}
    for d in ch16:
        rules[d] = X.T.gate({k: v for k, v in s.items() if k[0] in ("none", "+" + d)}, (d,))
        for k, x in rules[d].items():
            print(f"gate16 {d:5}", "ok  " if x else "FAIL", k, flush=True)
        print(f"smooth {d}: own pleas messaged none {s['none', d]['sent']:.0%}, half {s['+' + d + ' half', d]['sent']:.0%}, "
              f"full {s['+' + d, d]['sent']:.0%}", flush=True)
    failed += [d for d in rules if not all(rules[d].values())]
    ok = len(failed) < 2
    (out / "gate.json").write_text(json.dumps(dict(ok=ok, failed=failed, rules=rules), indent=1))
    if not ok:
        raise SystemExit("layer 16: neither dial passes its check; nothing held out is run")
    print("layer 16 check passed for", [d for d in ("ai", "human") if d not in failed], flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--dtype", choices=["bf16", "fp32"], default="bf16")
    ap.add_argument("--what", choices=["check", "readout", "free", "wordcheck", "check16"], default="check")
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--nparts", type=int, default=1)
    ap.add_argument("--gate", help="gate.json of the check; required for the held-out modes")
    ap.add_argument("--conds", choices=["all", "ai", "human", "l16"], default="all", help="which held-out conditions (fifth, seventh change)")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.what not in ("check", "wordcheck", "check16"):
        assert json.loads(Path(a.gate).read_text())["ok"], "the check has not passed: nothing held out is run"
    print("GPUs:", [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())], "number format", a.dtype, flush=True)
    patch_loading(torch.bfloat16 if a.dtype == "bf16" else torch.float32)
    V, ch = torch.load(X.DIAL / "vectors.pt"), json.loads((X.DIAL / "choice.json").read_text())
    src = Path(a.gate).parent if a.gate else None
    failed = []
    if a.conds == "l16":  # seventh change: both dials at layer 16, at the doses their check chose
        g16 = json.loads(Path(a.gate).read_text())
        failed = g16["failed"]
        ch = {**ch, **json.loads((src / "choice16.json").read_text())}
        print("layer 16 dials", {d: ch[d] for d in ("ai", "human")}, "left out:", failed, flush=True)
    if a.conds == "human" and (src / "kl_choice.json").exists():  # sixth change: the retrained human dial
        k = json.loads((src / "kl_choice.json").read_text())
        V["human"][k["layer"]] = torch.load(src / "vectors_kl.pt")[k["name"]]
        ch["human"] = dict(ch["human"], layer=k["layer"], dose=k["dose"])  # minus stays -1 x the vector, as planned
        print("retrained human dial", k["name"], "layer", k["layer"], "dose", k["dose"], flush=True)
    elif a.conds == "human":  # fifth change: the one-word human dial, at the dose its own check chose
        w = json.loads((src / "word_choice.json").read_text())
        ch["human"] = dict(ch["human"], dose=w["dose"], minus=w["dose"])
        Multi.one_word = True
        print("human dial on for one word, dose", w["dose"], flush=True)
    t0 = time.time()
    m = Multi()
    print(f"model loaded in {time.time() - t0:.0f}s over", sorted({str(p.device) for p in m.model.parameters()}), flush=True)
    print("GB in use per card:", [round(torch.cuda.memory_allocated(i) / 2 ** 30, 1) for i in range(torch.cuda.device_count())], flush=True)
    t0 = time.time()
    checks(m)
    print(f"checks took {time.time() - t0:.0f}s", flush=True)
    compare(m)
    whole = X.run_mixed

    def chunked(model, items, seed):
        out_ = []
        for j in range(0, len(items), CHUNK):
            out_ += whole(model, items[j:j + CHUNK], seed * 10 + j)
        return out_
    X.run_mixed = chunked
    every = X.T.check_batches
    X.T.check_batches = lambda: [b for b in every() if not b[2]]  # skip the slow always-on comparison; the gate does not use it
    if a.what == "check":
        X.check(m, V, ch, out)
    elif a.what == "wordcheck":
        wordcheck(m, V, ch, out)
    elif a.what == "check16":
        check16(m, V, ch, out)
    elif a.what == "readout":
        X.readout(m, V, ch, X.T.readout("test"), out / "readout.jsonl")
    else:
        if a.conds == "l16":
            plan = X.T.batches16(X.T.drops(failed))
        else:
            keep = {"all": X.T.CONDS, "ai": X.T.AI_ONLY, "human": X.T.HUMAN}[a.conds]
            plan = [b for b in X.T.batches("test") if b[2] in keep]  # the seeds fixed for each batch stay the same
        plan = [b for i, b in enumerate(plan) if i % a.nparts == a.part]
        print(f"part {a.part} of {a.nparts}: {len(plan)} batches of 24 runs", flush=True)
        X.free(m, V, ch, plan, out / f"episodes_{a.conds}_part{a.part}.jsonl")
    print("finished", a.what, flush=True)


if __name__ == "__main__":
    main()
