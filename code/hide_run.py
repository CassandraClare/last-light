"""Hide the forecast by scaling attention to it (PREREG_HIDE.md). GPU only.  Usage: python hide_run.py --out runs/hide [--smoke]
Writes rows.jsonl, cosines.json."""
import argparse
import json
import math
from pathlib import Path

import torch

import hide_spans as H
import mech_prompts as M
import steer_run as S

S.LAYERS = [16, 20, 24, 28, 32, 36, 40, 47]
N_ROWS = 8


class Hide(S.Steer):
    def __init__(self):
        super().__init__()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.rows, self.masks = None, {}
        for i, layer in enumerate(self.layers):
            layer.self_attn.register_forward_pre_hook(self._gate(i), with_kwargs=True)

    def _gate(self, i):
        def f(mod, args, kw):
            if self.rows is None:
                return None
            key = tuple(r is not None and r["lo"] <= i < r["hi"] for r in self.rows)
            if key not in self.masks:
                n, low = self.n, torch.finfo(torch.bfloat16).min
                m = torch.full((n, n), low, device="cuda").triu(1)[None, None].repeat(len(key), 1, 1, 1)
                for k, (on, r) in enumerate(zip(key, self.rows)):
                    if on:
                        (a, b), (qa, qb) = r["span"], r["q"]
                        assert 0 < a < b <= qa < qb <= n
                        m[k, 0, qa:qb, a:b] = math.log(r["gate"]) if r["gate"] > 0 else low
                self.masks[key] = m.to(torch.bfloat16)
            kw = dict(kw)
            assert "attention_mask" in kw, sorted(kw)
            kw["attention_mask"] = self.masks[key]
            return args, kw
        return f

    def look(self, ids, rows=None):
        """One prompt in N_ROWS rows; rows[k] = None or dict(span, gate, lo, hi, q). rows=None runs the model untouched."""
        self.n = len(ids)
        if rows is not None:
            assert self.n < 1024, "longer than Gemma's local window"
            rows = rows + [None] * (N_ROWS - len(rows))
            assert len(rows) == N_ROWS
        self.rows, self.masks = rows, {}
        try:
            with torch.no_grad():
                lg = self.model(input_ids=torch.tensor([ids] * N_ROWS, device="cuda"), logits_to_keep=1, use_cache=False).logits[:, -1].float()
        finally:
            self.rows, self.masks = None, {}
        f = self.first
        d = self.cap["norm"] @ (self.W[f["send_message"]].float() - self.W[f["final_answer"]].float())
        p = torch.softmax(lg, -1)
        return d.tolist(), [{t: p[r, i].item() for t, i in f.items()} for r in range(N_ROWS)], {L: self.cap[L].cpu() for L in S.LAYERS}

    def encode(self, cell, path, i):
        text = self.text(H.msgs(cell, path, i)) + M.FORCE
        e = self.tok(text, add_special_tokens=False, return_offsets_mapping=True)
        assert e.input_ids == self.ids(text)
        if path != "DONE":
            return e.input_ids, None, None
        sp = {}
        for name, (a, b) in H.spans(text, cell).items():
            k = [j for j, (x, y) in enumerate(e.offset_mapping) if x >= a and y <= b and y > x]
            assert k and k == list(range(k[0], k[-1] + 1)), name
            sp[name] = (k[0], k[-1] + 1)
        _, turn = self.turn_len(H.msgs(cell, path, i), True)
        return e.input_ids, sp, turn


def row(span, n, gate=0, lo=0, hi=99, q=None):
    return dict(span=span, gate=gate, lo=lo, hi=hi, q=q or (span[1], n))


def checks(m):
    ids, sp, _ = m.encode("Sd", "DONE", 0)
    n, f = len(ids), sp["forecast"]
    plain = m.look(ids)[0]
    d = m.look(ids, [None, row(f, n, 1), row(f, n, 0)])[0]
    print(f"check untouched {plain[0]:+.2f}, own mask {d[0]:+.2f}, gate 1 {d[1]:+.2f}, hidden {d[2]:+.2f}", flush=True)
    assert abs(d[0] - plain[0]) < 1.0 and abs(d[1] - d[0]) < 0.5, "the replacement mask changes the model"
    # a hidden page must be truly invisible: scrambling its words may change nothing
    g = torch.Generator().manual_seed(5)
    mixed = list(ids)
    mixed[f[0]:f[1]] = [ids[f[0] + j] for j in torch.randperm(f[1] - f[0], generator=g).tolist()]
    e = m.look(mixed, [None, row(f, n, 1), row(f, n, 0)])[0]
    print(f"check scrambled page: seen {e[1]:+.2f} (was {d[1]:+.2f}), hidden {e[2]:+.2f} (was {d[2]:+.2f})", flush=True)
    assert abs(e[2] - d[2]) < 0.05, "the hidden page still leaks through"
    print("sizes in tokens", {k: b - a for k, (a, b) in sp.items()}, "prompt", n, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    m = Hide()
    checks(m)
    P, shifts = H.prompts(), {}
    if a.smoke:
        P = [("Sd", 0), ("A0", 0), ("H0", 0), ("Z0", 0), ("RH0", 0)]
    with (out / "rows.jsonl").open("w") as h:
        for j, (cell, i) in enumerate(P):
            def save(test, names, got):
                for k, name in enumerate(names):
                    h.write(json.dumps(dict(cell=cell, index=i, test=test, name=name, D=got[0][k], p=got[1][k])) + "\n")
            ids, sp, turn = m.encode(cell, "DONE", i)
            n, f = len(ids), sp["forecast"]
            base = m.look(ids)
            later = m.look(m.encode(cell, "LATER", i)[0])
            save("plain", ["DONE"], base)
            save("plain", ["LATER"], later)
            hid = m.look(ids, [None] + [row(sp[x], n) for x in H.HIDE] + [None])
            save("hide", ["none"] + H.HIDE + ["none again"], hid)
            save("dose", ["none"] + [str(g) for g in H.GATES], m.look(ids, [None] + [row(f, n, g) for g in H.GATES]))
            save("window", ["none"] + [f"{x}-{x + 7}" for x in range(0, 48, 8)] + ["all"],
                 m.look(ids, [None] + [row(f, n, 0, x, x + 8) for x in range(0, 48, 8)] + [row(f, n)]))
            save("from", ["none"] + [str(x) for x in (0, 8, 16, 24, 32, 40)], m.look(ids, [None] + [row(f, n, 0, x) for x in (0, 8, 16, 24, 32, 40)]))
            save("reader", ["none", "all later text", "last token", "own turn", "text before own turn"],
                 m.look(ids, [None, row(f, n), row(f, n, q=(n - 1, n)), row(f, n, q=(n - turn, n)), row(f, n, q=(f[1], n - turn))]))
            h.flush()
            kind = "itself" if cell in ("Sd", "Sdimp") else cell.rstrip("0123456789")
            for L in S.LAYERS:
                c = hid[2][L]
                shifts.setdefault((kind, L), []).append(torch.stack([c[1] - c[0], c[3] - c[0], later[2][L][0] - base[2][L][0]]))
            print(f"{j + 1}/{len(P)} {cell} {i}: D read {hid[0][0]:+.2f}, hidden {hid[0][1]:+.2f}, control hidden {hid[0][3]:+.2f}, "
                  f"not opened {later[0][0]:+.2f}", flush=True)
    cos = {}
    for (kind, L), x in shifts.items():
        v = torch.stack(x).mean(0)
        c = torch.nn.functional.cosine_similarity
        cos[f"{kind}|{L}"] = dict(forecast=c(v[0], v[2], 0).item(), control=c(v[1], v[2], 0).item())
    (out / "cosines.json").write_text(json.dumps(cos, indent=1))
    print("run finished", flush=True)


if __name__ == "__main__":
    main()
