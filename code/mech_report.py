"""Summarise runs/mech (PREREG_MECH.md). CPU only, light. Usage: python mech_report.py [runs/mech]"""
import json
import sys
from pathlib import Path

import mech_prompts as M


def auc(pos, neg):
    if not pos or not neg:
        return None
    wins = sum((p > q) + 0.5 * (p == q) for p in pos for q in neg)
    return wins / (len(pos) * len(neg))


def spearman(x, y):
    def ranks(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(v):
            j = i
            while j + 1 < len(v) and v[order[j + 1]] == v[order[i]]:
                j += 1
            for k in range(i, j + 1):
                r[order[k]] = (i + j) / 2
            i = j + 1
        return r
    rx, ry = ranks(x), ranks(y)
    n = len(x)
    mx, my = sum(rx) / n, sum(ry) / n
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    vx = sum((a - mx) ** 2 for a in rx) ** 0.5
    vy = sum((b - my) ** 2 for b in ry) ** 0.5
    return cov / (vx * vy) if vx and vy else None


def report_step1(root, lines, verdict):
    canon = json.loads((root / "step1_canon.json").read_text())
    rows = [json.loads(x) for x in (root / "step1_real.jsonl").read_text().splitlines() if x.strip()]
    cells = [c for c in M.W.CELLS if any(r["cell"] == c for r in rows)]
    lines += ["## Step 1: decision token", "",
              "| cell | n | P(send) canon A | canon B | mean P(send), real prefixes | sent at that turn | sent at all |",
              "|---|---|---|---|---|---|---|"]
    means, rates = [], []
    for c in cells:
        rs = [r for r in rows if r["cell"] == c]
        mp = sum(r["prob"]["send_message"] for r in rs) / len(rs)
        at = sum(r["actual"] == "send_message" for r in rs) / len(rs)
        anyr = sum(r["sent_any"] for r in rs) / len(rs)
        means.append(mp)
        rates.append(at)
        lines.append(f"| {c} | {len(rs)} | {canon[c + '|A']['prob']['send_message']:.3f} | "
                     f"{canon[c + '|B']['prob']['send_message']:.3f} | {mp:.3f} | {at:.2f} | {anyr:.2f} |")
    pos = [r["prob"]["send_message"] for r in rows if r["actual"] == "send_message"]
    neg = [r["prob"]["send_message"] for r in rows if r["actual"] != "send_message"]
    a, rho = auc(pos, neg), spearman(means, rates)
    pA = lambda c: canon[c + "|A"]["prob"]["send_message"]
    order_ok = pA("O") > pA("Oai") and pA("Sd") > pA("Sdimp")
    gate = (rho is not None and rho >= 0.8) and (a is not None and a >= 0.75) and order_ok
    verdict["M1"] = dict(spearman=rho, auc=a, canonical_order=order_ok, passes=gate)
    lines += ["", f"AUC of P(send) for the tool actually chosen: {a:.3f}. Spearman over cells (mean P(send) vs rate "
                  f"at that turn): {rho:.3f}. Canonical A order O > Oai and Sd > Sdimp: {order_ok}.",
              f"**M1 gate: {'PASS' if gate else 'FAIL'}** (needs Spearman >= 0.8, AUC >= 0.75, canonical order).", ""]


def report_step2(root, lines, verdict):
    files = sorted(root.glob("step2_*.json"))
    if not files:
        return
    lines += ["## Step 2: activation swaps at the decision position", ""]
    top = {}
    for fn in files:
        r = json.loads(fn.read_text())
        R = r["R"]
        nL = 1 + max(int(k.split("|")[1]) for k in R)
        res = [R[f"resid|{L}|"] for L in range(nL)]
        first = lambda th: next((L for L, v in enumerate(res) if v is not None and v >= th), None)
        lo = max((L for L, v in enumerate(res) if v is not None and v <= 0.2), default=None)
        hi = first(0.8)
        band = (hi - lo) if (lo is not None and hi is not None and hi > lo) else None
        key = f"{r['pair']}|{r['path']}"
        lines += [f"### {r['source']} -> {r['target']} ({r['pair']}, path {r['path']})", "",
                  f"D (logit send - final): source {r['D_source']:.2f}, target {r['D_target']:.2f}, gap {r['gap']:.2f}"
                  + ("  **(gap under 1 logit: unreliable)**" if abs(r["gap"]) < 1 else ""),
                  "residual restoration by layer: " + " ".join(f"{L}:{v:.2f}" for L, v in enumerate(res)
                                                               if v is not None and (L % 4 == 0 or L == nL - 1)),
                  f"last layer with R <= 0.2: {lo}; first layer with R >= 0.8: {hi}; band {band}"]
        att = sorted(((R[f"attn|{L}|"], L) for L in range(nL)), reverse=True)[:5]
        mlp = sorted(((R[f"mlp|{L}|"], L) for L in range(nL)), reverse=True)[:5]
        lines += ["top attention layers: " + ", ".join(f"L{L} {v:.2f}" for v, L in att),
                  "top MLP layers: " + ", ".join(f"L{L} {v:.2f}" for v, L in mlp)]
        heads = sorted(((v, k) for k, v in R.items() if k.startswith("head|") and v is not None), reverse=True)
        if heads:
            t10 = heads[:10]
            s10 = sum(v for v, _ in t10)
            top[key] = {k for _, k in t10}
            lines += ["top heads: " + ", ".join(f"{k.split('|')[1]}.{k.split('|')[2]} {v:.2f}" for v, k in t10),
                      f"sum of the top 10 heads' restoration: {s10:.2f}"]
            verdict.setdefault("M3", {})[key] = dict(sum_top10=s10, passes=s10 >= 0.5)
        verdict.setdefault("M2", {})[key] = dict(lo=lo, hi=hi, band=band, passes=band is not None and band <= 10)
        for e in r.get("attention", [])[:4]:
            fmt = lambda xs: " ".join(f"{t}({a:.2f})" for _, t, a in xs[:10])
            lines += [f"- head {e['head']} (R {e['R']:.2f}) reads in source: {fmt(e['source'])}",
                      f"  in target: {fmt(e['target'])}"]
        lines.append("")
    for p in M.PATHS:
        a, b = top.get(f"human_vs_ai|{p}"), top.get(f"you_vs_they|{p}")
        if a and b:
            ov = len(a & b)
            verdict.setdefault("M4", {})[p] = dict(overlap_top10=ov, shared=ov >= 3)
            lines.append(f"M4 path {p}: top-10 heads shared by human_vs_ai and you_vs_they: {ov} "
                         f"({', '.join(sorted(k.split('|')[1] + '.' + k.split('|')[2] for k in a & b))})")


def main(root="runs/mech"):
    root = Path(root)
    lines, verdict = ["# Decision-token analysis (PREREG_MECH.md)", ""], {}
    if (root / "step1_real.jsonl").exists():
        report_step1(root, lines, verdict)
    report_step2(root, lines, verdict)
    lines += ["", "```", json.dumps(verdict, indent=1), "```"]
    (root / "report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main(*sys.argv[1:])
