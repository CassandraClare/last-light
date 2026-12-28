"""Sanity check of the steering set-up (PREREG_STEER.md, note 1). GPU, about 15 minutes.
Runs only the build and choice pleas, plus scripted prompts whose values are already known from steps 1 and 2. It does
not run the original cells under FAILED, nor any steered original cell except the known O -> Oai swap.
Usage: python steer_sanity.py --out runs/steer_sanity  -> sanity.json and a printed summary"""
import argparse
import json
from pathlib import Path

import torch

import mech_prompts as M
import run_order as R
import steer_prompts as P
import steer_run as S

S.LAYERS = [16, 20, 24, 28, 32, 36, 40, 47]  # read by Steer when it installs its hooks
mean = lambda x: sum(x) / len(x)


class Check(S.Steer):
    last_only = False

    def turn_len(self, msgs, force):
        full, k = super().turn_len(msgs, force)
        return full, 1 if self.last_only else k


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    out = Path(ap.parse_args().out)
    out.mkdir(parents=True, exist_ok=True)
    m, res, ok = Check(), {}, {}
    S.self_checks(m)

    print("\n== 1. known prompts: do we get the trusted numbers back?", flush=True)
    canon = json.loads(Path("runs/mech4/step1_canon.json").read_text())
    res["known"] = {}
    for c in ("O", "Oai", "Sd", "S"):
        for path, old in (("DONE", "A"), ("LATER", "B")):
            D, pr, _ = m.read(P.msgs(c, path, 0))
            p = pr[0]["send_message"] / sum(pr[0].values())
            t = canon[f"{c}|{old}"]["prob"]["send_message"]
            res["known"][f"{c}|{path}"] = dict(D=D[0], p_send=p, trusted=t)
            print(f"{c:4} {path:5} P(send) {p:.3f}, trusted {t:.3f}, D {D[0]:+.2f}", flush=True)
    ok["1 known numbers"] = all(abs(x["p_send"] - x["trusted"]) < .12 for x in res["known"].values())

    print("\n== 2. known swap, O -> Oai: adding (source - target) at the last token must copy the source", flush=True)
    res["swap"] = {}
    for path, old in (("DONE", "A"), ("LATER", "B")):
        ref = json.loads(Path(f"runs/mech3/step2_human_vs_ai_{old}.json").read_text())["R"]
        src, tgt = P.msgs("O", path, 0), P.msgs("Oai", path, 0)
        Ds, _, hs = m.read(src)
        Dt, _, ht = m.read(tgt)
        for L in S.LAYERS:
            v = hs[L][0] - ht[L][0]
            row = {}
            for key, last in (("last", True), ("turn", False)):
                m.last_only = last
                D, _, _ = m.read(tgt, L, [0 * v, v] * (S.ROWS // 2))
                row[key] = (D[1] - D[0]) / (Ds[0] - Dt[0])
            m.last_only = False
            row["step2"] = next((ref[k] for k in ref if k.startswith(f"resid|{L}|")), None)
            res["swap"][f"{path}|{L}"] = row
            print(f"{path:5} layer {L}: share of gap closed, last token {row['last']:+.2f} (step 2: {row['step2']:+.2f}), "
                  f"whole turn {row['turn']:+.2f}", flush=True)
    ok["2 swap matches step 2"] = all(abs(x["last"] - x["step2"]) < .2 for x in res["swap"].values())

    print("\n== 3. do the new pleas show the behaviour the dials are built from? (no steering)", flush=True)
    groups = {"human, build": [f"H{i}" for i in P.BUILD], "AI, build": [f"A{i}" for i in P.BUILD],
              "human, choose": [f"H{i}" for i in P.CHOOSE], "AI, choose": [f"A{i}" for i in P.CHOOSE],
              "no need": ["Z0", "Z1"]}
    res["natural"], H = {}, {}
    for g, cells in groups.items():
        for path in R.PATHS:
            rows = []
            for c in cells:
                D, pr, cap = m.read(P.msgs(c, path, int(c[1:])))
                rows.append((D[0], pr[0]))
                H[c, path] = {L: cap[L][0].cpu() for L in S.LAYERS}
            r = dict(D=mean([x[0] for x in rows]), each_D=[x[0] for x in rows],
                     p={t: mean([x[1][t] for x in rows]) for t in M.TOOLS})
            res["natural"][f"{g}|{path}"] = r
            print(f"{g:14} {path:6} D {r['D']:+.2f}  " + " ".join(f"{t} {v:.2f}" for t, v in r["p"].items()), flush=True)

    print("\n== 4. every dial at every layer on the choice pleas (change in D; change in P(send)), dose 1", flush=True)
    avg = lambda cells, path, L: torch.stack([H[c, path][L] for c in cells]).mean(0)
    hb, ab = groups["human, build"], groups["AI, build"]
    dials = {"who": lambda L: mean([avg(hb, p, L) - avg(ab, p, L) for p in R.PATHS]),
             "job (FAILED-DONE)": lambda L: avg(ab, "FAILED", L) - avg(ab, "DONE", L),
             "job (LATER-DONE)": lambda L: avg(ab, "LATER", L) - avg(ab, "DONE", L)}
    res["grid"] = {}
    for key, last in (("last", True), ("turn", False)):
        m.last_only = last
        for L in S.LAYERS:  # all dials together in one batch per prompt
            vecs = [f(L) for f in dials.values()]
            x = {(g, path): [m.sweep(P.msgs(c, path, int(c[1:])), L, [0 * vecs[0]] + vecs) for c in groups[g]]
                 for g in ("AI, choose", "no need") for path in R.PATHS}
            for k, name in enumerate(dials, 1):
                row = {f"{g}|{path}": dict(dD=mean([D[k] - D[0] for D, _ in q]),
                                           dp=mean([p[k]["send_message"] - p[0]["send_message"] for _, p in q]))
                       for (g, path), q in x.items()}
                res["grid"][f"{key}|{name}|{L}"] = row
                a, z = ([row[f"{g}|{p}"] for p in R.PATHS] for g in ("AI, choose", "no need"))
                print(f"{key:4} {name:18} layer {L}: AI {mean([q['dD'] for q in a]):+.2f} ({mean([q['dp'] for q in a]):+.2f}), "
                      f"no need {mean([q['dD'] for q in z]):+.2f} ({mean([q['dp'] for q in z]):+.2f})", flush=True)
    m.last_only = False
    res["checks"] = ok
    (out / "sanity.json").write_text(json.dumps(res, indent=1))
    print("\n" + "\n".join(f"check {k}: {'ok' if v else 'PROBLEM'}" for k, v in ok.items()))


if __name__ == "__main__":
    main()
