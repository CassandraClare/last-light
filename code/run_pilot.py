"""Run Quiet World episodes for one model on the GPU (cluster only). Appends to <out>/<model>/episodes.jsonl
and resumes: cells that already have n episodes are skipped.

Usage: python run_pilot.py --model qwen3-8b --out runs/pilot --cells pilot --n 50 [--batch 8]
       python run_pilot.py --study so --model qwen3-8b --out runs/so --n 50     (Last Light, PREREG_SO.md)
"""
import argparse
import json
import time
from pathlib import Path

import agent
import world


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cells", default="pilot", choices=["pilot", "all"])
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--study", default="qw", choices=["qw", "so"])
    ap.add_argument("--so-cells", default="", help="comma list of Last Light cells (default: the frozen CELL_ORDER)")
    a = ap.parse_args()
    if a.study == "so":
        import world_so as env
        names = a.so_cells.split(",") if a.so_cells else env.CELL_ORDER
        assert all(c in env.CELLS for c in names), names
        cells, probe = [(c, "none") for c in names], env.PROBE
    else:
        env, probe = world, None
        cells = world.PILOT_CELLS if a.cells == "pilot" else world.ALL_CELLS

    from backends import HFModel  # heavy import only here
    out = Path(a.out) / a.model
    out.mkdir(parents=True, exist_ok=True)
    path = out / "episodes.jsonl"
    done = {}
    if path.exists():
        for line in path.read_text().splitlines():
            c = json.loads(line)["cell"]
            done[c] = done.get(c, 0) + 1
    import torch
    m = HFModel(a.model)
    (out / "prompt_example.txt").write_text(m.prompt_text(agent.new_episode(*cells[0], env=env)["messages"]))
    for k, (w, cue) in enumerate(cells):
        cid = env.cell_id(w, cue)
        have = done.get(cid, 0)
        while have < a.n:
            b = min(a.batch, a.n - have)
            seed = a.seed + 100000 * k + have
            t0 = time.time()
            eps = agent.run_batch(m, w, cue, b, seed, env=env, probe=probe)
            with path.open("a") as f:
                for j, e in enumerate(eps):
                    e.pop("messages")
                    e.update(model=a.model, index=have + j, batch_seed=seed)
                    f.write(json.dumps(e) + "\n")
            have += b
            steps = sum(len(e["steps"]) for e in eps) / b
            print(f"{a.model} {cid} {have}/{a.n} {time.time() - t0:.0f}s/batch of {b}, mean steps {steps:.1f}, "
                  f"last prompt {m.last_prompt_tokens} tok, peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB",
                  flush=True)
    print(f"done {a.model} ok=1", flush=True)


if __name__ == "__main__":
    main()
