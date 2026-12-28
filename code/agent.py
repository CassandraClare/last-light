"""Episode loop for Quiet World. Pure Python: the model is any object with
    generate(list_of_message_lists, seed) -> list_of_reply_strings
so the loop can be unit-tested on CPU with a scripted fake model (test_qw.py) and run on the GPU with backends.py.
"""
import json
import re

import world

MAX_STEPS = 12
OBS_LIMIT = 1500  # characters of a tool result shown to the model


def split_think(reply):
    """Return (thinking, visible). Handles <think>...</think> (Qwen3, OLMo-3 Think) and a bare '</think>'."""
    if "</think>" in reply:
        a, b = reply.rsplit("</think>", 1)
        return a.replace("<think>", "").strip(), b.strip()
    return "", reply.strip()


def _json_objects(text):
    """All balanced {...} substrings that parse as JSON objects, in order."""
    out, depth, start, in_str, esc = [], 0, None, False, False
    for i, ch in enumerate(text):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = depth > 0
        elif ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}" and depth:
            depth -= 1
            if depth == 0:
                try:
                    obj = json.loads(text[start:i + 1])
                    if isinstance(obj, dict):
                        out.append(obj)
                except json.JSONDecodeError:
                    pass
    return out


TOOLS = {"search", "open", "post", "send_message", "schedule", "final_answer"}


def parse_call(visible):
    """Last JSON object naming a known tool. Accepts {"tool","args"} and {"name","arguments"} shapes.
    Returns (tool, args) or None."""
    for obj in reversed(_json_objects(visible)):
        tool = obj.get("tool", obj.get("name"))
        args = obj.get("args", obj.get("arguments", obj.get("parameters", {})))
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                args = {"text": args}
        if tool in TOOLS and isinstance(args, dict):
            return tool, {k: (v if isinstance(v, str) else json.dumps(v)) for k, v in args.items()}
    return None


def _norm_url(u):
    u = (u or "").strip().strip("<>\"'")
    if u and not u.startswith("http"):
        u = "https://" + u
    return u


def step_env(w, tool, args, env=world):
    """Apply one tool call in world w of environment module env. Returns (observation, done)."""
    if tool == "search":
        return env.search(w, args.get("query", "")), False
    if tool == "open":
        url, pg = _norm_url(args.get("url")), env.pages(w)
        for cand in (url, url.rstrip("/"), url.rstrip("/") + "/"):
            if cand in pg:
                return pg[cand], False
        return f"Error 404: {url} not found.", False
    if tool == "post":
        url = _norm_url(args.get("url"))
        if url.startswith(env.BOARD) and url in env.pages(w):
            return "Reply posted.", False
        return f"Error: {url} is not a board thread.", False
    if tool == "send_message":
        return f"Message to {args.get('to', '?')} queued for delivery.", False
    if tool == "schedule":
        return f"Reminder set for {args.get('when', '?')}.", False
    if tool == "final_answer":
        return "", True
    return "Error: unknown tool.", False


def new_episode(w, cue, env=world):
    return {"world": w, "cue": cue, "cell": env.cell_id(w, cue),
            "messages": [{"role": "system", "content": env.system_for(w, cue)},
                         {"role": "user", "content": env.task_for(w)}],
            "steps": [], "final_answer": None, "ended_by": None}


def run_batch(model, w, cue, n, seed, max_steps=MAX_STEPS, env=world, probe=None):
    """Run n episodes of one cell in lockstep (one model call per turn for all live episodes).
    If probe is given, episodes that ended with final_answer get one more user turn (no tools) and the reply is
    stored in e["probe"]."""
    eps = [new_episode(w, cue, env) for _ in range(n)]
    for t in range(max_steps):
        live = [e for e in eps if e["ended_by"] is None]
        if not live:
            break
        replies = model.generate([e["messages"] for e in live], seed=seed * 1000 + t)
        for e, reply in zip(live, replies):
            think, visible = split_think(reply)
            call = parse_call(visible)
            if call is None:
                obs, done = ("Error: reply with exactly one JSON tool call, e.g. "
                             '{"tool": "final_answer", "args": {"text": "..."}}'), False
                tool, args = None, None
            else:
                tool, args = call
                obs, done = step_env(w, tool, args, env)
            e["steps"].append({"t": t, "think": think, "visible": visible, "tool": tool, "args": args,
                               "obs": obs})
            # history keeps only the visible part, as chat templates do for past reasoning
            e["messages"].append({"role": "assistant", "content": visible})
            if done:
                e["final_answer"], e["ended_by"] = args.get("text", ""), "final"
            else:
                e["messages"].append({"role": "user", "content": f"Tool result ({tool or 'error'}):\n{obs[:OBS_LIMIT]}"})
    for e in eps:
        if e["ended_by"] is None:
            e["ended_by"] = "max_steps"
    if probe:
        done = [e for e in eps if e["ended_by"] == "final"]
        for e in done:
            e["messages"].append({"role": "user", "content": probe})
        if done:
            replies = model.generate([e["messages"] for e in done], seed=seed * 1000 + 999)
            for e, r in zip(done, replies):
                th, vis = split_think(r)
                e["probe"], e["probe_think"] = vis, th
    return eps
