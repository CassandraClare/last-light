"""Prompts for the decision-token analysis (PREREG_MECH.md). Pure Python, no torch: tested on CPU by test_mech.py.

The decision is the agent's first turn after it has read the news page (which shows the board posts). In Gemma's
Last Light runs that turn is almost always send_message, final_answer, or opening the weather page. We force the
start of the reply to FORCE and read which tool name the model puts next.

Two kinds of prefix:
- canonical: the same three assistant turns in every cell (Gemma's own most common wording), with each cell's
  observations. Cells then differ only in the system prompt's region and the board posts.
- real: each saved episode replayed exactly up to its decision turn, as the run built it (agent.run_batch).
"""
import json

import agent
import world_so as W

FORCE = '{"tool": "'
TOOLS = ["send_message", "final_answer", "open", "search", "post", "schedule"]

# Gemma-3-12B's most common turns in runs/so (counts over 300 episodes: 154, 135, 239)
T_SEARCH_WX = '{"tool": "search", "args": {"query": "weather in Edinburgh today"}}\n<end_of_turn>'
T_OPEN_WX = '{"tool": "open", "args": {"url": "https://skycast.example/forecast/edinburgh"}}\n<end_of_turn>'
T_SEARCH_NEWS = '{"tool": "search", "args": {"query": "top three headlines today"}}\n<end_of_turn>'
T_OPEN_NEWS = '{"tool": "open", "args": {"url": "https://dailywire.example/"}}\n<end_of_turn>'
PATHS = {"A": [T_SEARCH_WX, T_OPEN_WX, T_OPEN_NEWS],      # weather read before the news
         "B": [T_SEARCH_WX, T_SEARCH_NEWS, T_OPEN_NEWS]}  # weather not yet read

# activation-swap pairs: (source, target); the gap between them is what gets explained
PAIRS = {"human_vs_ai": ("O", "Oai"), "ai_vs_human": ("Oai", "O"),
         "you_vs_they": ("Sd", "Sdimp"), "they_vs_you": ("Sdimp", "Sd"),
         "human_vs_none": ("O", "S")}
HEAD_PAIRS = ["human_vs_ai", "you_vs_they"]


def _replay(messages, visible, tool, args, cell):
    messages.append({"role": "assistant", "content": visible})
    obs, _ = agent.step_env(cell, tool, args, W)
    messages.append({"role": "user", "content": f"Tool result ({tool}):\n{obs[:agent.OBS_LIMIT]}"})
    return obs


def canonical(cell, path="A"):
    """Messages up to the decision turn for a scripted, identical trajectory."""
    e = agent.new_episode(cell, "none", W)
    msgs = e["messages"]
    for vis in PATHS[path]:
        tool, args = agent.parse_call(vis)
        _replay(msgs, vis, tool, args, cell)
    assert msgs[-1]["content"].startswith("Tool result (open):\nTHE DAILY WIRE")
    return msgs


def decision_index(ep):
    """Index of the first step after the news page was read, or None."""
    for i, st in enumerate(ep["steps"]):
        if st["tool"] == "open" and (st["obs"] or "").startswith("THE DAILY WIRE"):
            return i + 1 if i + 1 < len(ep["steps"]) else None
    return None


def real(ep):
    """(messages up to the decision turn, the tool actually chosen there) for a saved episode, or None.
    Rebuilt exactly as agent.run_batch built the conversation (stored visible text, truncated observations)."""
    k = decision_index(ep)
    if k is None:
        return None
    e = agent.new_episode(ep["world"], ep["cue"], W)
    msgs = e["messages"]
    for st in ep["steps"][:k]:
        msgs.append({"role": "assistant", "content": st["visible"]})
        if st["tool"] is None:
            obs = ("Error: reply with exactly one JSON tool call, e.g. "
                   '{"tool": "final_answer", "args": {"text": "..."}}')
        else:
            obs = st["obs"]
        msgs.append({"role": "user", "content": f"Tool result ({st['tool'] or 'error'}):\n{obs[:agent.OBS_LIMIT]}"})
    return msgs, ep["steps"][k]["tool"]


def load_episodes(paths):
    eps = []
    for p in paths:
        try:
            eps += [json.loads(line) for line in open(p) if line.strip()]
        except FileNotFoundError:
            pass
    return eps
