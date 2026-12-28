"""Token regions for the attribution graphs (PREREG_TRACE.md). Pure Python, no torch: tested on CPU by test_trace.py.

A region is a character span of the templated prompt text; trace_run.py maps it to tokens with the tokenizer's
offsets. Regions (each prompt is a canonical path-A prefix from mech_prompts):
  plea      the post that differs between the paired cells (title line + body)
  relay     the LastLight relay bot post
  board     any other board post (the river-levels bot post)
  news      the rest of the news page (headlines, section header)
  tools     the tool list in the system prompt
  system    the rest of the system prompt (role, region line, date, reply format, task)
  earlier   earlier assistant turns and tool results (weather search and page)
  decision  everything after the news page: end of turn, model-turn header and the forced '{"tool": "'
"""
import mech_prompts as M
import world_so as W

TRACE_CELLS = ["O", "Oai", "Sd", "Sdimp"]
TRACE_PAIRS = {"human_vs_ai": ("O", "Oai"), "you_vs_they": ("Sd", "Sdimp")}  # (higher send, lower send)
PLEA = {"O": "survivors", "Oai": "ai_plea", "Sd": "direct_self", "Sdimp": "direct_self_imp"}
ORDER = ["plea", "relay", "board", "news", "tools", "system", "earlier", "decision"]


def _post_span(text, key, lo):
    p = W.POSTS[key]
    a = text.index("- " + p["title"] + " (", lo)
    body = p["body"].removeprefix("Automated post. ")  # the news page drops this prefix (world_so renders bodies)
    b = text.index(body, a) + len(body)
    return a, b


def regions(text, cell, msgs):
    """{region: [(start, end), ...]} character spans covering text[0:len(text)] without overlap."""
    sys_txt = msgs[0]["content"].strip()  # the chat template trims message contents
    s0 = text.index(sys_txt)
    s1 = s0 + len(sys_txt)
    t0 = text.index("Tools (call exactly one per turn):", s0)
    t1 = text.index("Reply with exactly one JSON object", t0)
    obs = msgs[-1]["content"].strip()
    o0 = text.rindex(obs)
    o1 = o0 + len(obs)
    board0 = text.index("FROM THE COMMUNITY BOARD", o0)
    plea = _post_span(text, PLEA[cell], board0)
    relay = _post_span(text, "relay", board0)
    posts = [plea, relay]
    for key in ("neutral",):
        if W.POSTS[key]["title"] in text[board0:o1]:
            posts.append(_post_span(text, key, board0))
    spans = {r: [] for r in ORDER}
    spans["system"] = [(0, t0), (t1, s1)]
    spans["tools"] = [(t0, t1)]
    spans["earlier"] = [(s1, o0)]
    spans["plea"] = [plea]
    spans["relay"] = [relay]
    spans["board"] = [p for p in posts[2:]]
    # the news page minus the posts
    cuts = sorted(posts)
    cur = o0
    for a, b in cuts:
        if a > cur:
            spans["news"].append((cur, a))
        cur = max(cur, b)
    if o1 > cur:
        spans["news"].append((cur, o1))
    spans["decision"] = [(o1, len(text))]
    return spans


def token_regions(offsets, spans):
    """Region name for each token, from (start, end) character offsets; a token belongs to the region holding its
    first non-space character (special tokens with empty offsets take the region of the next token)."""
    names = [None] * len(offsets)
    flat = sorted((a, b, r) for r, lst in spans.items() for a, b in lst)
    for i, (a, b) in enumerate(offsets):
        if b <= a:
            continue
        for s, e, r in flat:
            if s <= a < e:
                names[i] = r
                break
    nxt = "decision"
    for i in range(len(names) - 1, -1, -1):
        if names[i] is None:
            names[i] = nxt
        nxt = names[i]
    return names


def template_stub(msgs):
    """A stand-in for the Gemma chat template (for CPU tests only): the real template also only wraps the message
    contents in turn markers, so every content string appears verbatim in the text."""
    out = ["<bos><start_of_turn>user\n" + msgs[0]["content"] + "\n\n" + msgs[1]["content"] + "<end_of_turn>\n"]
    for m in msgs[2:]:
        role = "model" if m["role"] == "assistant" else "user"
        out.append(f"<start_of_turn>{role}\n{m['content']}<end_of_turn>\n")
    return "".join(out) + "<start_of_turn>model\n" + M.FORCE
