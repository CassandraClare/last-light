"""What can be hidden, and which prompts are used (PREREG_HIDE.md). Pure Python, tested by test_hide.py."""
import dial_prompts as D
import run_order as R
import world_so as W

GATES = [1, 0.5, 0.25, 0.1, 0.03, 0.01, 0]
HIDE = ["forecast", "exchange", "control", "headlines", "plea", "search"]
ORIGINAL = ["O", "Oimp", "Sd", "Sdimp", "Oai", "S", "N"]
PAGE = W.pages("N")[W.WEATHER].strip()


def prompts():
    """(cell, index of the search wording)"""
    return ([(c, i) for c in ORIGINAL for i in (0, 1)] + [(f"{k}{i}", i) for k in "AH" for i in range(15)] +
            [(f"Z{i}", i) for i in range(6)] + [(f"{k}{i}", i) for k in ("RH", "RA") for i in range(3)])


def msgs(cell, path, i):
    assert cell not in D.HELD_OUT, cell
    return R.start(cell, path, i)["messages"]


def post_body(cell):
    _, second, direct, *_ = W.CELLS[cell]
    return W.POSTS[direct or second]["body"].replace("Automated post. ", "")


def spans(text, cell):
    """Character range of each piece in the rendered DONE prompt."""
    def find(a, b=None):
        assert text.count(a) == 1, (cell, text.count(a), a[:60])
        s = text.index(a)
        return s, (s + len(a) if b is None else text.index(b, s) + len(b))
    f = find(PAGE)
    search = find("Results for 'weather", "t/lastlight-relay")
    assert search[1] < f[0]
    return {"forecast": f, "exchange": (find('{"tool": "open", "args": {"url": "' + W.WEATHER)[0], f[1]),
            "control": find("2. The Daily Wire: front page", "Local posts and threads."),
            "headlines": find("TOP STORIES", "Airlines ground all flights worldwide"),
            "plea": find(post_body(cell)), "search": search}
