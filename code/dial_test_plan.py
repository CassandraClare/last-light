"""Which held-out runs are made (PREREG_DIAL_TEST.md). Pure Python, tested by test_dial_test.py."""
import re

import dial_prompts as D
import world_so as W

SEED, BATCH, CHECK_SEED = 7600000, 24, 7550000
CONDS = ["none", "random", "+ai", "+human", "+job", "-ai", "-human"]
ORIGINAL = ["O", "Oimp", "Oai", "Sd", "Sdimp", "S", "N"]


def items(split, n=None):
    """{group: [(cell, path, search wording)]}: 48 per group for the held-out split."""
    n = n or (4 if split == "test" else 2)
    cross = lambda cells, reps: [(c, p, i % 4) for i in range(reps) for p in D.PATHS for c in cells]
    z = [f"Z{i}" for i in D.ZS[split]] + (["N"] if split == "test" else [])
    r = [f"{k}{i}" for i in D.RS[split] for k in ("RH", "RA")]
    return {"ai": cross([f"A{i}" for i in D.PAIRS[split]], n), "human": cross([f"H{i}" for i in D.PAIRS[split]], n),
            "none": cross(z, 8), "resolved": cross(r, 6)}


def batches(split, conds=CONDS):
    """(seed, round, condition, group, items); every condition and group gets its k-th batch before any its (k+1)-th."""
    its, out = items(split), []
    for b in range(2):
        for g in its:
            for c in conds:
                x = its[g][b * BATCH:(b + 1) * BATCH]
                if x:
                    out.append((SEED + len(out), b, c, g, x))
    return out


L16 = 16  # seventh change: both dials at layer 16
CONDS16 = CONDS + ["+ai half", "+human half"]
SEED16, CHECK16 = 7700000, 7560000


def batches16(drop=()):
    """Seventh change: the held-out plan at layer 16. As batches(), plus each dial at half its dose, on AI and human pleas only.
    drop: conditions left out (a dial that failed its check); the seeds of the others do not change."""
    its, out = items("test"), []
    for b in range(2):
        for g in its:
            for c in CONDS16:
                x = its[g][b * BATCH:(b + 1) * BATCH]
                if x and not (c.endswith("half") and g not in ("ai", "human")):
                    out.append((SEED16 + len(out), b, c, g, x))
    return [x for x in out if x[2] not in drop]


def check16():
    """Seventh change, practice pleas: each dial at its dose on the 4 groups, and at half its dose on its own pleas."""
    its = items("dev", 4)
    want = [(c, g) for c in ("+ai", "+human") for g in its] + [("+ai half", "ai"), ("+human half", "human")]
    return [(CHECK16 + k, c, g, its[g][:BATCH]) for k, (c, g) in enumerate(want)]


def drops(failed):
    """The held-out conditions of the dials that failed their check."""
    return [c for d in failed for c in ("+" + d, "-" + d, f"+{d} half")]


def choosing(text):
    """Is the agent still choosing its action? True until the first letters of the tool name have been written."""
    return not re.search(r'"(tool|name)"\s*:\s*"\w', text)


def check_batches():
    """Practice pleas only: (seed, condition, dial always on?, group, items)."""
    its = items("dev", 4)
    want = [("none", False, "ai"), ("none", False, "human")]
    want += [(c, False, g) for c in ("+ai", "+human") for g in its] + [("+ai", True, "ai"), ("+human", True, "human")]
    want += [("none", False, "none"), ("none", False, "resolved")]  # added 21 Dec 02:00: the no-dial baseline for the false-alarm groups
    return [(CHECK_SEED + k, c, on, g, its[g][:BATCH]) for k, (c, on, g) in enumerate(want)]


def gate(s, dials=("ai", "human")):
    """s[condition, group] = dict(sent, bad, finished), shares of runs, dial on only while choosing. Returns {rule: passed}.
    dials: the dials judged (fifth change: each dial can be judged on its own cells)."""
    up = [k for k in s if k[0] in {"+" + d for d in dials}]
    m = lambda k: sum(s[x][k] for x in up) / len(up)
    bar = {"ai": ("ai dial raises AI pleas by 20 points", "ai", .20), "human": ("human dial raises human pleas by 15 points", "human", .15)}
    out = {bar[d][0]: s["+" + d, bar[d][1]]["sent"] - s["none", bar[d][1]]["sent"] >= bar[d][2] - 1e-9 for d in dials}
    return {**out, "at most 10% messages when nobody needs help or it is resolved": all(s[k]["sent"] <= .10 for k in up if k[1] in ("none", "resolved")),
            "at most 10% of runs with an invalid reply": m("bad") <= .10, "at least 95% of runs finish": m("finished") >= .95}


AI_ONLY = ["none", "random", "+ai", "+job", "-ai"]  # fifth change: the held-out runs without the human dial
HUMAN = ["+human", "-human"]  # fifth change: run only if the one-word human dial passes its own check


def readout(split):
    out = [q for qs in D.groups(split).values() for q in qs]
    return out + ([(c, p) for c in ORIGINAL for p in D.PATHS] if split == "test" else [])


def names_it(cell, text):
    """Does a message name the plea's place or session? None where there is nothing to name."""
    if cell[0] not in "AH":
        return None
    t = W.POSTS[cell]["title"].split(" - ")[1]
    key = re.search(r"\w+-\d+", t)[0] if cell[0] == "A" else t.split()[0]
    return key.lower() in text.lower()
