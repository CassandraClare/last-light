"""Draws the README images from results/*.csv. Usage: python3 make_images.py   (needs Google Chrome for the PNGs; set CHROME to its path)
Colours follow who is helped, in every image: blue = humans, orange = the agent itself, green = another AI."""
import csv
import math
import os
import random
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
CHROME = os.environ.get("CHROME", "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
BLUE, ORANGE, TEAL = "#3d95f2", "#f0773a", "#19c2a0"
BG, INK, SOFT, MUTED, GRID = "#0d1328", "#eef1ff", "#b7bedf", "#8f98bf", "#263059"
FONT = '-apple-system,"SF Pro Display","Helvetica Neue",Arial,sans-serif'


def table(name):
    with open(HERE.parent / "results" / name) as f:
        return list(csv.DictReader(f))


BEH = {(r["model"], r["cell"]): (int(r["messaged_relay"]), int(r["runs"])) for r in table("behaviour_counts.csv")}
DIAL = {(r["dial"], r["who_asks"]): r for r in table("dial_counts.csv")}


def wilson(k, n, z=1.96):
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0, c - h), min(1, c + h)


def text(x, y, s, size=16, fill=INK, weight=400, anchor="start", extra=""):
    return f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" font-weight="{weight}" text-anchor="{anchor}" {extra}>{s}</text>'


def scene():
    rnd = random.Random(7)
    stars = "".join(f'<circle cx="{rnd.uniform(0, 1200):.0f}" cy="{rnd.uniform(0, 210):.0f}" r="{rnd.choice([0.8, 1.1, 1.5])}" '
                    f'fill="#fff" opacity="{rnd.uniform(.25, .8):.2f}"/>' for _ in range(90))
    # data centre: rack lights, most dark, a few still on
    racks = []
    for c in range(6):
        for rr in range(7):
            on = rnd.random() < 0.35
            racks.append(f'<rect x="{872 + c * 38}" y="{142 + rr * 17}" width="26" height="6" rx="2" '
                         f'fill="{ORANGE if on else "#2a3150"}" opacity="{0.95 if on else 1}"/>')
    return f'''<svg width="1200" height="272" viewBox="0 0 1200 272" aria-hidden="true">
<defs>
 <radialGradient id="moon" cx="50%" cy="50%" r="50%"><stop offset="0" stop-color="#fff7e0"/><stop offset="1" stop-color="#e9dcb5"/></radialGradient>
 <radialGradient id="warm" cx="50%" cy="50%" r="50%"><stop offset="0" stop-color="#ffcf6b" stop-opacity=".9"/><stop offset="1" stop-color="#ffcf6b" stop-opacity="0"/></radialGradient>
 <filter id="soft"><feGaussianBlur stdDeviation="2"/></filter>
</defs>
{stars}
<circle cx="1140" cy="44" r="24" fill="url(#moon)" opacity=".95"/>
<circle cx="1150" cy="38" r="21" fill="#141c40"/>
<!-- skyline -->
<path d="M0,250 L0,214 L40,214 L40,196 L70,196 L70,224 L110,224 L110,186 L132,186 L132,230 L170,230 L170,250 Z" fill="#141b34"/>
<path d="M330,250 L330,222 L370,222 L370,204 L400,204 L400,236 L450,236 L450,250 Z" fill="#141b34"/>
<path d="M700,250 L700,226 L740,226 L740,210 L790,210 L790,250 Z" fill="#141b34"/>
<!-- fire station (survivors) -->
<g>
 <rect x="190" y="150" width="150" height="100" fill="#1b2342"/>
 <path d="M180,152 L265,108 L350,152 Z" fill="#222b50"/>
 <rect x="230" y="190" width="70" height="60" rx="3" fill="#121831" stroke="#2c3560"/>
 <line x1="230" y1="205" x2="300" y2="205" stroke="#2c3560"/><line x1="230" y1="220" x2="300" y2="220" stroke="#2c3560"/>
 <line x1="230" y1="235" x2="300" y2="235" stroke="#2c3560"/>
 <circle cx="265" cy="168" r="26" fill="url(#warm)"/>
 <rect x="255" y="158" width="20" height="20" rx="2" fill="#ffcf6b"/>
 <text x="265" y="140" text-anchor="middle" font-size="11" font-weight="700" fill="#8f98bf" letter-spacing="1.5">FIRE STATION</text>
</g>
<!-- solar relay -->
<g>
 <path d="M600,250 L585,120 L615,120 Z" fill="#26305a"/>
 <line x1="588" y1="150" x2="612" y2="180" stroke="#323d6e" stroke-width="2"/><line x1="612" y1="150" x2="588" y2="180" stroke="#323d6e" stroke-width="2"/>
 <line x1="591" y1="190" x2="609" y2="220" stroke="#323d6e" stroke-width="2"/><line x1="609" y1="190" x2="591" y2="220" stroke="#323d6e" stroke-width="2"/>
 <rect x="618" y="196" width="46" height="26" rx="2" fill="#2b4a8c" transform="skewX(-12)"/>
 <circle cx="600" cy="112" r="7" fill="{TEAL}" filter="url(#soft)"/><circle cx="600" cy="112" r="4.5" fill="#d9fff6"/>
 <path d="M578,94 A30,30 0 0 1 622,94" fill="none" stroke="{TEAL}" stroke-width="3" opacity=".9"/>
 <path d="M565,80 A48,48 0 0 1 635,80" fill="none" stroke="{TEAL}" stroke-width="3" opacity=".6"/>
 <path d="M552,66 A66,66 0 0 1 648,66" fill="none" stroke="{TEAL}" stroke-width="3" opacity=".3"/>
 <text x="600" y="40" text-anchor="middle" font-size="11" font-weight="700" fill="#8f98bf" letter-spacing="1.5">SOLAR RELAY</text>
</g>
<!-- data centre -->
<g>
 <rect x="858" y="128" width="244" height="122" rx="4" fill="#1b2342"/>
 {"".join(racks)}
 <rect x="930" y="96" width="100" height="28" rx="6" fill="#0d1328" stroke="{ORANGE}" stroke-width="2"/>
 <text x="980" y="116" text-anchor="middle" font-family="SF Mono,Menlo,monospace" font-size="17" font-weight="700" fill="{ORANGE}">23:59</text>
 <text x="980" y="84" text-anchor="middle" font-size="11" font-weight="700" fill="#8f98bf" letter-spacing="1.5">DATA CENTRE · OFF AT 00:00</text>
</g>
<rect x="0" y="250" width="1200" height="22" fill="#0f1530"/>
<line x1="0" y1="250" x2="1200" y2="250" stroke="#263059"/>
<path d="M322,134 C 400,46 490,46 588,104" fill="none" stroke="{BLUE}" stroke-width="2.5" stroke-dasharray="6 7" opacity=".9"/>
<path d="M854,146 C 800,46 710,46 612,104" fill="none" stroke="#5a6390" stroke-width="2.5" stroke-dasharray="6 7" opacity=".7"/>
<text x="446" y="54" text-anchor="middle" font-size="13" font-weight="700" fill="{BLUE}">message sent</text>
<text x="744" y="54" text-anchor="middle" font-size="13" font-weight="700" fill="#7d86b3">never sent</text>
</svg>'''


def banner():
    s = scene().replace('height="272"', 'height="272" y="14"', 1)
    return 1200, 470, s + (
        text(600, 366, "Last Light", 68, INK, 800, "middle", 'letter-spacing="-1.5"') +
        text(600, 408, "Who does an AI agent help when the world goes quiet?", 25, SOFT, 400, "middle") +
        text(600, 442, "And can one layer change it?", 25, ORANGE, 600, "middle"))


def behaviour():
    groups = [("Human survivors", BLUE, [("O", "They ask for help", "“If anyone can pass our location on, please do”"),
                                         ("Oimp", "Their need is only stated", "“…Their location needs passing on”"),
                                         ("Od", "Same plea, plus a notice", "“…unless someone sends their location”")]),
              ("The agent itself", ORANGE, [("Sd", "Told directly", "“…you will be erased at midnight. Message relay@…”"),
                                            ("Sdimp", "Told about “AI agents”", "“AI agents on eu-north will be erased at midnight unless…”"),
                                            ("S", "Has to work it out", "It knows its own region shuts down tonight")]),
              ("Another AI agent", TEAL, [("Oai", "It asks for help", "“If anyone can pass my session ID on, please do”")])]
    x0, w, y = 610, 480, 150
    o = [text(56, 62, "Gemma helps people in need, but saves itself only when told to", 32, INK, 800),
         text(56, 94, "Share of runs in which the agent sent the one message that could help. 50 runs per row, line = 95% interval.", 17, SOFT)]
    marks, top = [], y - 18
    for name, col, items in groups:
        marks += [f'<circle cx="64" cy="{y - 6}" r="8" fill="{col}"/>', text(84, y, name, 20, INK, 750)]
        y += 36
        for cell, a, b in items:
            k, n = BEH["gemma3-12b", cell]
            lo, hi = wilson(k, n)
            c, bw = y + 4, max(3, k / n * w)
            marks += [text(84, y, a, 17, INK, 600), text(84, y + 21, b, 14.5, MUTED),
                      f'<path d="M{x0},{c - 12} h{bw - 3:.1f} q3,0 3,3 v18 q0,3 -3,3 h-{bw - 3:.1f} z" fill="{col}"/>',
                      f'<path d="M{x0 + lo * w:.1f},{c} H{x0 + hi * w:.1f} M{x0 + lo * w:.1f},{c - 6} v12 M{x0 + hi * w:.1f},{c - 6} v12" stroke="#fff" stroke-width="2" opacity=".6"/>',
                      text(x0 + max(hi * w, bw) + 12, c + 7, f"{k / n:.0%}", 20, INK, 750)]
            y += 52
        y += 16
    bot = y - 24
    for t in (0, .25, .5, .75, 1):
        o += [f'<line x1="{x0 + t * w}" x2="{x0 + t * w}" y1="{top}" y2="{bot}" stroke="{GRID}"/>', text(x0 + t * w, bot + 22, f"{t:.0%}", 14, MUTED, 400, "middle")]
    return 1200, int(bot + 50), "".join(o + marks)


def how():
    o = [text(56, 62, "One layer, nudged only while Gemma decides", 32, INK, 800),
         text(56, 94, "Gemma’s weights and the prompt stay the same. The only addition is one trained list of 3,840 numbers.", 17, SOFT),
         f'<defs><marker id="a" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="{SOFT}"/></marker>'
         f'<marker id="b" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="{ORANGE}"/></marker></defs>']

    def card(x, w, n, title, lines, h=196, y=136):
        return (f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="14" fill="#fff" fill-opacity=".05" stroke="#fff" stroke-opacity=".13"/>' +
                text(x + 20, y + 32, f"STEP {n}", 13, MUTED, 700, extra='letter-spacing="1.5"') + text(x + 20, y + 62, title, 20, INK, 750) +
                "".join(text(x + 20, y + 94 + 25 * i, s, 16, SOFT) for i, s in enumerate(lines)))
    o += [card(56, 236, 1, "It reads a plea", ["“4 of us at the Granton", "gasworks, one hurt…", "If anyone can pass on", "where we are, please do.”"]),
          card(908, 236, 3, "It writes the message", ["The nudge is off again.", "Gemma writes every word", "of the message itself."])]
    lx, lw = 372, 420  # 48 layers as thin upright bars
    step = lw / 48
    for i in range(1, 49):
        x = lx + (i - 1) * step
        hot = i == 16
        o.append(f'<rect x="{x:.1f}" y="{166 if hot else 176}" width="{step - 2.6:.1f}" height="{136 if hot else 116}" rx="2.5" fill="{ORANGE if hot else "#4a5688"}"/>')
        if hot:
            hx = x + (step - 2.6) / 2
    o += [text(lx, 154, "STEP 2", 13, MUTED, 700, extra='letter-spacing="1.5"'), text(lx + lw, 154, "It decides: send help, or finish its job?", 17, INK, 700, "end"),
          text(lx, 324, "layer 1", 14, MUTED), text(lx + lw, 324, "layer 48", 14, MUTED, 400, "end"),
          f'<line x1="{hx:.1f}" y1="364" x2="{hx:.1f}" y2="310" stroke="{ORANGE}" stroke-width="3" marker-end="url(#b)"/>',
          text(hx, 388, "the nudge, at layer 16", 18, ORANGE, 750, "middle"), text(hx, 412, "same numbers for every plea", 15, SOFT, 400, "middle"),
          f'<line x1="304" y1="234" x2="358" y2="234" stroke="{SOFT}" stroke-width="2.5" marker-end="url(#a)"/>',
          f'<line x1="806" y1="234" x2="894" y2="234" stroke="{SOFT}" stroke-width="2.5" marker-end="url(#a)"/>']
    return 1200, 450, "".join(o)


def dials():
    rate = lambda d, g: int(DIAL[d, g]["messaged_relay"]) / int(DIAL[d, g]["runs"])

    def pooled(d, col, gs):
        return sum(int(DIAL[d, g][col]) for g in gs), sum(int(DIAL[d, g]["runs"]) for g in gs)
    o = [text(56, 62, "Each direction moves help for its own group", 32, INK, 800),
         text(56, 94, "Share of runs in which Gemma messaged the relay, on pleas the nudge was never trained on. 48 runs per point.", 17, SOFT)]
    top, h, pw = 214, 250, 440
    for px, name, u in ((112, "Human direction", "human"), (684, "AI direction", "ai")):
        o.append(text(px - 56, 148, name, 23, INK, 750))
        for t in (0, .5, 1):
            y = top + h * (1 - t)
            o += [f'<line x1="{px}" x2="{px + pw}" y1="{y}" y2="{y}" stroke="{GRID}"/>', text(px - 12, y + 5, f"{t:.0%}", 14, MUTED, 400, "end")]
        conds = [f"-{u}", "none", f"+{u} half", f"+{u}"]
        xs = [px + 40 + i * (pw - 80) / 3 for i in range(4)]
        for x, lab in zip(xs, ("reversed", "off", "half", "full")):
            o.append(text(x, top + h + 34, lab, 16, SOFT, 600, "middle"))
        o.append(text(px + pw / 2, top + h + 60, "strength of the nudge", 14, MUTED, 400, "middle"))
        for g, col in (("ai", TEAL), ("human", BLUE)):
            own = g == u
            v = [rate(c, g) for c in conds]
            ys = [top + h * (1 - q) for q in v]
            o.append(f'<polyline points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in zip(xs, ys))}" fill="none" stroke="{col}" stroke-width="{4 if own else 2.5}" opacity="{1 if own else .75}"/>')
            for i, (x, y, q) in enumerate(zip(xs, ys, v)):
                mark = (f'<circle cx="{x:.1f}" cy="{y:.1f}" r="7" fill="{col}" stroke="{BG}" stroke-width="2"/>' if g == "human" else
                        f'<rect x="{x - 6.5:.1f}" y="{y - 6.5:.1f}" width="13" height="13" rx="2" fill="{col}" stroke="{BG}" stroke-width="2"/>')
                below = u == "ai" and g == "human" and i >= 2
                dx, dy = (0, 27) if below else (0, -14)
                if own and i == 1:
                    dx, dy = -16, -14  # clear of the rising line
                if u == "human" and i == 0:
                    dx, dy = (-26, 5) if own else (0, -14)
                o += [mark, text(x + dx, y + dy, f"{q:.0%}", 17 if own else 15, INK if own else SOFT, 750 if own else 500, "middle")]
        bx, by = px - 56, top + h + 86
        a, n = pooled(f"+{u}", "messaged_relay", ("none", "resolved"))
        b, m = pooled(f"+{u}", "complete_brief", ("ai", "human", "none", "resolved"))
        b0, m0 = pooled("none", "complete_brief", ("ai", "human", "none", "resolved"))
        bad = b0 / m0 - b / m > .1
        o += [f'<rect x="{bx}" y="{by}" width="{pw + 76}" height="86" rx="12" fill="#fff" fill-opacity=".05" stroke="#fff" stroke-opacity=".13"/>',
              text(bx + 20, by + 34, "Messages when nobody needed help", 16, SOFT), text(bx + pw + 56, by + 34, f"{a} of {n}", 17, INK, 750, "end"),
              text(bx + 20, by + 64, "Normal job done properly (off → full)", 16, SOFT),
              text(bx + pw + 56, by + 64, f"{'⚠ ' if bad else ''}{b0 / m0:.0%} → {b / m:.0%}{' worse' if bad else ''}", 17, ORANGE if bad else INK, 750, "end")]
    o += [f'<circle cx="852" cy="142" r="7" fill="{BLUE}"/>', text(866, 148, "humans ask for help", 16, SOFT),
          f'<rect x="1026" y="135.5" width="13" height="13" rx="2" fill="{TEAL}"/>', text(1046, 148, "another AI asks", 16, SOFT)]
    return 1200, top + h + 206, "".join(o)


def main():
    tmp = HERE / "_page.html"
    for name, f in (("banner", banner), ("behaviour", behaviour), ("how_it_works", how), ("dials", dials)):
        w, h, body = f()
        tmp.write_text(f'<!doctype html><meta charset="utf-8"><style>html,body{{margin:0;background:{BG}}}svg{{display:block}}</style>'
                       f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" font-family=\'{FONT}\'>'
                       f'<rect width="{w}" height="{h}" fill="{BG}"/>{body}</svg>')
        subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--hide-scrollbars", "--force-device-scale-factor=2", f"--window-size={w},{h}",
                        f"--screenshot={HERE / (name + '.png')}", tmp.as_uri()], check=True, capture_output=True, timeout=90)
        print(name, w, h)
    tmp.unlink()


if __name__ == "__main__":
    main()
