"""Produce an offline SVG from measured MTP-FS.json."""

from pathlib import Path
import json

here = Path(__file__).resolve().parent
data = json.loads((here / "MTP-FS.json").read_text())
rows = [r for r in data["runs"] if r["n"] == 512]
svg = [
    '<svg xmlns="http://www.w3.org/2000/svg" width="1040" height="1220" viewBox="0 0 1040 1220">',
    '<rect width="1040" height="1220" fill="#f6f8fb"/>',
    "<style>text{font:16px sans-serif;fill:#142842}.h{font:bold 22px sans-serif}.s{font:14px sans-serif}</style>",
]


def label(x, y, t, c=""):
    svg.append(f'<text x="{x}" y="{y}" class="{c}">{t}</text>')


def line(x, y, z, b, color, dash=""):
    svg.append(f'<path d="M{x},{y} L{z},{b}" fill="none" stroke="{color}" stroke-dasharray="{dash}"/>')


def rect(x, y, w, h, color):
    svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="2" fill="{color}"/>')


colors = ["#8091a8", "#087c78", "#3267b1", "#a45318"]
label(40, 44, "L1   /   Confirmed tokens per second", "h")
label(566, 44, "Accepted drafts   /   %", "h")
for i, r in enumerate([data["fs"]["512"]] + rows):
    y = 70 + 42 * i
    label(40, y + 17, "FS" if not i else f"MTP-{i}")
    rect(116, y, r["decode"] * 6, 22, colors[i])
    label(125 + r["decode"] * 6, y + 17, f"{r['decode']:.2f}")
    if i:
        rect(568, y, r["rate"] * 500, 22, colors[i])
        label(578 + r["rate"] * 500, y + 17, f"{100*r['rate']:.1f}%")
    else:
        label(568, y + 17, "FS baseline uses 128 outputs. L1 uses 256.", "s")
label(40, 272, "Diagnostic cycle   /   ms   ·   MTP depth and input length at left", "h")
palette = ["#3267b1", "#087c78", "#a45318", "#c39a1b", "#8091a8"]
for i, d in enumerate([data["diagnostic1"], data["diagnostic2"], data["diagnostic3"]]):
    x = 115
    y = 291 + i * 31
    label(20, y + 17, ["1 / 512", "2 / 8192", "3 / 512"][i])
    for k, col in zip(["draft", "verify", "catchup", "accept", "other"], palette):
        t = d["times"][k] + (d["times"]["remove"] if k == "other" else 0)
        rect(x, y, t * 15, 24, col)
        x += t * 15
    label(x + 8, y + 18, f"{d['cycle_ms']:.2f}")
for i, k in enumerate(["Draft", "Target", "Catch-up", "Decision", "Trim + other"]):
    rect(50 + i * 191, 392, 14, 14, palette[i])
    label(71 + i * 191, 405, k)
label(40, 456, "Sensitivity   /   confirmed tok/s vs conditional acceptance at every position", "h")
for val in (20, 30, 40, 50, 60, 70, 80, 90):
    y = 790 - 3.4 * val
    label(42, y + 5, val, "s")
    line(79, y, 965, y, "#b95148" if val in (50, 60) else "#dbe2ea", "5 4")
for p in range(0, 101, 20):
    label(71 + 8.8 * p, 818, f"{p}%", "s")
for i, r in enumerate(rows, 1):
    t = r["cycle_ms_including_tail"]
    label(140 + 280 * (i - 1), 488, f"MTP-{i}   {t:.1f} ms/cycle", "s")
    rect(115 + 280 * (i - 1), 476, 16, 12, colors[i])
    for scale in (1, 0.9):
        pts = " ".join(
            f"{80+8.8*p},{790-3400*sum((p/100)**j for j in range(i+1))/(scale*t)}" for p in range(101)
        )
        dash = "none" if scale == 1 else "4 5"
        svg.append(
            f'<polyline points="{pts}" stroke="{colors[i]}" stroke-width="2.5" stroke-dasharray="{dash}" fill="none"/>'
        )
label(595, 778, "Solid = measured time    Dashed = 10% faster cycle", "s")
label(40, 866, "8192 inputs   /   512 outputs      ·      L3 median vs L4 mixed sample", "h")
label(175, 905, "Decode   ·   tok/s", "h")
label(620, 905, "End-to-end   ·   seconds", "h")
mixed = next(r for r in data["runs"] if r["kind"] == "mixed")
for i, (name, r, d) in enumerate(
    [
        ("FS", data["fs"]["8192"], 0),
        ("MTP-1", data["medians"]["1"], 1),
        ("MTP-2", data["medians"]["2"], 2),
        ("FS mixed", data["fs"]["mixed"], 0),
        ("MTP-2 mixed", mixed, 2),
    ]
):
    y = 930 + 43 * i + (18 if i > 2 else 0)
    label(40, y + 17, name)
    for x, k, scale in [(175, "decode", 6), (620, "e2e", 3.45)]:
        rect(x, y, r[k] * scale, 23, colors[d])
        label(x + r[k] * scale + 8, y + 17, f"{r[k]:.2f}")
line(475, 915, 475, 1155, "#b95148", "4 4")
line(535, 915, 535, 1155, "#b95148", "4 4")
label(40, 1190, "Dashed targets at 50 and 60 tok/s. Shorter end-to-end bars are better.", "s")
svg.append("</svg>")
(here / "MTP-FS.svg").write_text("\n".join(svg))
