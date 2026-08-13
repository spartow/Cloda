#!/usr/bin/env python3
"""Generate the vector auditable-governance workflow used in Fig. 1."""
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42})
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures" / "fig1_workflow.pdf"

fig, ax = plt.subplots(figsize=(8.2, 2.2))
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.axis("off")

w, h = 0.22, 0.25
xs = [0.03, 0.39, 0.75]
y_top, y_bot = 0.62, 0.13
fills_top = ["#e8e8f0", "#eaf1e7", "#f3eee4"]
fills_bot = ["#f3e8e8", "#eeeeee", "#f3e8e8"]

boxes = {}
def box(key, x, y, fill, title, subtitle):
    patch = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.025",
                           facecolor=fill, edgecolor="black", linewidth=0.8)
    ax.add_patch(patch)
    ax.text(x+w/2, y+h*0.66, title, ha="center", va="center", fontsize=9)
    ax.text(x+w/2, y+h*0.31, subtitle, ha="center", va="center", fontsize=7.2)
    boxes[key] = (x, y)

box("agents", xs[0], y_top, fills_top[0], "Agents", r"$(x,\ d,\ e(d))$")
box("commit", xs[1], y_top, fills_top[1], "Commit", "Merkle log + STH")
box("gov", xs[2], y_top, fills_top[2], "Governance", "votes + rules")
box("trust", xs[0], y_bot, fills_bot[0], "Trust update", "targeted audit")
box("bft", xs[1], y_bot, fills_bot[1], "BFT validators", "finalize anchors")
box("audit", xs[2], y_bot, fills_bot[2], "Auditors", r"check $C_k$")

def arrow(x1,y1,x2,y2):
    ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2), arrowstyle="-|>", mutation_scale=10,
                                 linewidth=0.9, color="black", shrinkA=0, shrinkB=0))

# Top workflow and cross-layer feedback.
arrow(xs[0]+w, y_top+h/2, xs[1]-0.008, y_top+h/2)
arrow(xs[1]+w, y_top+h/2, xs[2]-0.008, y_top+h/2)
arrow(xs[1]+w/2, y_top-0.008, xs[1]+w/2, y_bot+h+0.008)
arrow(xs[1]-0.008, y_bot+h/2, xs[0]+w, y_bot+h/2)
arrow(xs[1]+w, y_bot+h/2, xs[2]-0.008, y_bot+h/2)
arrow(xs[2]+w/2, y_top-0.008, xs[2]+w/2, y_bot+h+0.008)

fig.subplots_adjust(left=0.01, right=0.99, top=0.98, bottom=0.02)
fig.savefig(OUT, bbox_inches="tight", pad_inches=0.02)
plt.close(fig)
print(OUT)
