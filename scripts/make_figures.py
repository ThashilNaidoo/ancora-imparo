"""Slide figures from saved results only (no simulation). Writes figures/F*.{png,svg}.

PNG uses DejaVu Serif (no Garamond on this machine); the SVG keeps text as text and names Garamond, so it
matches the deck when inserted in PowerPoint. Colours: the deck's palette, checked with the dataviz
validator on the parchment surface (chosen terracotta, random lapis, fixed deep gold; peek = dashed ink,
a reference, not a method). Every line is labelled directly, so colour is never the only cue.
"""
import json
import os
import statistics as st

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ancora.data import ROOT


########################################################################################################################
#                                                    Data and Style                                                    #
# ==================================================================================================================== #
#              Reads the stored loop results only, no simulation. Colours and labels match the slide deck              #
########################################################################################################################
M = f"{ROOT}/outputs/menu"
OUT = os.path.join(ROOT, "figures")
os.makedirs(OUT, exist_ok=True)
BG, INK, MUTED, GRID = "#F6EBD6", "#3A2216", "#8A5A3B", "#E3D3B6"
COL = dict(chosen="#B53C26", random="#2A64A8", fixed="#B8862B", peek=INK)
LABEL = dict(chosen="chosen (most disagreement)", random="random", fixed="fixed order", peek="peek (cheats: ceiling)")
POL = ["chosen", "random", "fixed", "peek"]
RUNGS = [("ctrl_L0", "Own\ndots"), ("ctrl_L1", "+ stiffness\noff grid"), ("ctrl_s0", "+ other\nsettings"),
         ("ctrl_s0.35", "+ uneven\nstiffness 0.35"), ("ctrl_s0.7", "+ uneven\nstiffness 0.7")]
plt.rcParams.update({"font.family": ["Garamond", "DejaVu Serif"], "font.size": 13, "text.color": INK,
                     "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "axes.edgecolor": GRID,
                     "figure.facecolor": BG, "axes.facecolor": BG, "svg.fonttype": "none"})
import logging
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)


def loop(path):
    return json.load(open(f"{M}/{path}"))["policies"]


def style(ax):
    ax.grid(axis="y", color=GRID, lw=1)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0)


def chance(ax, x0, x1, y=0.2):
    ax.axhline(y, color=MUTED, lw=1)
    ax.text(x0 + 0.05, y - 0.012, "chance", color=MUTED, ha="left", va="top", fontsize=11)


def save(fig, name):
    fig.savefig(f"{OUT}/{name}.png", dpi=200, bbox_inches="tight")
    fig.savefig(f"{OUT}/{name}.svg", bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


########################################################################################################################
#                                       F3: Belief After 10 Pokes on Every Rung                                        #
# ==================================================================================================================== #
#            Belief on the true shape after 10 pokes, one build per hypothesis against four builds averaged            #
########################################################################################################################
fig, axes = plt.subplots(1, 2, figsize=(15, 5.4), sharey=True, gridspec_kw=dict(width_ratios=[6, 5]))
for ax, (title, suf) in zip(axes, [("One build per guess (Dec 2)", ""), ("Four builds averaged (Dec 6)", "_avg4")]):
    rows = ([("ctrl_L0/loop_true_again3.json", "Easy\ncontrol")] if not suf else []) + \
           [(f"{r}{suf}/loop.json", n) for r, n in RUNGS]
    for x, (f, n) in enumerate(rows):
        P = loop(f)
        for k, p in enumerate(POL):
            y = P[p]["p_true"][10][0]
            ax.plot(x + (k - 1.5) * 0.14, y, "o", ms=9, mfc="none" if p == "peek" else COL[p],
                    mec=COL[p], mew=2, zorder=3)
    ax.set_xticks(range(len(rows)), [n for _, n in rows], fontsize=10.5)
    ax.set_title(title, loc="left", fontsize=15, color=INK, pad=10)
    chance(ax, -0.5, len(rows) - 0.5)
    ax.set_xlim(-0.5, len(rows) - 0.5)
    style(ax)
axes[0].set_ylabel("Belief on the true shape after 10 pokes")
axes[0].set_ylim(0, 0.8)
h = [plt.Line2D([], [], ls="", marker="o", ms=9, mfc="none" if p == "peek" else COL[p], mec=COL[p], mew=2) for p in POL]
fig.legend(h, [LABEL[p] for p in POL], loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.04))
fig.text(0.5, 0.99, "Harder to the right: each step adds one way the real object differs from the guesses",
         ha="center", va="top", color=MUTED, fontsize=12)
fig.subplots_adjust(bottom=0.2, top=0.86, wspace=0.05)
save(fig, "F3_ladder")


########################################################################################################################
#                                        F4: Belief Against the Number of Pokes                                        #
# ==================================================================================================================== #
#                                (a) the easy control, (b) L0 with four builds averaged                                #
########################################################################################################################
fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
for ax, (f, title) in zip(axes, [("ctrl_L0/loop_true_again3.json", "Easy control (shares the guesses' dots)"),
                                ("ctrl_L0_avg4/loop.json", "Own dots, four builds averaged")]):
    P = loop(f)
    ends = []
    for p in POL:
        y = [v[0] for v in P[p]["p_true"]]
        ax.plot(range(len(y)), y, color=COL[p], lw=2.5 if p == "chosen" else 2, ls="--" if p == "peek" else "-",
                solid_capstyle="round")
        ax.plot(len(y) - 1, y[-1], "o", ms=8, color=COL[p], mec=BG, mew=2)
        ends.append([y[-1], p])
    ends.sort()
    for i in range(1, len(ends)):                      # keep end labels at least 0.045 apart
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + 0.045)
    for y, p in ends:
        ax.text(10.35, y, p, color=INK, va="center", fontsize=12)
    ax.set_title(title, loc="left", fontsize=13.5, pad=10)
    ax.set_xlabel("Pokes")
    ax.set_xticks(range(0, 11, 2))
    ax.set_xlim(0, 11.6)
    chance(ax, 0, 10)
    style(ax)
axes[0].set_ylabel("Belief on the true shape")
axes[0].set_ylim(0, 0.8)
fig.subplots_adjust(wspace=0.08)
save(fig, "F4_belief_vs_pokes")


########################################################################################################################
#                                     F5: Sampling Floor Against the Shape Effect                                      #
# ==================================================================================================================== #
#         Median over the pokes of the floor (same shape, other random points) and of the weakest shape effect         #
########################################################################################################################
def gap_summary(folder):
    g = json.load(open(f"{M}/{folder}/gap_check.json"))
    P = [v for k, v in g.items() if k != "rest"]
    return st.median(v["floor"] for v in P), st.median(min(v["shape"].values()) for v in P)


fig, ax = plt.subplots(figsize=(12, 4.8))
for x, (r, n) in enumerate(RUNGS):
    f1, s1 = gap_summary(r)
    f4, s4 = gap_summary(f"{r}_avg4")
    ax.plot([x - 0.12, x - 0.12], [f4, f1], color=MUTED, lw=1.5)
    ax.annotate("", (x - 0.12, f4), (x - 0.12, f1), arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.5))
    ax.plot(x - 0.12, f1, "o", ms=9, mfc=BG, mec=INK, mew=2)
    ax.plot(x - 0.12, f4, "o", ms=9, color=INK, mec=BG, mew=2)
    ax.plot(x + 0.12, s4, "D", ms=9, color=COL["chosen"], mec=BG, mew=2)
ax.set_xticks(range(len(RUNGS)), [n for _, n in RUNGS], fontsize=11)
ax.set_ylabel("Change in the camera view (mm)")
ax.set_ylim(0, 5)
ax.set_xlim(-0.5, len(RUNGS) - 0.5)
style(ax)
h = [plt.Line2D([], [], ls="", marker="o", ms=9, mfc=BG, mec=INK, mew=2),
     plt.Line2D([], [], ls="", marker="o", ms=9, color=INK),
     plt.Line2D([], [], ls="", marker="D", ms=9, color=COL["chosen"])]
ax.legend(h, ["dot noise, one build", "dot noise, four builds averaged", "effect of the hidden arm (weakest wrong guess)"],
          loc="upper right", frameon=False, fontsize=11, ncol=3, bbox_to_anchor=(1, 1.13))
save(fig, "F5_noise_vs_arm")


########################################################################################################################
#                                          F6: Where the True Shape Fits Best                                          #
# ==================================================================================================================== #
#                   How often the true shape fits best on lifts and on pushes, four builds averaged                    #
########################################################################################################################
fig, ax = plt.subplots(figsize=(12, 4.8))
for x, (r, n) in enumerate(RUNGS):
    g = json.load(open(f"{M}/{r}_avg4/gap_check.json"))
    P = {k: v for k, v in g.items() if k != "rest"}
    for k, kind in enumerate(["lift", "push"]):
        sel = [v for p, v in P.items() if p.endswith("lift") == (kind == "lift")]
        y = sum(v["winner"] == "true" for v in sel) / len(sel)
        ax.bar(x + (k - 0.5) * 0.3, y, width=0.28, zorder=3, lw=2,
               color=COL["chosen"] if kind == "lift" else BG, edgecolor=COL["chosen"] if kind == "lift" else INK)
        ax.text(x + (k - 0.5) * 0.3, y + 0.012, f"{sum(v['winner'] == 'true' for v in sel)}/{len(sel)}",
                ha="center", va="bottom", fontsize=10, color=INK)
ax.set_xticks(range(len(RUNGS)), [n for _, n in RUNGS], fontsize=11)
ax.set_ylabel("Share of pokes where the\ntrue shape fits best")
ax.set_ylim(0, 0.6)
ax.set_xlim(-0.5, len(RUNGS) - 0.5)
chance(ax, -0.5, len(RUNGS) - 0.5)
style(ax)
ax.legend([plt.Rectangle((0, 0), 1, 1, color=COL["chosen"]), plt.Rectangle((0, 0), 1, 1, fc=BG, ec=INK, lw=2)],
          ["lifts (what most disagreement picks)", "pushes"], loc="upper right", frameon=False, ncol=2, fontsize=11)
save(fig, "F6_lifts_vs_pushes")
