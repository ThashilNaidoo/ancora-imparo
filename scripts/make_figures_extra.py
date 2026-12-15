"""The slide figures that need the GPU camera or are drawn: F1, F2, F7. Writes figures/F*.{png,svg}.

  F1  the one camera's view of the real object (the screen hides the arm), and the five guesses for the arm
  F2  the loop diagram; the small bar chart inside is one stored trial (L0, four builds, chosen, seed 0)
  F7  one push seen by the camera: the real object, and how far the true and a wrong twin are from it

Same style as make_figures.py. Reads saved results only; the GPU is used only to draw depth images
(no simulation). Usage: python scripts/make_figures_extra.py
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from ancora.app.store import replay
from ancora.data import ROOT
from ancora.hypotheses import NAMES, SLOTH_LIMB
from ancora.menu import Averaged, camera


########################################################################################################################
#                                                    Data and Style                                                    #
# ==================================================================================================================== #
#                  Same style as make_figures.py. The GPU only draws depth images, it never simulates                  #
########################################################################################################################
OUT = os.path.join(ROOT, "figures")
os.makedirs(OUT, exist_ok=True)
BG, INK, MUTED, GRID, TERRA, GOLD = "#F6EBD6", "#3A2216", "#8A5A3B", "#E3D3B6", "#B53C26", "#D4A03A"
BODY = "#B9A588"                                     # the measured body: a light warm grey-brown
plt.rcParams.update({"font.family": ["Garamond", "DejaVu Serif"], "font.size": 13, "text.color": INK,
                     "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "axes.edgecolor": GRID,
                     "figure.facecolor": BG, "axes.facecolor": BG, "svg.fonttype": "none"})
import logging
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)

H = f"{ROOT}/outputs/hypotheses/ctrl_L0"
TEXT = dict(true="true", missing="missing", short="short", long="long", curled="curled")
# depth shading: near = ink, far = light brown; nothing seen = the background
DEPTH = LinearSegmentedColormap.from_list("depth", [INK, MUTED, "#D9C3A0"])
DIFF = LinearSegmentedColormap.from_list("diff", [BG, GOLD, TERRA, "#7A2A18"])


def save(fig, name):
    fig.savefig(f"{OUT}/{name}.png", dpi=200, bbox_inches="tight")
    fig.savefig(f"{OUT}/{name}.svg", bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


def bare(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def shade(ax, d, lo, hi):
    """A depth image (metres, 0 = nothing) in the deck's colours."""
    img = np.ma.masked_where(d <= 0, d)
    cm = DEPTH.copy()
    cm.set_bad(BG)
    ax.imshow(img, cmap=cm, vmin=lo, vmax=hi, interpolation="nearest")


def crop_box(*masks, pad=12):
    m = np.any(masks, axis=0)
    v, u = np.where(m)
    return max(v.min() - pad, 0), v.max() + pad, max(u.min() - pad, 0), u.max() + pad


########################################################################################################################
#                                        F1: The Sloth and the Five Hypotheses                                         #
# ==================================================================================================================== #
#        The camera's view of the oracle, with the arm behind the occluder, and the five hypotheses for the arm        #
########################################################################################################################
screen = np.load(f"{H}/true.npz")["screen"]
cam = camera(screen)
o = np.load(f"{H}/oracle.npz")
real = o["start"][:int(o["n_surface"])]
hidden = SLOTH_LIMB.mask(real) & (SLOTH_LIMB.coords(real)[0] > SLOTH_LIMB.s0)
seen = cam.depth(real).cpu().numpy()
full = cam.depth(real, occlude=False).cpu().numpy()
arm = cam.depth(real[hidden], occlude=False).cpu().numpy() > 0
blocked = cam.blocked.cpu().numpy()
v0, v1, u0, u1 = crop_box(full > 0, blocked)
lo, hi = np.percentile(full[full > 0], [2, 98])

fig = plt.figure(figsize=(15, 5.6))
gs = fig.add_gridspec(2, 4, width_ratios=[2.3, 1, 1, 1], wspace=0.04, hspace=0.12)
ax = fig.add_subplot(gs[:, 0])
shade(ax, seen, lo, hi)
ax.imshow(np.ma.masked_where(~blocked, blocked), cmap=LinearSegmentedColormap.from_list("s", [GOLD, GOLD]),
          alpha=0.55, interpolation="nearest")
ax.contour(arm & blocked, levels=[0.5], colors=[TERRA], linewidths=1.6, linestyles="--")
vs, us = np.where(blocked)
ax.text(us.mean(), vs.min() - 6, "screen", color=INK, ha="center", va="bottom", fontsize=13)
va, ua = np.where(arm & blocked)
if len(va):
    ax.annotate("hidden arm", (ua.max(), va.mean()), (u1 - 4, va.mean() - 40), color=TERRA, fontsize=12,
                ha="right", arrowprops=dict(arrowstyle="-", color=TERRA, lw=1))
ax.set_xlim(u0, u1)
ax.set_ylim(v1, v0)
ax.set_title("What the one camera sees", loc="left", fontsize=15, pad=8)
bare(ax)

pos = [(0, 1), (0, 2), (0, 3), (1, 1), (1, 2)]
for (r, c), name in zip(pos, NAMES):
    z = np.load(f"{H}/{name}.npz")
    p, limb = z["surface"], z["limb"].astype(bool)
    a = fig.add_subplot(gs[r, c])
    k = np.argsort(-p[:, 2])                    # z is down: draw the lowest points first
    col = np.where(limb[k], TERRA, BODY)
    a.scatter(p[k, 1], -p[k, 0], s=1.2, c=col, linewidths=0)
    a.set_aspect("equal")
    a.set_xlim(-0.13, 0.41)
    a.set_ylim(-0.33, 0.09)
    a.text(0.02, 0.97, TEXT[name], transform=a.transAxes, ha="left", va="top", fontsize=13,
           color=TERRA if name == "true" else INK)
    bare(a)
a = fig.add_subplot(gs[1, 3])
bare(a)
a.text(0.05, 0.5, "Five guesses for the hidden arm,\nseen from above.\nThe rest of the body is the same\n"
       "in all five, so at rest the camera\nsees the same image for each.", transform=a.transAxes,
       ha="left", va="center", fontsize=11.5, color=MUTED)
save(fig, "F1_sloth_and_guesses")


########################################################################################################################
#                                                     F2: The Loop                                                     #
# ==================================================================================================================== #
#          The loop diagram. The bars inside are one stored trial: L0, four builds, chosen, seed 0, 10 pokes           #
########################################################################################################################
ep = replay("L0", "chosen", 0)
mass = ep["steps"][-1]["mass"]
fig, ax = plt.subplots(figsize=(11, 8))
ax.set_xlim(-1.75, 1.75)
ax.set_ylim(-1.32, 1.32)
ax.set_aspect("equal")
bare(ax)
steps = [("Guesses", "5 possible shapes\nfor the hidden part"),
         ("25 twins", "each shape at 5 stiffnesses,\na spring model of each"),
         ("Choose a poke", "the one where the twins'\npredictions disagree most"),
         ("Poke and watch", "do it on the real object;\nthe one camera records it"),
         ("Re-weight", "twins that predicted it well\ngain belief, the rest lose it")]
R = 1.0
ang = [90 - 72 * i for i in range(5)]
xy = [(R * np.cos(np.radians(t)) * 1.25, R * np.sin(np.radians(t))) for t in ang]
boxes = []
for i, ((x, y), (head, sub)) in enumerate(zip(xy, steps)):
    hl = i == 2
    box = FancyBboxPatch((x - 0.48, y - 0.21), 0.96, 0.42, boxstyle="round,pad=0.02,rounding_size=0.08",
                         fc=TERRA if hl else BG, ec=TERRA if hl else INK, lw=2, zorder=2)
    ax.add_patch(box)
    boxes.append(box)
    ax.text(x, y + 0.08, head, ha="center", va="center", fontsize=16, weight="bold",
            color=BG if hl else INK, zorder=3)
    ax.text(x, y - 0.09, sub, ha="center", va="center", fontsize=10.5, color=BG if hl else MUTED, zorder=3,
            linespacing=1.1)
for i in range(5):
    (x0, y0), (x1, y1) = xy[i], xy[(i + 1) % 5]
    a = FancyArrowPatch((x0, y0), (x1, y1), connectionstyle="arc3,rad=-0.18", arrowstyle="-|>",
                        mutation_scale=18, color=GOLD, lw=2.2, patchA=boxes[i], patchB=boxes[(i + 1) % 5],
                        shrinkA=4, shrinkB=6, zorder=1)
    ax.add_patch(a)
ax.text(0.5 * (xy[4][0] + xy[0][0]) - 0.32, 0.5 * (xy[4][1] + xy[0][1]) + 0.1, "repeat", color=GOLD,
        fontsize=12, style="italic", ha="center")
# the belief bars in the middle: one stored trial after 10 pokes
inset = ax.inset_axes([-0.55, -0.3, 1.1, 0.5], transform=ax.transData)
inset.bar(range(5), mass, color=[TERRA] + [BODY] * 4, width=0.7)
inset.axhline(0.2, color=MUTED, lw=1)
inset.set_xticks(range(5), [TEXT[n] for n in ep["names"]], fontsize=10.5)
inset.set_yticks([])
inset.set_ylim(0, 0.6)
for s in ("top", "right", "left"):
    inset.spines[s].set_visible(False)
inset.tick_params(length=0)
inset.set_facecolor("none")
inset.set_title("belief on each shape", fontsize=12, color=INK, pad=4)
ax.text(0, -0.47, "one trial after 10 pokes; line = chance", ha="center", fontsize=9, color=MUTED)
save(fig, "F2_loop")
print("F2 bars (L0, four builds, chosen, seed 0, after 10 pokes):", dict(zip(ep["names"], np.round(mass, 3))))


########################################################################################################################
#                                                     F7: One Push                                                     #
# ==================================================================================================================== #
#         One push seen by the camera: the oracle, and how far the true and the closest wrong twin are from it         #
#               A picked example: the push where the true twin beats the closest wrong twin by the most                #
########################################################################################################################
M = f"{ROOT}/outputs/menu"
builds = [ln.strip() for ln in open(f"{M}/ctrl_L0_avg4/builds.txt") if ln.strip()]
c = np.load(f"{M}/ctrl_L0_avg4/loop_cache.npz")
err, pokes, tw = c["err"], [str(p) for p in c["pokes"]], [str(n) for n in c["twin_names"]]
ref = json.load(open(f"{M}/ctrl_L0_avg4/loop.json"))["reference"]["best_true_twin_name"] \
    if "best_true_twin_name" in json.load(open(f"{M}/ctrl_L0_avg4/loop.json"))["reference"] else "true/3"
k = ref.split("/")[1]                                  # the stiffness of the best true twin
true_i = tw.index(f"true/{k}")
wrong = [tw.index(f"{n}/{k}") for n in NAMES if n != "true"]
# the push where the true twin beats the closest wrong twin by the most (an example, not a typical poke)
push = [j for j, p in enumerate(pokes) if "push" in p]
j = max(push, key=lambda j: err[j, wrong].min() - err[j, true_i])
w_i = wrong[int(np.argmin(err[j, wrong]))]
m = Averaged([f"{M}/{b}" for b in builds])
img, tru = m.load(m.ids[j])
names_all = list(m.names)
gi = lambda n: names_all.index(n)
real_d = tru[0, -1].numpy()
twin_d = {n: img[gi(n), -1].numpy() for n in (tw[true_i], tw[w_i])}


def diff_mm(a, b, cap=10.0):
    both, one = (a > 0) & (b > 0), (a > 0) ^ (b > 0)
    d = np.where(both, np.abs(a - b) * 1000, 0.0)
    d[one] = cap
    return np.ma.masked_where(~(both | one), np.minimum(d, cap))


v0, v1, u0, u1 = crop_box(real_d > 0, *[d > 0 for d in twin_d.values()])
lo, hi = np.percentile(real_d[real_d > 0], [2, 98])
fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), gridspec_kw=dict(wspace=0.05))
shade(axes[0], real_d, lo, hi)
axes[0].set_title("The real object\nafter one push", loc="left", fontsize=14)
cm = DIFF.copy()
cm.set_bad(BG)
for ax, n in zip(axes[1:], twin_d):
    im = ax.imshow(diff_mm(twin_d[n], real_d), cmap=cm, vmin=0, vmax=10, interpolation="nearest")
    shape = n.split("/")[0]
    ax.set_title(f"{TEXT[shape]} twin\n{err[j, tw.index(n)]:.1f} mm from the real object", loc="left",
                 fontsize=14, color=TERRA if shape == "true" else INK)
for ax in axes:
    ax.set_xlim(u0, u1)
    ax.set_ylim(v1, v0)
    bare(ax)
cb = fig.colorbar(im, ax=axes[1:], fraction=0.03, pad=0.01)
cb.set_label("difference (mm; 10 = only one of them is there)", fontsize=11)
cb.outline.set_visible(False)
save(fig, "F7_one_push")
print(f"F7: poke {pokes[j]}, stiffness index {k}; err true {err[j, true_i]:.2f} mm, closest wrong "
      f"{tw[w_i]} {err[j, w_i]:.2f} mm (four builds averaged, noise-free real object, from loop_cache)")
