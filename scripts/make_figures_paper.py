"""Report figures F1-F6 in paper style. Writes figures/paper/F*.{pdf,png}.

Same data as the slide figures (make_figures.py, make_figures_extra.py), drawn for a two-column paper:
white background, a Times-like font (STIX), sizes in real inches so text stays 7-8 pt after inclusion
(one column = 3.35 in, full width = 7.0 in), and the report's terms (hypothesis, uniform prior, levels
L0-L4, peek as an upper reference). Reads saved results only; the GPU is used only to draw depth images
for F1. Usage: python scripts/make_figures_paper.py
"""
import json
import os
import statistics as st

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from ancora.app.store import replay
from ancora.data import ROOT
from ancora.hypotheses import NAMES, SLOTH_LIMB
from ancora.menu import camera


########################################################################################################################
#                                                    Data and Style                                                    #
# ==================================================================================================================== #
#               Report figures in paper style: white background, a Times-like font, sizes in real inches               #
#                    Reads saved results only. The GPU only draws depth images, it never simulates                     #
########################################################################################################################
M = f"{ROOT}/outputs/menu"
H = f"{ROOT}/outputs/hypotheses/ctrl_L0"
OUT = os.path.join(ROOT, "figures", "paper")
os.makedirs(OUT, exist_ok=True)

COLUMN, PAGE = 3.35, 7.0                                     # inches
INK, GREY, LIGHT = "#000000", "#666666", "#DDDDDD"
COL = dict(chosen="#B53C26", random="#2A64A8", fixed="#B8862B", peek=INK)
LABEL = dict(chosen="Chosen", random="Random", fixed="Fixed", peek="Peek (upper reference)")
POL = ["chosen", "random", "fixed", "peek"]
LEVELS = [("ctrl_L0", "L0"), ("ctrl_L1", "L1"), ("ctrl_s0", "L2"), ("ctrl_s0.35", "L3"), ("ctrl_s0.7", "L4")]
CONTROL = "ctrl_L0/loop_true_again3.json"                     # easy control: another build of the true hypothesis
TERRA, BODY = "#B53C26", "#BBBBBB"

plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral"], "mathtext.fontset": "stix",
                     "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
                     "legend.fontsize": 7.5, "axes.titlesize": 8, "axes.linewidth": 0.6,
                     "axes.edgecolor": INK, "pdf.fonttype": 42})
import logging
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)


def save(fig, name):
    fig.savefig(f"{OUT}/{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(f"{OUT}/{name}.png", dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("wrote", name)


def loop(path):
    return json.load(open(f"{M}/{path}"))["policies"]


def style(ax):
    ax.grid(axis="y", color=LIGHT, lw=0.5)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=2, width=0.6)


def prior(ax, label=True):
    ax.axhline(0.2, color=GREY, lw=0.8, ls=":")
    if label:
        ax.text(1.0, 0.2, "uniform prior", transform=ax.get_yaxis_transform(), ha="right", va="bottom",
                fontsize=7, color=GREY)


def bare(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def marker(p):
    return dict(ls="", marker="o", ms=4.5, mfc="white" if p == "peek" else COL[p], mec=COL[p], mew=1)


########################################################################################################################
#                                               F1: Input and Hypotheses                                               #
# ==================================================================================================================== #
#                 The occluded depth image the method gets, and the five hypotheses for the hidden arm                 #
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
v, u = np.where((full > 0) | blocked)
v0, v1, u0, u1 = max(v.min() - 8, 0), v.max() + 8, max(u.min() - 8, 0), u.max() + 8
lo, hi = np.percentile(full[full > 0], [2, 98])

fig = plt.figure(figsize=(PAGE, 1.75))
gs = fig.add_gridspec(1, 6, width_ratios=[1.9, 1, 1, 1, 1, 1], wspace=0.05)
ax = fig.add_subplot(gs[0])
cm = plt.get_cmap("gray").copy()
cm.set_bad("white")
ax.imshow(np.ma.masked_where(seen <= 0, seen), cmap=cm, vmin=lo, vmax=hi + 0.6 * (hi - lo), interpolation="nearest")
ax.imshow(np.ma.masked_where(~blocked, blocked), cmap=LinearSegmentedColormap.from_list("s", ["#E8C77A"] * 2),
          alpha=0.6, interpolation="nearest")
ax.contour(arm & blocked, levels=[0.5], colors=[TERRA], linewidths=0.9, linestyles="--")
vs, us = np.where(blocked)
ax.text(us.max() + 4, vs.mean(), "occluder", ha="left", va="center", fontsize=7)
ax.set_xlim(u0, u1)
ax.set_ylim(v1, v0)
ax.set_title("(a) Input depth image", loc="left")
bare(ax)
for i, name in enumerate(NAMES):
    z = np.load(f"{H}/{name}.npz")
    p, limb = z["surface"], z["limb"].astype(bool)
    a = fig.add_subplot(gs[i + 1])
    k = np.argsort(-p[:, 2])                                    # z is down: draw the lowest points first
    a.scatter(p[k, 1], -p[k, 0], s=0.15, c=np.where(limb[k], TERRA, BODY), linewidths=0, rasterized=True)
    a.set_aspect("equal")
    a.set_xlim(-0.13, 0.41)
    a.set_ylim(-0.33, 0.09)
    a.set_title(("(b) " if i == 0 else "") + name, loc="left")
    bare(a)
save(fig, "F1_sloth_and_hypotheses")


########################################################################################################################
#                                                     F2: The Loop                                                     #
# ==================================================================================================================== #
#                         The loop diagram, with the belief of one stored trial after 10 pokes                         #
########################################################################################################################
ep = replay("L0", "chosen", 0)
mass = ep["steps"][-1]["mass"]
fig, ax = plt.subplots(figsize=(COLUMN, 2.6))
ax.set_xlim(-1.75, 1.75)
ax.set_ylim(-1.3, 1.3)
bare(ax)
steps = [("Hypotheses", "5 shapes for the\noccluded arm"),
         ("Twins", "5 shapes $\\times$\n5 stiffnesses"),
         ("Select poke", "max. expected\ndisagreement (Eq. 2)"),
         ("Observe", "execute the poke,\nrender the view"),
         ("Update", "re-weight (Eq. 3),\nprune, refit")]
ang = [90 - 72 * i for i in range(5)]
xy = [(1.25 * np.cos(np.radians(t)), np.sin(np.radians(t))) for t in ang]
boxes = []
for i, ((x, y), (head, sub)) in enumerate(zip(xy, steps)):
    box = FancyBboxPatch((x - 0.52, y - 0.24), 1.04, 0.48, boxstyle="round,pad=0.02,rounding_size=0.06",
                         fc="white", ec=TERRA if i == 2 else INK, lw=1.4 if i == 2 else 0.7, zorder=2)
    ax.add_patch(box)
    boxes.append(box)
    ax.text(x, y + 0.11, head, ha="center", va="center", fontsize=8, weight="bold", zorder=3)
    ax.text(x, y - 0.09, sub, ha="center", va="center", fontsize=6.5, color=GREY, zorder=3, linespacing=1.05)
for i in range(5):
    ax.add_patch(FancyArrowPatch(xy[i], xy[(i + 1) % 5], connectionstyle="arc3,rad=-0.18", arrowstyle="-|>",
                                 mutation_scale=7, color=INK, lw=0.7, patchA=boxes[i], patchB=boxes[(i + 1) % 5],
                                 shrinkA=2, shrinkB=3, zorder=1))
inset = ax.inset_axes([-0.62, -0.25, 1.24, 0.5], transform=ax.transData)
inset.bar(range(5), mass, color=[TERRA] + [BODY] * 4, width=0.7)
inset.axhline(0.2, color=GREY, lw=0.8, ls=":")
inset.set_xticks(range(5), list(ep["names"]), fontsize=5.5, rotation=35, ha="right", rotation_mode="anchor")
inset.set_yticks([])
inset.set_ylim(0, 0.6)
for s in ("top", "right", "left"):
    inset.spines[s].set_visible(False)
inset.spines["bottom"].set_linewidth(0.5)
inset.tick_params(length=0, pad=1.5)
inset.set_facecolor("none")
inset.set_title("belief per shape", fontsize=6.5, pad=2)
save(fig, "F2_loop")


########################################################################################################################
#                                       F3: Belief After 10 Pokes on Every Level                                       #
# ==================================================================================================================== #
#                                (a) one build per hypothesis, (b) four builds averaged                                #
########################################################################################################################
fig, axes = plt.subplots(1, 2, figsize=(PAGE, 2.1), sharey=True, gridspec_kw=dict(width_ratios=[6, 5]))
for ax, (title, suf) in zip(axes, [("(a) One build per hypothesis", ""), ("(b) Four builds averaged", "_avg4")]):
    rows = ([(CONTROL, "Control")] if not suf else []) + [(f"{r}{suf}/loop.json", n) for r, n in LEVELS]
    for x, (f, n) in enumerate(rows):
        P = loop(f)
        for k, p in enumerate(POL):
            ax.plot(x + (k - 1.5) * 0.15, P[p]["p_true"][10][0], zorder=3, **marker(p))
    ax.set_xticks(range(len(rows)), [n for _, n in rows])
    ax.set_xlim(-0.5, len(rows) - 0.5)
    ax.set_title(title, loc="left")
    prior(ax, label=False)
    style(ax)
axes[0].set_ylabel("Belief on the true shape\nafter 10 pokes")
axes[0].set_ylim(0, 0.8)
fig.legend([plt.Line2D([], [], **marker(p)) for p in POL], [LABEL[p] for p in POL], loc="lower center",
           ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.03))
fig.subplots_adjust(wspace=0.06, bottom=0.2)
save(fig, "F3_ladder")


########################################################################################################################
#                                        F4: Belief Against the Number of Pokes                                        #
# ==================================================================================================================== #
#                                (c) the easy control, (d) L0 with four builds averaged                                #
########################################################################################################################
fig, axes = plt.subplots(1, 2, figsize=(PAGE, 1.9), sharey=True)
for ax, (f, title) in zip(axes, [(CONTROL, "(c) Easy control (L$-$1), one build"), ("ctrl_L0_avg4/loop.json", "(d) L0, four builds averaged")]):
    P = loop(f)
    ends = []
    for p in POL:
        y = [v[0] for v in P[p]["p_true"]]
        ax.plot(range(len(y)), y, color=COL[p], lw=1.4 if p == "chosen" else 1.0, ls="--" if p == "peek" else "-")
        ends.append([y[-1], p])
    ends.sort()
    for i in range(1, len(ends)):                               # keep end labels apart
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + 0.06)
    for y, p in ends:
        ax.text(10.25, y, LABEL[p].split(" ")[0], color=COL[p], va="center", fontsize=7)
    ax.set_title(title, loc="left")
    ax.set_xlim(0, 11.6)
    ax.set_xticks(range(0, 11, 2))
    ax.set_xlabel("Number of pokes")
    prior(ax, label=False)
    style(ax)
axes[0].set_ylabel("Belief on the true shape")
axes[0].set_ylim(0.1, 0.8)
fig.subplots_adjust(wspace=0.08)
save(fig, "F4_belief_vs_pokes")


########################################################################################################################
#                                     F5: Sampling Floor Against the Shape Effect                                      #
# ==================================================================================================================== #
#                     Median over the 40 pokes, one build and four builds averaged, on every level                     #
########################################################################################################################
def gap_summary(folder):
    g = json.load(open(f"{M}/{folder}/gap_check.json"))
    P = [v for k, v in g.items() if k != "rest"]
    return st.median(v["floor"] for v in P), st.median(min(v["shape"].values()) for v in P)


fig, ax = plt.subplots(figsize=(COLUMN, 1.9))
for x, (r, n) in enumerate(LEVELS):
    f1, _ = gap_summary(r)
    f4, s4 = gap_summary(f"{r}_avg4")
    ax.annotate("", (x - 0.12, f4 + 0.08), (x - 0.12, f1 - 0.08), arrowprops=dict(arrowstyle="-|>", color=GREY, lw=0.7,
                                                                                   mutation_scale=6))
    ax.plot(x - 0.12, f1, "o", ms=4.5, mfc="white", mec=INK, mew=1)
    ax.plot(x - 0.12, f4, "o", ms=4.5, color=INK)
    ax.plot(x + 0.12, s4, "D", ms=4, color=TERRA)
ax.set_xticks(range(len(LEVELS)), [n for _, n in LEVELS])
ax.set_xlim(-0.5, len(LEVELS) - 0.5)
ax.set_ylim(0, 5)
ax.set_ylabel("Distance in the view (mm)")
style(ax)
ax.legend([plt.Line2D([], [], ls="", marker="o", ms=4.5, mfc="white", mec=INK, mew=1),
           plt.Line2D([], [], ls="", marker="o", ms=4.5, color=INK),
           plt.Line2D([], [], ls="", marker="D", ms=4, color=TERRA)],
          ["Floor, one build", "Floor, four builds", "Shape effect"], loc="lower center", ncol=3, frameon=False,
          bbox_to_anchor=(0.5, 1.0), handletextpad=0.2, columnspacing=1.0)
save(fig, "F5_noise_vs_arm")


########################################################################################################################
#                                          F6: Where the True Shape Fits Best                                          #
# ==================================================================================================================== #
#                                      Lifts against pushes, four builds averaged                                      #
########################################################################################################################
fig, ax = plt.subplots(figsize=(COLUMN, 1.9))
for x, (r, n) in enumerate(LEVELS):
    g = json.load(open(f"{M}/{r}_avg4/gap_check.json"))
    P = {k: v for k, v in g.items() if k != "rest"}
    for k, kind in enumerate(["lift", "push"]):
        sel = [v for p, v in P.items() if p.endswith("lift") == (kind == "lift")]
        wins = sum(v["winner"] == "true" for v in sel)
        xx = x + (k - 0.5) * 0.32
        ax.bar(xx, wins / len(sel), width=0.3, zorder=3, lw=0.8, color=TERRA if kind == "lift" else "white",
               edgecolor=TERRA if kind == "lift" else INK)
        ax.text(xx, wins / len(sel) + 0.01, f"{wins}/{len(sel)}", ha="center", va="bottom", fontsize=6)
ax.set_xticks(range(len(LEVELS)), [n for _, n in LEVELS])
ax.set_xlim(-0.5, len(LEVELS) - 0.5)
ax.set_ylim(0, 0.62)
ax.set_ylabel("Fraction of pokes on which\nthe true shape fits best")
prior(ax, label=False)
style(ax)
ax.legend([plt.Rectangle((0, 0), 1, 1, color=TERRA), plt.Rectangle((0, 0), 1, 1, fc="white", ec=INK, lw=0.8)],
          ["Lifts", "Pushes"], loc="upper right", frameon=False, ncol=2)
save(fig, "F6_lifts_vs_pushes")


########################################################################################################################
#                                                 Shared by F7 and F8                                                  #
# ==================================================================================================================== #
#                L0 with four builds averaged: its builds, its loop cache, and helpers for depth images                #
########################################################################################################################
from matplotlib.collections import PolyCollection
import trimesh
from ancora.menu import Averaged

BUILDS = [f"{M}/{ln.strip()}" for ln in open(f"{M}/ctrl_L0_avg4/builds.txt") if ln.strip()]
CACHE = np.load(f"{M}/ctrl_L0_avg4/loop_cache.npz")
POKES = [str(p) for p in CACHE["pokes"]]
TWINS = [str(n) for n in CACHE["twin_names"]]
L0 = Averaged(BUILDS)
DIFF = LinearSegmentedColormap.from_list("diff", ["#FFFFFF", "#E8C77A", TERRA, "#5A1A0E"])


def crop(*masks, pad=6):
    v, u = np.where(np.any(masks, axis=0))
    return max(v.min() - pad, 0), v.max() + pad, max(u.min() - pad, 0), u.max() + pad


def depth_panel(ax, d, lo, hi, box):
    cm = plt.get_cmap("gray").copy()
    cm.set_bad("white")
    ax.imshow(np.ma.masked_where(d <= 0, d), cmap=cm, vmin=lo, vmax=hi + 0.6 * (hi - lo), interpolation="nearest")
    ax.set_xlim(box[2], box[3])
    ax.set_ylim(box[1], box[0])
    bare(ax)


########################################################################################################################
#                                             F7: One Push, Pixel by Pixel                                             #
# ==================================================================================================================== #
#               A picked example: the push where the true twin beats the closest wrong twin by the most                #
########################################################################################################################
k = "3"                                                         # the stiffness index of the oracle on L0 (on the grid)
err = CACHE["err"]
true_i = TWINS.index(f"true/{k}")
wrong = [TWINS.index(f"{n}/{k}") for n in NAMES if n != "true"]
push = [j for j, p in enumerate(POKES) if "push" in p]
j = max(push, key=lambda j: err[j, wrong].min() - err[j, true_i])   # a picked example: the largest margin
w_i = wrong[int(np.argmin(err[j, wrong]))]
img, tru = L0.load(L0.ids[j])
names_all = list(L0.names)
real_d = tru[0, -1].numpy()
twin_d = [(TWINS[i], img[names_all.index(TWINS[i]), -1].numpy()) for i in (true_i, w_i)]


def diff_mm(a, b, cap=10.0):
    both, one = (a > 0) & (b > 0), (a > 0) ^ (b > 0)
    d = np.where(both, np.abs(a - b) * 1000, 0.0)
    d[one] = cap
    return np.ma.masked_where(~(both | one), np.minimum(d, cap))


box = crop(real_d > 0, *[d > 0 for _, d in twin_d])
lo, hi = np.percentile(real_d[real_d > 0], [2, 98])
fig, axes = plt.subplots(1, 3, figsize=(PAGE, 2.0), gridspec_kw=dict(wspace=0.04))
depth_panel(axes[0], real_d, lo, hi, box)
axes[0].set_title(f"(a) Oracle after {POKES[j]}", loc="left")
for ax, (n, d), tag in zip(axes[1:], twin_d, "bc"):
    im = ax.imshow(diff_mm(d, real_d), cmap=DIFF, vmin=0, vmax=10, interpolation="nearest")
    ax.set_xlim(box[2], box[3])
    ax.set_ylim(box[1], box[0])
    bare(ax)
    ax.set_title(f"({tag}) {n.split('/')[0]} twin: {err[j, TWINS.index(n)]:.1f} mm", loc="left")
cb = fig.colorbar(im, ax=axes[1:], fraction=0.025, pad=0.01)
cb.set_label("Depth difference (mm)", fontsize=7)
cb.ax.tick_params(labelsize=6.5, length=2)
cb.outline.set_linewidth(0.5)
save(fig, "F7_one_push")
print(f"F7: {POKES[j]}; true {err[j, true_i]:.2f} mm, closest wrong {TWINS[w_i]} {err[j, w_i]:.2f} mm")


########################################################################################################################
#                                                F8: A Lift and a Push                                                 #
# ==================================================================================================================== #
#                       What a lift and a push do to the object, against its silhouette at rest                        #
########################################################################################################################
o = np.load(f"{H}/oracle.npz")
rest = cam.depth(o["start"][:int(o["n_surface"])]).cpu().numpy()
rows = [("g4_lift", "Lift"), ("g1_push+x", "Push")]
frames = {p: L0.load(L0.ids[POKES.index(p)])[1][0].numpy() for p, _ in rows}     # oracle, 3 frames
box = crop(rest > 0, *[f > 0 for F in frames.values() for f in F])
lo, hi = np.percentile(rest[rest > 0], [2, 98])
fig, axes = plt.subplots(2, 2, figsize=(COLUMN, 1.9), gridspec_kw=dict(wspace=0.03, hspace=0.1))
cols = ["End of motion", "End of hold"]                         # frames 1 and 2 of the three compared
for r, (p, label) in enumerate(rows):
    for c, d in enumerate(frames[p][1:]):
        ax = axes[r, c]
        depth_panel(ax, d, lo, hi, box)
        ax.contour(rest > 0, levels=[0.5], colors=[TERRA], linewidths=0.5)
        if r == 0:
            ax.set_title(cols[c])
    axes[r, 0].text(-0.04, 0.5, label, transform=axes[r, 0].transAxes, rotation=90, ha="right", va="center",
                    fontsize=7.5)
save(fig, "F8_lift_vs_push")


########################################################################################################################
#                                      F9: Slice3D With and Without the Occluder                                       #
# ==================================================================================================================== #
#                    Two samples per input, rendered from the input camera. Reads ~/slice3d/results                    #
########################################################################################################################
S = os.path.expanduser("~/slice3d/results")
INPUTS = f"{ROOT}/outputs/slice3d_input"


def render(ax, path, light=np.array([0.3, 0.5, 1.0])):
    """Flat-shaded orthographic view of a mesh from the input camera (x right, y up), painter's algorithm."""
    m = trimesh.load(path, force="mesh")
    v, f = m.vertices, m.faces
    n = m.face_normals
    order = np.argsort(v[f][:, :, 2].mean(1))                  # far faces first
    shade = np.clip(n[order] @ (light / np.linalg.norm(light)), 0, 1) * 0.75 + 0.2
    ax.add_collection(PolyCollection(v[f[order]][:, :, :2], facecolors=plt.cm.gray(shade), edgecolors="none"))
    ax.set_xlim(-0.5, 0.5)
    ax.set_ylim(-0.25, 0.25)
    ax.set_aspect("equal")
    bare(ax)


fig, axes = plt.subplots(2, 3, figsize=(COLUMN, 1.65), gridspec_kw=dict(wspace=0.03, hspace=0.3))
for r, (inp, res, label) in enumerate([("sloth_cam1", "sloth_cam1", "Input with occluder"),
                                       ("sloth_cam1_noscreen", "sloth_noscreen", "Input without occluder")]):
    im = plt.imread(f"{INPUTS}/{inp}.png")
    axes[r, 0].imshow(im[110:390, 0:512])
    bare(axes[r, 0])
    axes[r, 0].set_title(label, fontsize=7)
    for c, seed in enumerate([1, 2]):
        render(axes[r, c + 1], f"{S}/{res}/seed_{seed}/mesh.obj")
        axes[r, c + 1].set_title(f"Sample {c + 1}", fontsize=7)
save(fig, "F9_slice3d")
