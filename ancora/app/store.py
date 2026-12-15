"""Everything the app shows, read from results already on disk. Plain numpy; never touches the GPU.

A "run" is one set of loop results: outputs/menu/MENU/loop.json (or loop_true_again3.json for the easy control).
  MENU            one build of the hypotheses, rolled out by rollout_menu.py
  MENU_avg4       four builds averaged (builds.txt names them)
  HYP             outputs/hypotheses/HYP: the five shapes, true_again, and the real object (oracle.npz)
Runs are found by looking at the disk, so a run made from the Run tab appears without any registration.

Points are sent to the browser as whole numbers of 0.1 mm (metres x 10,000) to keep the pages small.
"""
import base64
import csv
import glob
import json
import os
import statistics as st
from functools import lru_cache

import numpy as np

from ..data import ROOT, load_case
from ..hypotheses import NAMES, SLOTH_LIMB
from ..loop import POLICIES, shape_mass, update
from ..score import all_twins

APP = f"{ROOT}/outputs/app"
HYP = f"{ROOT}/outputs/hypotheses"
MENU = f"{ROOT}/outputs/menu"
WORKSPACE = f"{ROOT}/workspace"
FIGURES = os.path.join(ROOT, "figures", "paper")   # the report figures
CASE, CAM, ROI = "double_stretch_sloth", 1, (150, 0, 800, 480)   # as in ancora/menu.py


########################################################################################################################
#                                                 Names in the Report                                                  #
# ==================================================================================================================== #
#                The hypothesis folders of the report's experiments and the names the report gives them                #
########################################################################################################################
LEVELS = {"ctrl_L0": "L0", "ctrl_L1": "L1", "ctrl_s0": "L2", "ctrl_s0.35": "L3", "ctrl_s0.7": "L4",
          "sloth_partial": "Hard case"}
KINDS = ("control", "one", "avg")


########################################################################################################################
#                                                       Helpers                                                        #
# ==================================================================================================================== #
#                                       Points in 0.1 mm steps, arrays as base64                                       #
########################################################################################################################
def mm10(p):
    return np.rint(np.asarray(p, float) * 1e4).astype(np.int32).ravel().tolist()


def b64(a):
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()


########################################################################################################################
#                                              Settings of a Real Object                                               #
# ==================================================================================================================== #
#                      sigma, shifted settings and on-grid stiffness of a saved controlled oracle                      #
#                L2-L4 were saved before the shift and y0 options existed: they used the defaults then                 #
########################################################################################################################
def oracle_settings(o):
    from .jobs import GRID_Y
    shifted = bool(o["shift"]) if "shift" in o.files else True                       # default then: shifted
    on_grid = bool(np.isclose(float(o["y0"]), GRID_Y)) if "y0" in o.files else False  # default then: off the grid
    return float(o["sigma"]), shifted, on_grid


########################################################################################################################
#                                                     Runs on Disk                                                     #
# ==================================================================================================================== #
#                             Every loop result in outputs/menu, labelled as in the report                             #
#                                Ladder order first, then any other experiment by name                                 #
########################################################################################################################
def _builds_file(menu):
    return f"{MENU}/{menu}/builds.txt"


def builds_of(menu):
    """Menu folders of the builds behind a menu (the first is the one shown in 3-D)."""
    if os.path.exists(_builds_file(menu)):
        return [ln.strip() for ln in open(_builds_file(menu)) if ln.strip()]
    return [menu]


@lru_cache(maxsize=256)
def hyp_of(menu):
    """The hypothesis folder a menu was rolled out from (sloth_v2, the first menu, did not store it)."""
    z = np.load(f"{MENU}/{builds_of(menu)[0]}/setup.npz")
    return str(z["hyp"]) if "hyp" in z.files else "sloth_partial"


def runs():
    out = []
    for f in glob.glob(f"{MENU}/*/loop*.json"):
        menu, file = f.split("/")[-2:]
        suffix = file[len("loop"):-len(".json")]                 # "" or "_true_again3"
        if not os.path.exists(f"{MENU}/{menu}/loop_cache{suffix}.npz"):
            continue
        hyp, nb = hyp_of(menu), len(builds_of(menu))
        level = LEVELS.get(hyp, hyp)
        if suffix:
            kind, label = "control", f"{'L−1' if hyp == 'ctrl_L0' else level} · easy control"
        else:
            kind = "avg" if nb > 1 else "one"
            label = f"{level} · {nb} builds averaged" if nb > 1 else f"{level} · one build"
        out.append(dict(id=menu + suffix, label=label, level=level, hyp=hyp, menu=menu, cache=f"loop_cache{suffix}",
                        loop=f"loop{suffix}", builds=nb, kind=kind,
                        live=os.path.exists(f"{HYP}/{hyp}/oracle.npz")))
    order = list(LEVELS)
    out.sort(key=lambda r: (order.index(r["hyp"]) if r["hyp"] in order else len(order), r["hyp"],
                            KINDS.index(r["kind"])))
    return out


def run(rid):
    for r in runs():
        if r["id"] == rid:
            return r
    raise KeyError(f"no run called {rid!r}")


@lru_cache(maxsize=16)
def _setup(menu):
    z = np.load(f"{MENU}/{menu}/setup.npz")
    keep = ("screen", "stiffness", "pokes", "hands", "frames", "oracle_start", "oracle_n_surface")
    # sloth_v2, the first menu, did not store the push distance: it used rollout_menu.py's default, 8 cm
    return {**{k: z[k] for k in keep}, "distance": z["distance"] if "distance" in z.files else 0.08}


@lru_cache(maxsize=16)
def _cache(menu, name):
    z = np.load(f"{MENU}/{menu}/{name}.npz")
    return dict(pair=z["pair"], obs=z["obs"], tau=float(z["tau"]), shape=z["shape"], stiff=z["stiff"],
                names=[str(n) for n in z["shape_names"]], twin_names=[str(n) for n in z["twin_names"]],
                fixed_rank=z["fixed_rank"], err_mean=z["err"].mean(0), pokes=[str(p) for p in z["pokes"]])


@lru_cache(maxsize=1)
def _camera():
    c = load_case(CASE)
    return c.K[CAM], c.w2c(CAM), c.wh, c.c2w[CAM][:3, 3]


def setup_of(r):
    return _setup(builds_of(r["menu"])[0])


def _oracle_points(r):
    s = setup_of(r)
    return s["oracle_start"][:int(s["oracle_n_surface"])]


########################################################################################################################
#                                                       Inspect                                                        #
# ==================================================================================================================== #
#                  The real object, the five shapes, the screen, the camera and the pokes of one run                   #
#                                       and the one depth image the method gets                                        #
########################################################################################################################
def scene(rid):
    r = run(rid)
    s = setup_of(r)
    pts = _oracle_points(r)
    hidden = SLOTH_LIMB.mask(pts) & (SLOTH_LIMB.coords(pts)[0] > SLOTH_LIMB.s0)
    shapes = []
    for name in NAMES:
        z = np.load(f"{HYP}/{r['hyp']}/{name}.npz")
        shapes.append(dict(name=name, points=mm10(z["surface"]), limb=np.flatnonzero(z["limb"]).tolist()))
    real = dict(points=mm10(pts), hidden=np.flatnonzero(hidden).tolist(), trained=True)
    f = f"{HYP}/{r['hyp']}/oracle.npz"
    if os.path.exists(f):                          # a controlled oracle; otherwise PhysTwin's trained twin
        o = np.load(f)
        sigma, shifted, on_grid = oracle_settings(o)
        real.update(trained=False, sigma=sigma, shifted=shifted, on_grid=on_grid,
                    cfg={str(k): float(v) for k, v in zip(o["cfg_keys"], o["cfg_values"])},
                    stiffness=[float(np.percentile(o["spring_Y"], q)) for q in (5, 50, 95)])
    tau = _cache(r["menu"], r["cache"])["tau"]
    pokes = [dict(name=str(p), hand=mm10(h)) for p, h in zip(s["pokes"], s["hands"])]
    return dict(run=r, shapes=shapes, pokes=pokes, distance=float(s["distance"]), tau=tau,
                stiffness=[float(x) for x in s["stiffness"]], screen=mm10(s["screen"]), camera=mm10(_camera()[3]),
                oracle=real, builds=builds_of(r["menu"]))


def depth(rid):
    """The camera's depth image of the real object at rest: with and without the screen, and with the sensor
    noise the method sees (2 mm, 5% missing pixels; the same ASSUMED values as views.add_noise)."""
    from ..camera import observe

    K, w2c, wh, _ = _camera()
    r = run(rid)
    pts = _oracle_points(r)
    screen = setup_of(r)["screen"]
    seen, _, blocked = observe(pts, K, w2c, wh, occluder=screen, radius=0.004)
    full, _, _ = observe(pts, K, w2c, wh, radius=0.004)
    rng = np.random.default_rng(2024)
    keep = rng.random(seen.shape) >= 0.05
    noisy = np.where((seen > 0) & keep, seen + rng.normal(0, 0.002, seen.shape), 0.0)
    u0, v0, u1, v1 = ROI
    crop = lambda a: a[v0:v1, u0:u1]
    enc = lambda a: b64(np.rint(crop(a) * 1e4).astype(np.uint16))
    return dict(w=u1 - u0, h=v1 - v0, clean=enc(seen), noisy=enc(noisy), unscreened=enc(full),
                blocked=b64(crop(blocked).astype(np.uint8)))


########################################################################################################################
#                                                        Replay                                                        #
# ==================================================================================================================== #
#               One episode of the loop, step by step: same rules and random numbers as ancora.loop.run                #
#                     It also keeps the belief on every shape and each shape's refitted stiffness                      #
########################################################################################################################
def replay(rid, policy, seed, steps=10):
    c = _cache(run(rid)["menu"], run(rid)["cache"])
    T, J = c["pair"].shape[1], c["pair"].shape[0]
    rng = np.random.default_rng(10_000 + seed)
    w, free = np.ones(T) / T, list(range(J))
    ctx = {**c, "seed": seed}
    out = []
    for k in range(steps + 1):
        mass = shape_mass(w, c["shape"], c["names"])
        refit = []
        for name in c["names"]:
            idx = np.where((c["shape"] == name) & (w > 0))[0]
            refit.append(int(c["stiff"][idx[np.argmax(w[idx])]]) if len(idx) else None)
        best = int(w.argmax())
        step = dict(k=k, mass=mass.tolist(), p_true=float(mass[0]), alive=int((w > 0).sum()), refit=refit,
                    best_twin=c["twin_names"][best], twin_err=float(c["err_mean"][best]))
        out.append(step)
        if k == steps:
            break
        j = POLICIES[policy](free, w, rng, ctx)
        step["next"] = dict(index=j, name=c["pokes"][j], disagreement=all_twins(c["pair"][j], w))
        free.remove(j)
        w = update(w, c["obs"][seed, j], c["tau"])
    return dict(policy=policy, seed=seed, steps=out, tau=c["tau"], seeds=int(c["obs"].shape[0]),
                chance=1 / len(c["names"]), names=c["names"])


########################################################################################################################
#                                                       Results                                                        #
# ==================================================================================================================== #
#                                 The numbers behind the report, for every run on disk                                 #
#                             loop.json from run_loop.py, gap_check.json from gap_check.py                             #
########################################################################################################################
def gap_summary(menu):
    """Identifiability: on how many pokes the true shape fits the real object best, lifts and pushes apart,
    and the medians over the pokes of the sampling floor, the shape effect and the model gap (mm)."""
    f = f"{MENU}/{menu}/gap_check.json"
    if not os.path.exists(f):
        return None
    P = {k: v for k, v in json.load(open(f)).items() if k != "rest"}
    wins = lambda sel: [sum(v["winner"] == "true" for v in sel), len(sel)]
    return dict(true_best=wins(list(P.values())),
                lifts=wins([v for k, v in P.items() if k.endswith("lift")]),
                pushes=wins([v for k, v in P.items() if not k.endswith("lift")]),
                floor=st.median(v["floor"] for v in P.values()),
                shape=st.median(min(v["shape"].values()) for v in P.values()),
                gap=st.median(v["gap"] for v in P.values()))


def results():
    out = []
    for r in runs():
        d = json.load(open(f"{MENU}/{r['menu']}/{r['loop']}.json"))
        keep = ("p_true", "map_true", "twin_err", "first_pokes")
        out.append(dict(run=r, seeds=d["seeds"], steps=d["steps"], reference=d["reference"],
                        policies={p: {k: v[k] for k in keep} for p, v in d["policies"].items()},
                        chosen_minus_random=d["chosen_minus_random"],
                        gap=None if r["kind"] == "control" else gap_summary(r["menu"])))
    return out


def baselines():
    """PhysTwin's metrics from workspace/{authors,baseline,retrain}/results (mm): the authors' stored
    predictions, our re-run of their inference, and our retrained twin."""
    out = []
    for name in ("authors", "baseline", "retrain"):
        D = f"{WORKSPACE}/{name}/results"
        rows = {}
        for file, cols in (("final_results.csv", ("Train Chamfer Error", "Test Chamfer Error")),
                           ("final_track.csv", ("Train Track Error", "Test Track Error"))):
            if os.path.exists(f"{D}/{file}"):
                for row in csv.DictReader(open(f"{D}/{file}")):
                    rows.setdefault(row["Case Name"], {}).update({c: 1e3 * float(row[c]) for c in cols})
        out += [dict(set=name, case=case, **v) for case, v in sorted(rows.items())]
    return out


def figures():
    return sorted(os.path.basename(f) for f in glob.glob(f"{FIGURES}/*.png"))


def jobs():
    """Past job logs, newest first."""
    fs = sorted(glob.glob(f"{APP}/jobs/*.log"), key=os.path.getmtime, reverse=True)
    return [dict(name=os.path.basename(f), time=os.path.getmtime(f)) for f in fs]


def log(name, tail=400):
    f = os.path.realpath(f"{APP}/jobs/{name}")
    if not f.startswith(os.path.realpath(f"{APP}/jobs") + os.sep) or not os.path.isfile(f):
        raise KeyError(f"no log called {name!r}")
    return open(f, errors="replace").read().splitlines()[-tail:]


########################################################################################################################
#                                                      Live Pokes                                                      #
# ==================================================================================================================== #
#                            Finished simulations of one poke, stored in outputs/app/sims/                             #
#                         Keyed by the hypothesis folder, the poke and each shape's stiffness                          #
########################################################################################################################
def sim_key(hyp, poke, stiff):
    return f"{hyp}_p{int(poke):02d}_k{''.join(str(int(k)) for k in stiff)}"


def sim_path(key):
    return f"{APP}/sims/{key}.npz"


def sim_data(key):
    """A finished live poke, ready for the page: frames of the real object and of each shape's twin."""
    z = np.load(sim_path(key))
    bodies = [dict(name="real", n=int(z["oracle"].shape[1]), frames=b64(z["oracle"]))]
    for name in NAMES:
        bodies.append(dict(name=name, n=int(z[name].shape[1]), frames=b64(z[name]),
                           limb=np.flatnonzero(z[f"{name}_limb"]).tolist()))
    return dict(key=key, frames=int(z["oracle"].shape[0]), bodies=bodies, hand=b64(z["hand"]),
                stiff=z["stiff"].tolist(), poke=str(z["poke"]), seconds=float(z["seconds"]))
