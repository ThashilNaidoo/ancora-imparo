"""The GPU half of the app: roll out one poke for the real object and the five shapes, every frame kept.

The stored results keep only 3 frames per poke (enough for scoring, too few to watch), so a poke you
want to watch is simulated again here, with the same code as scripts/rollout_menu.py:
  1. each shape's twin, at the stiffness the loop has refitted for it, is built and settled into the
     pose the camera saw (twins.unload); settled twins are saved in outputs/app/twins/ and reused
  2. the real object is loaded already settled (oracle.npz)
  3. the hand grabs the same 30 points and moves the same 8 cm as in the stored menu
It shows the first build of the hypotheses (the loop's numbers average four builds).

Runs as its own process, started by the server the first time you press "watch". It reads one JSON
request per line on stdin and answers with one JSON line, so the ~10 s start-up is paid once.
"""
import json
import os
import sys
import time

import numpy as np


########################################################################################################################
#                                                      GPU Worker                                                      #
# ==================================================================================================================== #
#                  Reads one JSON request per line on stdin and answers with one JSON line on stdout                   #
#            Warp prints to stdout too, so the real stdout is kept for answers and the rest goes to stderr             #
########################################################################################################################
def main():
    # Warp prints its banner on stdout: keep the real stdout for our answers, send the rest to stderr.
    reply = os.fdopen(os.dup(1), "w")
    os.dup2(2, 1)

    from .. import oracle as oc
    from .. import twins as tw
    from ..data import ROOT
    from ..hypotheses import NAMES
    from ..pokes import DIRECTIONS, Poke
    from . import store

    ####################################################################################################################
    #                                                  Settled Twins                                                   #
    # ================================================================================================================ #
    #                Each shape at the stiffness the loop refitted for it, settled with the inverse sag                #
    #                             Settled twins are saved in outputs/app/twins/ and reused                             #
    ####################################################################################################################
    def twin_bodies(hyp, stiff):
        """The five settled twins, shape i at stiffness index stiff[i]. Builds and saves any not yet cached."""
        folder = f"{store.APP}/twins/{hyp}"
        os.makedirs(folder, exist_ok=True)
        bodies, todo = [], []
        for name, k in zip(NAMES, stiff):
            f = f"{folder}/{name}_k{k}.npz"
            z = np.load(f"{ROOT}/outputs/hypotheses/{hyp}/{name}.npz")
            if os.path.exists(f):
                d = np.load(f)
                b = tw.Body(d["points"], int(d["n_surface"]), d["springs"], d["rest"], d["spring_Y"], tw.DEFAULT)
                b.start = d["start"]
            else:
                b = tw.hypothesis_body(z["surface"], z["interior"], float(tw.STIFFNESS[k]))
                todo.append((b, f))
            b.limb = z["limb"]
            bodies.append(b)
        if todo:
            tw.unload([b for b, _ in todo])
            for b, f in todo:
                np.savez(f, points=b.points, n_surface=b.n_surface, springs=b.springs, rest=b.rest,
                         spring_Y=b.spring_Y, start=b.start)
        return bodies

    ####################################################################################################################
    #                                                    Live Poke                                                     #
    # ================================================================================================================ #
    #                    The same hand, path and speed as rollout_menu.py, but every frame is kept                     #
    #                Points are stored in 0.1 mm steps, written under a temporary name and then renamed                #
    ####################################################################################################################
    def simulate(rid, poke, stiff):
        r = store.run(rid)
        key = store.sim_key(r["hyp"], poke, stiff)
        path = store.sim_path(key)
        if os.path.exists(path):
            return key
        t0 = time.time()
        s = store.setup_of(r)
        name = str(s["pokes"][poke])
        dist = float(s["distance"])
        move = round(30 * dist / 0.08)                                  # as rollout_menu.py: 8 cm/s
        ramp = np.r_[np.linspace(0, 1, move + 1), np.ones(15)][:, None, None]
        hand = s["hands"][poke]
        pk = Poke(name, hand, (hand[None] + ramp * dist * np.array(DIRECTIONS[name.split("_", 1)[1]])).astype(np.float32))
        orc = oc.load(f"{ROOT}/outputs/hypotheses/{r['hyp']}/oracle.npz")
        bodies = twin_bodies(r["hyp"], stiff)
        real = tw.poke([orc], pk)[0][0]
        preds = tw.poke(bodies, pk)[0]
        enc = lambda a: np.rint(np.asarray(a) * 1e4).astype(np.int16)      # 0.1 mm steps
        arrays = dict(oracle=enc(real[:, :orc.n_surface]), hand=enc(pk.traj), stiff=np.array(stiff),
                      poke=name, seconds=time.time() - t0)
        for n, b, p in zip(NAMES, bodies, preds):
            arrays[n] = enc(p[:, :b.n_surface])
            arrays[f"{n}_limb"] = b.limb
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path + ".tmp", "wb") as f:
            np.savez(f, **arrays)
        os.replace(path + ".tmp", path)
        return key

    for line in sys.stdin:
        try:
            q = json.loads(line)
            out = dict(ok=True, key=simulate(q["run"], int(q["poke"]), [int(k) for k in q["stiff"]]))
        except Exception as e:                       # report, keep serving
            import traceback
            traceback.print_exc()
            out = dict(ok=False, error=f"{type(e).__name__}: {e}")
        reply.write(json.dumps(out) + "\n")
        reply.flush()


if __name__ == "__main__":
    main()
