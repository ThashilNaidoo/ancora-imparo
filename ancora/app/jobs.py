"""Background work for the app, with ONE user of the GPU at a time.

  Worker    the long-lived GPU process (worker.py) that rolls out a poke you want to watch
  Sims      live pokes in flight, so the page can ask "is it ready?" instead of waiting on one request
  Pipeline  one job at a time: an experiment (the project's scripts, in order) or one of the other jobs

The GPU rule: a job stops the worker first, and no poke is simulated while a job runs.
(The project's note: two GPU jobs at once starve each other of memory.)
A step whose result is already on disk is skipped, so results are never overwritten and a stopped job resumes.
"""
import os
import re
import signal
import subprocess
import sys
import threading
import time
import json

import numpy as np

from ..data import ROOT
from . import store


########################################################################################################################
#                                         Settings of the Report's Experiments                                         #
# ==================================================================================================================== #
#               GRID_Y: the grid stiffness L0 gives the oracle. EXTRA_SEEDS: the seeds of builds 2 to 4                #
#              PRESETS: each experiment in the report, as it was made (README, "Reproducing the results")              #
########################################################################################################################
GRID_Y = float(np.geomspace(3e3, 1e5, 5)[3])   # = twins.STIFFNESS[3], the stiffness L0 gives the real object
EXTRA_SEEDS = (15, 25, 35)                     # the seeds of the ladder's builds 2-4 (folders *_b15, _b25, _b35)
CONTROLLED = dict(oracle="controlled", builds=4, control=False, menu=None)
PRESETS = {
    "L0": dict(CONTROLLED, name="ctrl_L0", sigma=0.0, offgrid=False, shifted=False, control=True),
    "L1": dict(CONTROLLED, name="ctrl_L1", sigma=0.0, offgrid=True, shifted=False),
    "L2": dict(CONTROLLED, name="ctrl_s0", sigma=0.0, offgrid=True, shifted=True),
    "L3": dict(CONTROLLED, name="ctrl_s0.35", sigma=0.35, offgrid=True, shifted=True),
    "L4": dict(CONTROLLED, name="ctrl_s0.7", sigma=0.7, offgrid=True, shifted=True),
    "Hard case": dict(name="sloth_partial", oracle="trained", sigma=0.0, offgrid=True, shifted=False, builds=1,
                      control=False, menu="sloth_v2"),
}


########################################################################################################################
#                                                      Other Jobs                                                      #
# ==================================================================================================================== #
#                                  Everything else the report needs, one script each                                   #
########################################################################################################################
def tools():
    py = sys.executable
    return {
        "baseline": ("PhysTwin baseline: inference and the authors' metrics, 7 cases", [["bash", "scripts/run_baseline.sh"]]),
        "retrain": ("Retrain PhysTwin's twin of the sloth", [["bash", "scripts/retrain_case.sh", "double_stretch_sloth"]]),
        "repeat": ("Run-to-run spread of PhysTwin's twins", [[py, "scripts/repeatability.py"]]),
        "slice3d": ("Slice3D input images, with and without the occluder",
                    [[py, "scripts/make_slice3d_input.py"], [py, "scripts/make_slice3d_input.py", "--no-screen"]]),
        "figures": ("Report figures", [[py, "scripts/make_figures_paper.py"]]),
    }


########################################################################################################################
#                                                  GPU Worker Process                                                  #
# ==================================================================================================================== #
#                Starts worker.py on first use and keeps it running, so its ~10 s start-up is paid once                #
#                 One request at a time. If the worker has stopped, the next request starts a new one                  #
########################################################################################################################
class Worker:
    def __init__(self):
        self.proc, self.lock = None, threading.Lock()

    def request(self, msg):
        with self.lock:
            if self.proc is None or self.proc.poll() is not None:
                os.makedirs(store.APP, exist_ok=True)
                log = open(f"{store.APP}/worker.log", "a")
                self.proc = subprocess.Popen([sys.executable, "-m", "ancora.app.worker"], cwd=ROOT, text=True,
                                             stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log)
            self.proc.stdin.write(json.dumps(msg) + "\n")
            self.proc.stdin.flush()
            line = self.proc.stdout.readline()
            if not line:
                self.proc = None
                return dict(ok=False, error=f"the GPU worker stopped; see {store.APP}/worker.log")
            return json.loads(line)

    def stop(self):
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            self.proc.wait(timeout=20)
        self.proc = None


########################################################################################################################
#                                                      Live Pokes                                                      #
# ==================================================================================================================== #
#              Tracks the pokes being simulated, so the page asks whether one is ready instead of waiting              #
#                                      Refuses to start while a job uses the GPU                                       #
########################################################################################################################
class Sims:
    def __init__(self, worker, pipeline):
        self.worker, self.pipeline, self.state = worker, pipeline, {}

    def busy(self):
        return any(s["state"] == "running" for s in self.state.values())

    def start(self, rid, poke, stiff):
        r = store.run(rid)
        if not r["live"]:
            raise RuntimeError("live pokes need a controlled real object (oracle.npz); this run has none")
        key = store.sim_key(r["hyp"], poke, stiff)
        if os.path.exists(store.sim_path(key)):
            return dict(key=key, state="done")
        if key in self.state and self.state[key]["state"] == "running":
            return dict(key=key, **self.state[key])
        if self.pipeline.running():
            raise RuntimeError("a job is using the GPU; watch pokes once it has finished")
        self.state[key] = dict(state="running", started=time.time())

        def go():
            out = self.worker.request(dict(run=rid, poke=poke, stiff=stiff))
            self.state[key] = dict(state="done") if out.get("ok") else dict(state="failed", error=out.get("error"))
        threading.Thread(target=go, daemon=True).start()
        return dict(key=key, **self.state[key])

    def status(self, key):
        if os.path.exists(store.sim_path(key)):
            return dict(key=key, state="done")
        return dict(key=key, **self.state.get(key, dict(state="unknown")))


########################################################################################################################
#                                                   Experiment Steps                                                   #
# ==================================================================================================================== #
#                       The commands that make one experiment, exactly as the report's were made                       #
#                       Each step names the file it writes; a step whose file exists is skipped                        #
########################################################################################################################
def experiment_steps(name, oracle, sigma, offgrid, shifted, builds, control, menu=None):
    py, H, M = sys.executable, store.HYP, store.MENU
    menu = menu or name                                   # build 1's rollouts (sloth_v2 for the hard case)
    first = [py, "scripts/make_hypotheses_partial.py", "--out", name]
    if oracle == "controlled":
        first += ["--sigma", f"{sigma:g}"] + ([] if offgrid else ["--y0", repr(GRID_Y)]) + ([] if shifted else ["--no-shift"])
    steps = [("Build the real object and the five hypotheses", first, f"{H}/{name}/hypotheses.png")]
    hyps, menus = [name], [menu]
    for seed in EXTRA_SEEDS[:builds - 1]:
        out = f"{name}_b{seed}"
        steps.append((f"Build the hypotheses again, seed {seed}",
                      [py, "scripts/make_hypotheses_partial.py", "--oracle-from", name, "--seed", str(seed), "--out", out],
                      f"{H}/{out}/hypotheses.png"))
        hyps.append(out)
        menus.append(out)
    for i, (h, m) in enumerate(zip(hyps, menus)):
        steps.append((f"Roll out the 40 pokes, build {i + 1} of {builds}",
                      [py, "scripts/rollout_menu.py", "--hyp", h, "--out", m], f"{M}/{m}/poke_39.npz"))
    targets = [("one build", menu, menu)]
    if builds > 1:
        targets.append((f"{builds} builds averaged", "+".join(menus), f"{menu}_avg{builds}"))
    for what, arg, d in targets:
        steps += [(f"Compare the twins with 200 noisy views, {what}", [py, "scripts/loop_cache.py", arg],
                   f"{M}/{d}/loop_cache.npz"),
                  (f"Run the policies, {what}", [py, "scripts/run_loop.py", d], f"{M}/{d}/loop.json"),
                  (f"Identifiability check, {what}", [py, "scripts/gap_check.py", arg], f"{M}/{d}/gap_check.json")]
    if control:
        steps += [("Easy control: observe another build of the true hypothesis",
                   [py, "scripts/loop_cache.py", menu, "--observe", "true_again/3"],
                   f"{M}/{menu}/loop_cache_true_again3.npz"),
                  ("Easy control: run the policies",
                   [py, "scripts/run_loop.py", menu, "--cache", "loop_cache_true_again3"],
                   f"{M}/{menu}/loop_true_again3.json")]
    return steps


def check_experiment(name, oracle, sigma, offgrid, shifted, builds, control, menu=None):
    """Refuses settings that cannot run, and an existing folder made with other settings."""
    if not re.fullmatch(r"[A-Za-z0-9_.]{2,32}", name):
        raise ValueError("name: 2-32 characters: letters, digits, _ and .")
    if oracle not in ("controlled", "trained") or builds not in (1, 4) or not 0 <= sigma <= 1.0:
        raise ValueError("builds must be 1 or 4 and the unevenness between 0 and 1")
    if control and (oracle != "controlled" or offgrid):
        raise ValueError("the easy control needs a controlled real object with its stiffness on the twins' grid")
    folder = f"{store.HYP}/{name}"
    if os.path.isdir(folder):
        f = f"{folder}/oracle.npz"
        if oracle == "trained" and os.path.exists(f) or oracle == "controlled" and not os.path.exists(f):
            raise ValueError(f"{name} exists with another kind of real object; choose another name")
        if oracle == "controlled":
            s, sh, on_grid = store.oracle_settings(np.load(f))
            if not (np.isclose(s, sigma) and sh == shifted and on_grid != offgrid):
                raise ValueError(f"{name} exists with other settings; choose another name")


def plan(**kw):
    return [dict(label=l, cmd=" ".join("python" if a == sys.executable else a for a in c), done=os.path.exists(o))
            for l, c, o in experiment_steps(**kw)]


########################################################################################################################
#                                                       Pipeline                                                       #
# ==================================================================================================================== #
#             Runs the steps of one job one after another in the background, logging to outputs/app/jobs/              #
#                  Stops the GPU worker first, skips steps whose result exists, and can be cancelled                   #
########################################################################################################################
class Pipeline:
    def __init__(self, worker):
        self.worker, self.job, self.proc = worker, None, None

    def running(self):
        return self.job is not None and self.job["state"] == "running"

    def experiment(self, kw, sims_busy):
        check_experiment(**kw)
        return self._launch(kw["name"], f"Experiment {kw['name']}", experiment_steps(**kw), sims_busy)

    def tool(self, key, sims_busy):
        title, cmds = tools()[key]
        return self._launch(key, title, [(title, c, None) for c in cmds], sims_busy)

    def _launch(self, ident, title, steps, sims_busy):
        if self.running():
            raise RuntimeError("a job is already running")
        if sims_busy:
            raise RuntimeError("a poke is being simulated; try again in a few seconds")
        self.worker.stop()                          # free the GPU
        os.makedirs(f"{store.APP}/jobs", exist_ok=True)
        py = sys.executable
        self.job = dict(id=ident, title=title, state="running", started=time.time(), finished=None, current=0,
                        error=None, log=f"{store.APP}/jobs/{time.strftime('%Y%m%d-%H%M%S')}_{ident}.log",
                        steps=[dict(label=l, cmd=" ".join("python" if a == py else a for a in c)) for l, c, _ in steps])
        threading.Thread(target=self._run, args=(steps,), daemon=True).start()
        return self.job

    def _run(self, steps):
        job = self.job
        with open(job["log"], "a") as log:
            log.write(f"{job['title']}\n")
            for i, (label, cmd, makes) in enumerate(steps):
                if job["state"] == "cancelled":
                    break
                job["current"] = i
                log.write(f"\n=== step {i + 1}/{len(steps)}: {label}\n$ {job['steps'][i]['cmd']}\n")
                log.flush()
                if makes and os.path.exists(makes):
                    log.write(f"skipped: {os.path.relpath(makes, ROOT)} exists\n")
                    continue
                self.proc = subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                                             env={**os.environ, "PYTHONUNBUFFERED": "1"})   # log lines appear live
                code = self.proc.wait()
                if job["state"] == "cancelled":
                    break
                if code != 0:
                    job.update(state="failed", error=f"step {i + 1} stopped with code {code}; see the log")
                    break
            else:
                job["state"] = "done"
        job["finished"] = time.time()
        self.proc = None

    def cancel(self):
        if self.running():
            self.job["state"] = "cancelled"
            if self.proc is not None:
                os.killpg(self.proc.pid, signal.SIGTERM)

    def status(self, tail=80):
        if self.job is None:
            return dict(state="idle")
        lines = []
        if os.path.exists(self.job["log"]):
            with open(self.job["log"], errors="replace") as f:
                lines = f.read().splitlines()[-tail:]
        end = self.job["finished"] or time.time()
        return {**self.job, "log": os.path.basename(self.job["log"]), "elapsed": end - self.job["started"], "tail": lines}
