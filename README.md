<h1 align="center">Ancora Imparo</h1>

<p align="center"><strong>Physical Digital Twins that Keep Learning through Interaction</strong></p>

<p align="center">
  Thashil Naidoo<br>
  Simon Fraser University
</p>

<p align="center">
  <img src="https://img.shields.io/badge/CMPT%20742-Course%20Project-b31b1b?style=for-the-badge" alt="CMPT 742 course project">
  <img src="https://img.shields.io/badge/Built%20on-PhysTwin-1f6feb?style=for-the-badge" alt="Built on PhysTwin">
</p>

<p align="center">
  <code>One occluded RGB-D view</code> &nbsp;→&nbsp; <code>Shape hypotheses × physical twins</code> &nbsp;→&nbsp;
  <code>Poke where the twins disagree</code> &nbsp;→&nbsp; <code>Observe, re-weight, refit</code>
</p>

<p align="center">
  <img src="./assets/F1_sloth_and_hypotheses.png" alt="The occluded input view and the five hypotheses for the hidden arm" width="100%">
</p>

<p align="center">
  <a href="#overview">Overview</a> &nbsp;·&nbsp; <a href="#results">Results</a> &nbsp;·&nbsp; <a href="#setup">Setup</a>
  &nbsp;·&nbsp; <a href="#the-app">The app</a> &nbsp;·&nbsp; <a href="#reproducing-the-results">Reproducing the results</a>
  &nbsp;·&nbsp; <a href="#code-layout">Code layout</a> &nbsp;·&nbsp; <a href="#citation">Citation</a>
</p>


## Overview

Physical digital twins are simulatable copies of real objects. Methods such as
[PhysTwin](https://github.com/Jianghanxiao/PhysTwin) fit a spring-mass twin of a deformable object to RGB-D video from
three calibrated cameras. In practice, one camera observes the object and occlusion hides part of it. Many completions
of the hidden part agree with the same view, and a stiffness fitted to one recorded interaction can compensate for a
wrong shape.

We resolve this ambiguity through interaction. From a single RGB-D view of a partially occluded deformable object, we
keep several hypotheses for the occluded geometry and build a spring-mass twin of each at several stiffnesses. For
each candidate poke we simulate every twin, choose the poke on which their predictions disagree most, observe the
object's response from the same camera, re-weight every twin by its prediction error, and refit the stiffness.

<p align="center">
  <img src="./assets/F2_loop.png" alt="The interaction loop" width="45%">
</p>

| | |
|---|---|
| **Object** | The `double_stretch_sloth` from PhysTwin's data, seen by camera 1. An occluder hides its least-seen arm. |
| **Hypotheses** | Five shapes for the hidden arm: true, missing, short (×0.5), long (×1.4), curled (150° arc). The visible part is measured from the noisy depth image and is identical in every hypothesis. |
| **Twins** | Each shape at 5 stiffnesses from 3·10³ to 10⁵ (log-spaced): 25 twins, simulated with PhysTwin's own kernels, batched on one GPU. |
| **Pokes** | 8 grab points on the visible surface × 5 directions (lift, ±x, ±y), 8 cm each: 40 candidate pokes. The object is reset between pokes. |
| **Observation** | Depth image from the one camera, with 2 mm Gaussian noise and 5% missing pixels. The distance between two images is the mean depth difference, capped at 3 cm. |
| **Policies** | *Chosen* (most expected disagreement), *random*, *fixed* (lifts first), and *peek*, an upper reference that looks at the outcome before choosing. |

Real recordings give no ground truth for the hidden geometry, so the main experiment runs in simulation against a
**controlled oracle**: the true shape with its own sampled points, its own simulation settings, and a stiffness that
can vary over the body. A **gap ladder** adds one difference between the oracle and the twins at each level.

| Level | The oracle differs from the twins in |
|---|---|
| L−1 (easy control) | Nothing but sensor noise: another build of the true hypothesis |
| L0 | Its own sampled points |
| L1 | + a stiffness between two grid values (26,800), so no twin has it |
| L2 | + drag, damping, bounce and friction shifted 20% from the defaults |
| L3 | + stiffness that varies smoothly over the body, σ = 0.35 in log scale |
| L4 | + σ = 0.7, as uneven as PhysTwin's own trained twin of this sloth |


## Results

All numbers are means over 200 seeds of sensor noise. The uniform prior over the five shapes is 0.20.

**The loop works when a twin fits the object.** On the easy control, chosen pokes make the true shape the most likely
from the first poke in every seed. After ten pokes, the belief on the true shape is **0.69** with chosen pokes, 0.44
with random, 0.61 with fixed, and 0.74 with peek.

**With its own sampled points, the oracle defeats a single build of each twin.** On L0, the belief after ten pokes is
0.27 (chosen), 0.20 (random) and 0.18 (fixed), and peek reaches only 0.38. Two builds of the same shape differ by
3.2–4.5 mm in the camera view, while the hidden arm changes the view by only 2.1–3.5 mm. The twins respond more to
where their points lie than to the geometry we want to identify.

<p align="center">
  <img src="./assets/F7_one_push.png" alt="One push compared pixel by pixel" width="100%">
</p>

**Averaging four builds of each hypothesis brings the sampling floor down to 2.1–2.7 mm,** and chosen pokes then lead
random ones after ten pokes on L0–L2:

| Level | Identifiable pokes (of 40) | Floor / shape effect (mm) | Chosen | Random | Fixed | Peek |
|---|:-:|:-:|:-:|:-:|:-:|:-:|
| L0 own points | 15 | 2.17 / 2.04 | **0.48** | 0.37 | 0.35 | 0.57 |
| L1 stiffness off grid | 9 | 2.38 / 2.22 | **0.47** | 0.33 | 0.39 | 0.51 |
| L2 shifted settings | 16 | 2.69 / 2.53 | **0.70** | 0.43 | 0.56 | 0.77 |
| L3 σ = 0.35 | 6 | 2.22 / 2.74 | 0.33 | 0.25 | 0.25 | 0.42 |
| L4 σ = 0.7 | 4 | 2.14 / 2.25 | 0.26 | 0.24 | 0.20 | 0.41 |

<sub>Belief on the true shape after 10 pokes, four builds averaged. Identifiable pokes: pokes on which the true shape
fits the oracle best (a uniform guess gives 8). Floor and shape effect: medians over the 40 pokes.</sub>

<p align="center">
  <img src="./assets/F3_ladder.png" alt="Belief on the true shape after 10 pokes on every level" width="100%">
  <img src="./assets/F4_belief_vs_pokes.png" alt="Belief on the true shape against the number of pokes" width="100%">
</p>

**The result is mixed.**
- The lead appears late. Up to the third poke, chosen pokes are level with or behind random ones on every level.
- Spatially varying stiffness removes the advantage (L3, L4).
- No policy reaches a belief of 0.9 within ten pokes on any level.
- The ladder is not monotone (L2 is easier than L0), so we read it as a rough trend.

**Why the largest disagreement misleads.** Chosen pokes always open with a lift. Lifting a limb moves the most mass, so
the twins disagree most. It also produces the largest model error, and the true shape rarely fits best on a lift. The
twin handed over after one chosen poke is worse than after one random, fixed or peek poke on every level. A useful poke must be informative
*and* predicted reliably by the twins; disagreement measures only the first.

<p align="center">
  <img src="./assets/F6_lifts_vs_pushes.png" alt="Share of lifts and pushes on which the true shape fits best" width="45%">
  <img src="./assets/F5_noise_vs_arm.png" alt="Sampling floor against the shape effect" width="45%">
</p>

**Baselines.**
- **PhysTwin:** we reproduce its released models on all seven sloth and zebra cases with the authors' own evaluation
  scripts. The errors match exactly except on `single_push_sloth`, where three repeated rollouts differ by up to 72 mm
  because of GPU floating-point order under contact. Retraining the per-spring stiffness of `double_stretch_sloth`
  gives a test Chamfer distance of 6.10 mm (authors: 5.98).
- **Slice3D:** on the occluded view, Slice3D does not reconstruct the arm in any sample; without the occluder it does.
  We therefore build the hypotheses as controlled edits of the hidden arm.

**Limitations.**
- The seeds vary only the sensor noise. We test one object, one occluded arm, one camera and one set of builds per
  level.
- Each shape has a single stiffness, and the object is reset between pokes.
- The true shape is always among the hypotheses.
- We did not validate on real recordings.


## Setup

The code runs on top of an existing PhysTwin installation and reads its data and trained models. Your own PhysTwin
files are only read, never written.

**Tested on:** Ubuntu under WSL2, Python 3.12, CUDA, and one NVIDIA RTX 3080 (10 GB).

**1. PhysTwin.** Install [PhysTwin](https://github.com/Jianghanxiao/PhysTwin) following its README into `~/PhysTwin`.
Then download its data, its trained models (`experiments/`) and its first-stage parameters
(`experiments_optimization/`). We use its Python environment in `~/PhysTwin/.venv`. Set `PHYSTWIN_ROOT` if
PhysTwin lives elsewhere.

**2. This project's environment.** Create a small virtual environment that sees PhysTwin's packages and adds two of
its own:

```bash
cd ancora
uv venv .venv --python 3.12
echo "$HOME/PhysTwin/.venv/lib/python3.12/site-packages" > .venv/lib/python3.12/site-packages/phystwin.pth
uv pip install --python .venv imageio imageio-ffmpeg
```

Do not install numpy or pillow into `.venv`: they would hide PhysTwin's own versions.

**3. Every session:**

```bash
source env.sh
```

`env.sh` sets the paths, CUDA (`/usr/local/cuda`), the compilers (`gcc-14`) and `WANDB_MODE=disabled`. Edit it if your
CUDA or compiler differ.


## The app

**Ancora** is a local web page for running the experiments and reading their results. Every experiment in the
report can be made again from it, and every number in the report's tables is shown from the results on disk.

```bash
./run_app.sh                  # opens http://localhost:8742
PORT=9000 ./run_app.sh        # another port
NO_BROWSER=1 ./run_app.sh     # do not open a browser
```

The server listens on `127.0.0.1` only and uses the Python standard library. The page is plain HTML, CSS and
JavaScript, with no frameworks.

| Tab | What it does |
|---|---|
| Run | Starts an experiment: presets for L0–L4 (with the L−1 easy control) and the hard case, or your own settings (real object, stiffness on or off the grid, default or shifted settings, unevenness σ, one or four builds). It lists the exact commands, skips any step whose result exists, and never overwrites. The other jobs are here too: the PhysTwin baseline, retraining, repeatability, the Slice3D input images and the report figures. Every job writes a log to `outputs/app/jobs/`. |
| Inspect | One run: the real object or any hypothesis in 3-D, the camera's depth image, and the run's settings. |
| Replay | One episode of the loop, poke by poke, for any policy and seed. *Simulate* re-runs a poke on the GPU with every frame kept. *Run all 10* steps through, simulates and plays every poke. |
| Results | Every run on disk: belief on the true shape, how often it is the most likely, and the twin error, after 1, 5 or 10 pokes, with chosen − random and its 95% interval; the identifiability check; PhysTwin's metrics; the figures. *Copy as CSV* copies the loop table. |

Runs are found on disk, so a new experiment appears in Inspect, Replay and Results as soon as it finishes. The
address opens a tab directly: `#replay:3` opens poke 3, `#replay:3:watch` also simulates it, and `#replay:all`
runs all ten pokes. A job and a live poke never use the GPU at the same time.


## Reproducing the results

All results go to `outputs/`. Run from `ancora/` after `source env.sh`. On our RTX 3080, a twin takes about 0.6 s per
poke when ten are simulated together, so one build of a level (30 twins and 3 oracle runs × 40 pokes) takes roughly a
quarter of an hour.

**1. The occluder.** This builds the first, fully sampled hypotheses and the occluder that every later step reads:

```bash
python scripts/make_hypotheses.py
```

**2. The gap ladder.** For each level: build the oracle and the hypotheses (build 1), three more builds for the same
oracle, then roll out all 40 pokes for every twin.

```bash
declare -A LEVEL=(
  [ctrl_L0]="--sigma 0 --y0 41617.91450287818 --no-shift"
  [ctrl_L1]="--sigma 0 --no-shift"
  [ctrl_s0]="--sigma 0"
  [ctrl_s0.35]="--sigma 0.35"
  [ctrl_s0.7]="--sigma 0.7"
)
for L in ctrl_L0 ctrl_L1 ctrl_s0 ctrl_s0.35 ctrl_s0.7; do
  python scripts/make_hypotheses_partial.py ${LEVEL[$L]} --out $L
  for s in 15 25 35; do
    python scripts/make_hypotheses_partial.py --oracle-from $L --seed $s --out ${L}_b$s
  done
  for b in $L ${L}_b15 ${L}_b25 ${L}_b35; do
    python scripts/rollout_menu.py --hyp $b --out $b      # resumable: one file per poke
  done
done
```

Levels L0–L4 are the folders `ctrl_L0`, `ctrl_L1`, `ctrl_s0`, `ctrl_s0.35` and `ctrl_s0.7`.

**3. The loop.** Compare every twin with 200 seeds of noisy observations, then run the four policies:

```bash
for L in ctrl_L0 ctrl_L1 ctrl_s0 ctrl_s0.35 ctrl_s0.7; do
  python scripts/loop_cache.py $L && python scripts/run_loop.py $L          # one build
  python scripts/loop_cache.py "$L+${L}_b15+${L}_b25+${L}_b35"               # four builds averaged,
  python scripts/run_loop.py ${L}_avg4                                       # written to ${L}_avg4
  python scripts/gap_check.py $L && python scripts/gap_check.py "$L+${L}_b15+${L}_b25+${L}_b35"
done
# The easy control: the observed object is another build of the true hypothesis
python scripts/loop_cache.py ctrl_L0 --observe true_again/3
python scripts/run_loop.py ctrl_L0 --cache loop_cache_true_again3
```

`run_loop.py` prints the results table and writes `loop.json`. `gap_check.py` gives the identifiable pokes, the
sampling floor and the shape effect.

**4. Figures.** These read the stored results only:

```bash
python scripts/make_figures_paper.py      # report figures, in figures/paper/
python scripts/make_figures.py            # talk figures F3-F6, in figures/
python scripts/make_figures_extra.py      # talk figures F1, F2, F7
```

**The hard case** uses PhysTwin's own trained twin as the oracle:

```bash
python scripts/make_hypotheses_partial.py       # writes outputs/hypotheses/sloth_partial
python scripts/rollout_menu.py                  # writes outputs/menu/sloth_v2
python scripts/loop_cache.py sloth_v2 && python scripts/run_loop.py sloth_v2 && python scripts/gap_check.py sloth_v2
```

**Baselines.**

```bash
scripts/run_baseline.sh                         # PhysTwin inference + the authors' metrics, 7 cases
python scripts/repeatability.py                 # run-to-run spread of the trained twins
scripts/retrain_case.sh double_stretch_sloth    # retrain stage 2 from the authors' stage-1 parameters
python scripts/make_slice3d_input.py            # Slice3D input, with the occluder
python scripts/make_slice3d_input.py --no-screen
```

Slice3D runs in its own environment, following [its README](https://github.com/yizhiwang96/Slice3D), on the two
images in `outputs/slice3d_input/`.


## Code layout

```
ancora/
├── ancora/                   the method
│   ├── data.py               load a PhysTwin case: points, cameras, hand motion, fitted parameters
│   ├── springs.py            springs between points, by PhysTwin's rule
│   ├── sim.py                batched, forward-only spring-mass simulation (PhysTwin's kernels)
│   ├── twins.py              bodies, settling, the inverse sag, grabbing and poking
│   ├── hypotheses.py         the hidden limb and the five shape edits
│   ├── partial.py            hypotheses from one noisy depth image plus the mesh
│   ├── oracle.py             the controlled oracle and its stiffness field
│   ├── pokes.py              the 40 candidate pokes, from visible points only
│   ├── camera.py, views.py   depth images (CPU and GPU), sensor noise, view distance (Eq. 1)
│   ├── score.py              disagreement between twins (Eq. 2)
│   ├── loop.py               belief update (Eq. 3), pruning, refit, the policies
│   ├── menu.py               stored rollouts as depth images; averaging over builds
│   └── app/                  the app: server, GPU worker, jobs, data store, and the page in static/
├── scripts/                  everything that produces a result or a figure (see above)
├── assets/                   figures for this README
├── env.sh                    environment for every session
└── run_app.sh                start the app
```


## Acknowledgements

The simulation kernels, data, trained models and evaluation scripts come from
[PhysTwin](https://github.com/Jianghanxiao/PhysTwin) (Jiang et al., ICCV 2025). We also compare with
[Slice3D](https://github.com/yizhiwang96/Slice3D) (Wang et al., CVPR 2024).


## Citation

```bibtex
@techreport{naidoo2026ancora,
  title       = {Ancora Imparo: Physical Digital Twins that Keep Learning through Interaction},
  author      = {Naidoo, Thashil},
  institution = {Simon Fraser University},
  note        = {CMPT 742 course project},
  year        = {2026}
}
```
