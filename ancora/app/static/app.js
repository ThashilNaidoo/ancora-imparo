// Ancora: the page. Run makes results, Inspect and Replay look at one run, Results tabulates every run on disk.
import { Orbit, PointView, fromMM10, decode, drawDepth, depthBox, INK, ACCENT, GRAPHITE } from "./viewer.js";
import { lineChart, barRows, legend, SHAPE } from "./charts.js";

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
//                                                      Helpers                                                       //
// ================================================================================================================== //
//          Short names for selectors and number formatting, the poke directions, and the call to the server          //
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => [...r.querySelectorAll(s)];
const fmt = (v, d = 0) => Number(v).toLocaleString("en-US", { maximumFractionDigits: d, minimumFractionDigits: d });
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const POLICIES = ["chosen", "random", "fixed", "chosen_shapes", "peek"];
const DIR = { lift: [0, 0, -1], "push+x": [1, 0, 0], "push-x": [-1, 0, 0], "push+y": [0, 1, 0], "push-y": [0, -1, 0] };
const GLYPH = { lift: "↑", "push+x": "→", "push-x": "←", "push+y": "↗", "push-y": "↙" };
const WAY = (dir) => (dir === "lift" ? "lift" : dir.slice(4));

async function api(path, body) {
  const r = await fetch(path, body ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) } : {});
  const d = await r.json();
  if (!r.ok) throw new Error(d.error || r.statusText);
  return d;
}

const S = { run: null, runs: [], scenes: {}, done: {}, section: null, status: {} };
const current = () => S.runs.find((r) => r.id === S.run);

// A row of buttons where one is pressed. A group with a single button toggles it.
function choice(node, onChange) {
  node.addEventListener("click", (e) => {
    const b = e.target.closest("button");
    if (!b || !node.contains(b)) return;
    const btns = $$("button", node);
    if (btns.length === 1) b.setAttribute("aria-pressed", b.getAttribute("aria-pressed") !== "true");
    else btns.forEach((x) => x.setAttribute("aria-pressed", x === b));
    onChange?.(b.dataset, b.getAttribute("aria-pressed") === "true");
  });
}
const pressed = (node, key) => $("button[aria-pressed='true']", node)?.dataset[key];
const press = (node, key, value) => $$("button", node).forEach((b) => b.setAttribute("aria-pressed", b.dataset[key] === String(value)));

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
//                                                       Scene                                                        //
// ================================================================================================================== //
//                   The scene of a run is fetched once and decoded into point arrays for the views                   //
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
async function scene(rid) {
  if (S.scenes[rid]) return S.scenes[rid];
  const d = await api(`/api/scene?run=${encodeURIComponent(rid)}`);
  const mask = (n, idx) => { const m = new Uint8Array(n); idx.forEach((i) => (m[i] = 1)); return m; };
  const real = fromMM10(d.oracle.points);
  const sc = {
    raw: d, real, hidden: mask(real.length / 3, d.oracle.hidden),
    shapes: d.shapes.map((s) => { const p = fromMM10(s.points); return { ...s, pts: p, mask: mask(p.length / 3, s.limb) }; }),
    screen: [0, 1, 2, 3].map((i) => d.screen.slice(3 * i, 3 * i + 3).map((v) => v / 1e4)),
    camera: d.camera.map((v) => v / 1e4),
    pokes: d.pokes.map((p) => {
      const hand = fromMM10(p.hand), c = [0, 1, 2].map((a) => { let s = 0; for (let i = a; i < hand.length; i += 3) s += hand[i]; return s / (hand.length / 3); });
      const [grab, dir] = p.name.split("_");
      return { name: p.name, hand, centre: c, grab, dir, to: c.map((v, a) => v + DIR[dir][a] * d.distance) };
    }),
  };
  sc.grabs = new Float32Array(sc.pokes.filter((p) => p.dir === "lift").flatMap((p) => p.centre));
  return (S.scenes[rid] = sc);
}

// The standard ways to look at the object.
function look(orbit, view, sc, centre) {
  const cam = sc.camera, yawCam = Math.atan2(-(cam[0] - centre[0]), -(cam[1] - centre[1]));
  if (view === "camera") orbit.lookFrom(cam, centre);
  else if (view === "top") { orbit.dist = 0; orbit.set(yawCam, 1.1, 1); }
  else { orbit.dist = 0; orbit.set(yawCam + 1.35, 0.3, 1); }
}
function viewTools(node, orbit, getCentre) {
  node.addEventListener("click", (e) => {
    const b = e.target.closest("button[data-view]");
    if (!b) return;
    $$("button[data-view]", node).forEach((x) => x.setAttribute("aria-pressed", x === b));
    look(orbit, b.dataset.view, S.scenes[S.run], getCentre());
  });
}
const screenOverlay = (sc) => ({ kind: "poly", pts: sc.screen, label: "occluder" });
const facts = (node, rows) => (node.innerHTML = rows.map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`).join(""));

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
//                                              Run: The Experiment Form                                              //
// ================================================================================================================== //
//           Presets fill the form; the server returns the commands it will run, marking those already done           //
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
const form = () => ({
  name: $("#f-name").value.trim(), oracle: pressed($("#f-oracle"), "v"), sigma: +$("#f-sigma").value || 0,
  offgrid: pressed($("#f-grid"), "v") === "1", shifted: pressed($("#f-shift"), "v") === "1",
  builds: +pressed($("#f-builds"), "v"), control: pressed($("#f-control"), "v") === "1", menu: S.menu || null,
});
function fill(p) {
  $("#f-name").value = p.name; $("#f-sigma").value = p.sigma;
  press($("#f-oracle"), "v", p.oracle); press($("#f-grid"), "v", +p.offgrid); press($("#f-shift"), "v", +p.shifted);
  press($("#f-builds"), "v", p.builds); press($("#f-control"), "v", p.control ? 1 : "");
  S.menu = p.menu;
}
async function initRun() {
  if (!S.runReady) {
    S.runReady = true;
    const presets = await api("/api/presets");
    $("#f-preset").innerHTML = Object.keys(presets).map((k) => `<button aria-pressed="false" data-k="${k}">${k}</button>`).join("")
      + `<button aria-pressed="true" data-k="">Custom</button>`;
    choice($("#f-preset"), (d) => { if (d.k) fill(presets[d.k]); else S.menu = null; plan(); });
    const custom = () => { press($("#f-preset"), "k", ""); S.menu = null; plan(); };
    ["#f-oracle", "#f-grid", "#f-shift", "#f-builds", "#f-control"].forEach((s) => choice($(s), custom));
    ["#f-name", "#f-sigma"].forEach((s) => $(s).addEventListener("input", custom));
    fill({ ...presets.L0, name: "my_experiment", control: false, menu: null });
    $("#f-go").addEventListener("click", begin);
    $("#job-cancel").addEventListener("click", async () => { if (confirm("Stop the job? Finished steps stay on disk.")) { await api("/api/cancel", {}); poll(); } });
    const tools = await api("/api/tools");
    $("#tools").innerHTML = tools.map((t) => `<li><div><b>${esc(t.title)}</b>${t.cmds.map((c) => `<code>${esc(c)}</code>`).join("")}</div>
      <button class="btn" data-tool="${t.id}">Run</button></li>`).join("");
    $("#tools").addEventListener("click", async (e) => {
      const b = e.target.closest("button[data-tool]");
      if (!b) return;
      try { await api("/api/tool", { id: b.dataset.tool }); poll(); } catch (err) { alert(err.message); }
    });
    $("#logs").addEventListener("click", async (e) => {
      const b = e.target.closest("button[data-log]");
      if (!b) return;
      const lines = await api(`/api/log?name=${encodeURIComponent(b.dataset.log)}`);
      $("#job-title").textContent = b.dataset.log; $("#job-steps").innerHTML = "";
      $("#job-log").textContent = lines.join("\n"); $("#job-log").scrollTop = $("#job-log").scrollHeight;
    });
  }
  $$("#run .c-only").forEach((n) => (n.hidden = pressed($("#f-oracle"), "v") !== "controlled"));
  plan(); logs();
}
async function plan() {
  $$("#run .c-only").forEach((n) => (n.hidden = pressed($("#f-oracle"), "v") !== "controlled"));
  $("#f-error").textContent = "";
  try {
    const steps = await api(`/api/plan?form=${encodeURIComponent(JSON.stringify(form()))}`);
    $("#plan").innerHTML = steps.map((s) => `<li class="${s.done ? "done" : ""}"><span>${esc(s.label)}${s.done ? " <small>exists, skipped</small>" : ""}</span><code>${esc(s.cmd)}</code></li>`).join("");
  } catch (e) { $("#f-error").textContent = e.message; }
}
async function begin() {
  $("#f-error").textContent = "";
  try { await api("/api/experiment", form()); poll(); } catch (e) { $("#f-error").textContent = e.message; }
}
async function logs() {
  const list = await api("/api/jobs");
  $("#logs").innerHTML = list.slice(0, 12).map((j) => `<li><button class="btn quiet" data-log="${esc(j.name)}">${esc(j.name)}</button>
    <span class="quiet">${new Date(j.time * 1000).toLocaleString()}</span></li>`).join("") || `<li class="quiet">None yet</li>`;
}
function renderJob(job) {
  const running = job.state === "running";
  $("#f-go").disabled = running; $("#job-cancel").hidden = !running;
  $$("#tools button").forEach((b) => (b.disabled = running));
  if (job.state === "idle") return;
  const words = { running: "running", done: "finished", failed: "failed", cancelled: "stopped" }[job.state];
  $("#job-title").textContent = `${job.title}: ${words}, ${Math.round(job.elapsed / 60)} min`;
  $("#job-steps").innerHTML = job.steps.map((s, i) => `<li class="${i < job.current || job.state === "done" ? "done" : i === job.current && running ? "now" : ""}"><span>${esc(s.label)}</span><code>${esc(s.cmd)}</code></li>`).join("");
  const log = $("#job-log"), atEnd = log.scrollTop + log.clientHeight >= log.scrollHeight - 8;
  log.textContent = job.tail.join("\n") + (job.error ? `\n\n${job.error}` : "");
  if (atEnd) log.scrollTop = log.scrollHeight;
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
//                                                      Inspect                                                       //
// ================================================================================================================== //
//                 The real object or one hypothesis in 3-D, the depth image, and the run's settings                  //
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
const I = { orbit: new Orbit() };
async function initInspect() {
  const sc = await scene(S.run);
  if (!I.view) {
    I.view = new PointView($("#v-inspect"), I.orbit);
    viewTools($("#inspect .tools"), I.orbit, () => I.view.center);
    $("#body-pick").innerHTML = [`<button aria-pressed="true" data-b="real">Real object</button>`]
      .concat(sc.shapes.map((s) => `<button aria-pressed="false" data-b="${s.name}">${s.name}</button>`)).join("");
    choice($("#body-pick"), drawInspect);
    choice($("#arm-pick"), drawInspect);
    choice($("#depth-pick"), drawDepthImage);
  }
  I.view.frame(sc.real); I.view.radius *= 1.05;
  $$("#inspect .tools button").forEach((b) => b.setAttribute("aria-pressed", b.dataset.view === "camera"));
  look(I.orbit, "camera", sc, I.view.center);
  drawInspect();
  I.depth = await api(`/api/depth?run=${encodeURIComponent(S.run)}`);
  drawDepthImage();
  const r = sc.raw.run, o = sc.raw.oracle;
  const rows = [["Run", esc(r.label)], ["Folders", `<code>outputs/hypotheses/${esc(r.hyp)}</code><br><code>outputs/menu/${esc(r.menu)}</code>`],
    ["Builds", sc.raw.builds.map(esc).join(", ")]];
  if (o.trained) rows.push(["Real object", "PhysTwin’s trained twin"]);
  else {
    const [p5, p50, p95] = o.stiffness;
    rows.push(["Real object", "Controlled"],
      ["Stiffness", o.sigma > 0 ? `median ${fmt(p50)}, 5–95%: ${fmt(p5)}–${fmt(p95)}` : `${fmt(p50)}, ${o.on_grid ? "on" : "between"} the twins’ grid`],
      ["Unevenness σ", o.sigma],
      ["Settings", `${o.shifted ? "Shifted" : "PhysTwin defaults"}: drag ${o.cfg.drag_damping}, damping ${o.cfg.dashpot_damping}, bounce ${o.cfg.collide_elas}, friction ${o.cfg.collide_fric}`]);
  }
  rows.push(["Twins’ stiffnesses", sc.raw.stiffness.map((v) => fmt(v)).join(", ")],
    ["Pokes", `${sc.pokes.length}: ${sc.grabs.length / 3} grab points × 5 directions, ${Math.round(sc.raw.distance * 100)} cm`],
    ["Noise level τ", `${sc.raw.tau.toFixed(2)} mm`],
    ["Surface points", fmt(sc.real.length / 3)]);
  facts($("#facts"), rows);
}
function drawInspect() {
  const sc = S.scenes[S.run], b = pressed($("#body-pick"), "b"), arm = pressed($("#arm-pick"), "arm") === "1";
  const s = sc.shapes.find((x) => x.name === b);
  const layer = s ? { pts: s.pts, mask: s.mask, color: SHAPE[s.name] } : { pts: sc.real, mask: sc.hidden, color: ACCENT };
  I.view.set([{ pts: layer.pts, color: INK, size: 1.7, alpha: 0.8, mark: layer.mask, markColor: arm ? layer.color : INK, markSize: arm ? 2.2 : 1.7 }],
    [screenOverlay(sc)]);
}
function drawDepthImage() {
  const d = I.depth, mode = pressed($("#depth-pick"), "d"), blocked = decode(d.blocked, Uint8Array);
  d.box ??= depthBox(d.w, d.h, decode(d.unscreened, Uint16Array), blocked);
  drawDepth($("#v-depth"), d.w, d.h, decode(d[mode], Uint16Array), mode === "unscreened" ? null : blocked, d.box);
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
//                                                       Replay                                                       //
// ================================================================================================================== //
//                           One episode of the loop, poke by poke, for any policy and seed                           //
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
const T = { orbit: new Orbit(), wOrbit: new Orbit(), step: 0, data: null, timer: null, watch: null, wTimer: null };
const policy = () => pressed($("#policy"), "p");

async function initReplay() {
  const sc = await scene(S.run);
  if (!T.view) {
    T.view = new PointView($("#v-trial"), T.orbit);
    viewTools($("#replay .plate .tools"), T.orbit, () => T.view.center);
    T.wView = new PointView($("#v-watch"), T.wOrbit);
    viewTools($("#watch-views"), T.wOrbit, () => T.wView.center);
    choice($("#policy"), () => renderTrial());
    $("#seed").addEventListener("change", () => loadEpisode());
    $("#step-prev").addEventListener("click", () => goStep(T.step - 1));
    $("#step-next").addEventListener("click", () => goStep(T.step + 1));
    $("#step-play").addEventListener("click", togglePlay);
    $("#step-all").addEventListener("click", () => (T.auto ? stopAll() : runAll()));
    $("#timeline").addEventListener("click", (e) => { const b = e.target.closest("button"); if (b) goStep(+b.dataset.k); });
    $("#watch-go").addEventListener("click", startWatch);
    $("#watch-play").addEventListener("click", toggleWatchPlay);
    $("#watch-frame").addEventListener("input", () => drawWatch());
    choice($("#watch-shape"), () => drawWatch());
    legend($("#trial-legend"), POLICIES);
  }
  T.view.frame(sc.real); T.view.radius *= 1.05;
  T.wView.frame(sc.real); T.wView.radius *= 1.12;
  look(T.orbit, "camera", sc, T.view.center);
  look(T.wOrbit, "side", sc, T.wView.center);
  resetWatch();
  await loadEpisode();
}
async function loadEpisode() {
  const seed = Math.max(0, Math.min(199, +$("#seed").value || 0));
  $("#seed").value = seed;
  T.data = await api(`/api/replay?run=${encodeURIComponent(S.run)}&seed=${seed}&steps=10`);
  renderTrial();
}
function goStep(k) { T.step = Math.max(0, Math.min(10, k)); renderTrial(); }
function togglePlay() {
  if (T.timer) { clearInterval(T.timer); T.timer = null; $("#step-play").textContent = "Play"; return; }
  if (T.step >= 10) T.step = 0;
  $("#step-play").textContent = "Pause";
  T.timer = setInterval(() => { if (T.step >= 10) togglePlay(); else goStep(T.step + 1); }, 1300);
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
//                                                     Run All 10                                                     //
// ================================================================================================================== //
//           Steps to each poke, simulates it, plays it, holds for 2 s and goes on. Used to record the demo           //
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
const HOLD_MS = 2000;
async function runAll() {
  if (T.timer) togglePlay();
  T.auto = true; $("#step-all").textContent = "Stop";
  try {
    goStep(0); await sleep(HOLD_MS);
    for (let k = 1; k <= 10 && T.auto; k++) {
      goStep(k);
      if (!current()?.live) { await sleep(HOLD_MS); continue; }
      await startWatch();
      if (!T.watch) break;                                       // the simulation failed: its error is shown
      while (T.wTimer && T.auto) await sleep(100);               // the poke is playing
      if (T.auto) await sleep(HOLD_MS);
    }
  } finally { stopAll(); }
}
function stopAll() { T.auto = false; $("#step-all").textContent = "Run all 10"; }

const stiffName = (sc, k) => (k == null ? "pruned" : fmt(sc.raw.stiffness[k]));
function renderTrial() {
  const sc = S.scenes[S.run], ep = T.data[policy()], k = T.step, st = ep.steps[k];
  $("#timeline").innerHTML = [`<button data-k="0" ${k === 0 ? 'aria-current="step"' : ""}><span class="n">start</span><span class="g">·</span><span class="p">&nbsp;</span></button>`]
    .concat(ep.steps.slice(0, 10).map((s, i) => {
      const [g, dir] = s.next.name.split("_");
      return `<button data-k="${i + 1}" class="${i + 1 > k ? "future" : ""}" ${i + 1 === k ? 'aria-current="step"' : ""} title="${s.next.name}">
        <span class="n">${i + 1}</span><span class="g">${GLYPH[dir]}</span><span class="p">${g} · ${WAY(dir)}</span></button>`;
    })).join("");
  const overlays = [screenOverlay(sc), { kind: "rings", pts: sc.grabs, r: 7, color: GRAPHITE, alpha: 0.85 }];
  if (k > 0) {
    const pk = sc.pokes[ep.steps[k - 1].next.index];
    overlays.push({ kind: "dots", pts: pk.hand, r: 2.6, color: ACCENT }, { kind: "arrow", from: pk.centre, to: pk.to });
    $("#trial-caption").textContent = `Poke ${k}: ${pk.name}`;
  } else $("#trial-caption").textContent = "Before any poke";
  T.view.set([{ pts: sc.real, color: INK, size: 1.6, alpha: 0.7 }], overlays);
  $("#belief-title").textContent = k === 0 ? "Belief, before any poke" : `Belief after ${k} poke${k > 1 ? "s" : ""}`;
  barRows($("#belief"), ep.names.map((n, i) => ({ label: n, sub: `stiffness ${stiffName(sc, st.refit[i])}`, value: st.mass[i], color: SHAPE[n] })), { tick: ep.chance });
  const [bs, bk] = st.best_twin.split("/");
  const rows = [["Most likely twin", `${bs}, stiffness ${stiffName(sc, +bk)}`], ["Its error", `${st.twin_err.toFixed(2)} mm`],
    ["Twins in play", `${st.alive} of ${st.mass.length * sc.raw.stiffness.length}`]];
  if (k < 10) rows.push(["Next poke", `${st.next.name}, disagreement ${st.next.disagreement.toFixed(1)} mm`]);
  facts($("#step-facts"), rows);
  lineChart($("#trial-chart"), POLICIES.map((p) => ({ key: p, values: T.data[p].steps.map((s) => s.p_true), emph: p === policy() })),
    { height: 240, chance: ep.chance, marker: k });
  const live = current()?.live;
  $("#watch-go").disabled = !live || k === 0 || S.status.job?.state === "running";
  $("#watch-go").textContent = k === 0 ? "Simulate" : `Simulate poke ${k}`;
  if (!live) $("#watch-busy").textContent = "Live pokes need a controlled real object; this run uses PhysTwin’s trained twin.";
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
//                                                     Live Poke                                                      //
// ================================================================================================================== //
//               Asks the server to simulate the poke, waits until it is ready, then plays every frame                //
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
function resetWatch() {
  clearInterval(T.wTimer); T.wTimer = null; T.watch = null;
  $("#watch-busy").hidden = false; $("#watch-busy").textContent = "Pick a poke in the timeline";
  $("#watch-play").disabled = $("#watch-frame").disabled = true;
  $("#watch-caption").textContent = "";
  $("#watch-shape").innerHTML = ""; T.wView?.set([]);
}
async function startWatch() {
  const ep = T.data[policy()], k = T.step, before = ep.steps[k - 1];
  const stiff = before.refit.map((s) => s ?? 2), poke = before.next.index;
  resetWatch();
  const busy = $("#watch-busy"), t0 = Date.now();
  $("#watch-go").disabled = true;
  try {
    let st = await api("/api/simulate", { run: S.run, poke, stiff });
    while (st.state === "running") {
      busy.textContent = `Simulating ${before.next.name}… ${Math.round((Date.now() - t0) / 1000)} s`;
      await sleep(1000);
      st = await api(`/api/sim?key=${st.key}`);
    }
    if (st.state !== "done") throw new Error(st.error || "the simulation did not finish");
    if (!st.bodies) st = await api(`/api/sim?key=${st.key}`);
    T.watch = {
      ...st, refit: before.refit,
      bodies: st.bodies.map((b) => ({ ...b, all: decode(b.frames, Int16Array) })),
      hand: decode(st.hand, Int16Array),
    };
    busy.hidden = true;
    const best = ep.names[before.mass.indexOf(Math.max(...before.mass))];
    $("#watch-shape").innerHTML = ep.names.map((n, i) => `<button aria-pressed="${n === best}" data-s="${n}">${n}${before.refit[i] == null ? "<small>pruned</small>" : ""}</button>`).join("")
      + `<button aria-pressed="false" data-s="">none</button>`;
    $("#watch-frame").max = st.frames - 1; $("#watch-frame").value = 0;
    $("#watch-play").disabled = $("#watch-frame").disabled = false;
    drawWatch();
    toggleWatchPlay();
  } catch (e) {
    busy.innerHTML = `<span class="error">${esc(e.message)}</span>`;
  } finally { renderTrial(); }
}
function frameOf(body, f) {
  const n = body.n * 3, out = new Float32Array(n), src = body.all;
  for (let i = 0; i < n; i++) out[i] = src[f * n + i] / 1e4;
  return out;
}
function drawWatch() {
  const w = T.watch; if (!w) return;
  const sc = S.scenes[S.run], f = +$("#watch-frame").value, name = pressed($("#watch-shape"), "s");
  const layers = [], twin = w.bodies.find((b) => b.name === name);
  if (twin) layers.push({ pts: frameOf(twin, f), color: SHAPE[name], size: 2, alpha: 0.8 });
  layers.push({ pts: frameOf(w.bodies[0], f), color: INK, size: 1.3, alpha: 0.5 });
  const H = w.hand.length / w.frames, hand = new Float32Array(H);
  for (let i = 0; i < H; i++) hand[i] = w.hand[f * H + i] / 1e4;
  T.wView.set(layers, [screenOverlay(sc), { kind: "dots", pts: hand, r: 2.4, color: ACCENT }]);
  const i = sc.shapes.findIndex((s) => s.name === name);
  $("#watch-caption").textContent = `${w.poke}, frame ${f + 1} of ${w.frames}. Black: real object` +
    (twin ? `; colour: ${name} twin, stiffness ${stiffName(sc, w.refit[i] ?? 2)}` : "");
}
function toggleWatchPlay() {
  if (T.wTimer) { clearInterval(T.wTimer); T.wTimer = null; $("#watch-play").textContent = "Play"; return; }
  $("#watch-play").textContent = "Pause";
  const fr = $("#watch-frame");
  if (+fr.value >= +fr.max) fr.value = 0;
  T.wTimer = setInterval(() => {
    if (+fr.value >= +fr.max) { toggleWatchPlay(); return; }
    fr.value = +fr.value + 1; drawWatch();
  }, 1000 / 18);
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
//                                                      Results                                                       //
// ================================================================================================================== //
//                 The loop table for any measure after 1, 5 or 10 pokes, the identifiability check,                  //
//                                         PhysTwin's metrics and the figures                                         //
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
const NAME = { chosen: "chosen", random: "random", fixed: "fixed", chosen_shapes: "shapes only", peek: "peek" };
const R = { pick: null };
async function initResults() {
  if (!R.ready) {
    R.ready = true;
    choice($("#r-measure"), drawLoopTable); choice($("#r-k"), drawLoopTable);
    $("#r-loop").addEventListener("click", (e) => { const tr = e.target.closest("tr[data-i]"); if (tr) { R.pick = +tr.dataset.i; drawLoopTable(); } });
    $("#r-csv").addEventListener("click", async () => {
      const rows = $$("#r-loop tr").map((tr) => $$("th, td", tr).map((c) => `"${c.dataset.csv ?? c.textContent.trim()}"`).join(","));
      await navigator.clipboard.writeText(rows.join("\n"));
      $("#r-csv").textContent = "Copied";
      setTimeout(() => ($("#r-csv").textContent = "Copy as CSV"), 1500);
    });
    legend($("#r-legend"), POLICIES);
  }
  R.all = await api("/api/results");
  R.pick ??= Math.max(0, R.all.findIndex((x) => x.run.id === S.run));
  drawLoopTable();
  drawGapTable();
  const base = await api("/api/baselines"), SET = { authors: "authors’ stored", baseline: "inference re-run", retrain: "retrained" };
  const mm = (v) => (v == null ? "–" : v.toFixed(2));
  $("#r-base").innerHTML = `<tr><th>Twin</th><th>Case</th><th>Chamfer, train (mm)</th><th>Chamfer, test</th><th>Track, train</th><th>Track, test</th></tr>`
    + (base.map((b) => `<tr><td>${SET[b.set]}</td><td>${esc(b.case)}</td><td>${mm(b["Train Chamfer Error"])}</td><td>${mm(b["Test Chamfer Error"])}</td>
      <td>${mm(b["Train Track Error"])}</td><td>${mm(b["Test Track Error"])}</td></tr>`).join("") || `<tr><td colspan="6" class="quiet">No results in workspace/</td></tr>`);
  const figs = await api("/api/figures");
  $("#gallery").innerHTML = figs.map((f) => `<figure class="plate"><a class="frame" href="/figures/${f}" target="_blank"><img src="/figures/${f}" alt="${f}" loading="lazy"></a>
    <figcaption>${f.replace(".png", "")}</figcaption></figure>`).join("") || `<p class="quiet">None yet: run Report figures.</p>`;
}
function drawLoopTable() {
  const m = pressed($("#r-measure"), "m"), k = +pressed($("#r-k"), "k"), lower = m === "twin_err", d = 2;
  const head = `<tr><th>Run</th>${POLICIES.map((p) => `<th>${NAME[p]}</th>`).join("")}<th>chosen − random</th><th>Chosen opens with</th><th>Seeds</th></tr>`;
  const body = R.all.map((x, i) => {
    const v = (p) => x.policies[p][m][k];
    const vals = ["chosen", "random", "fixed"].map((p) => v(p)[0]), best = lower ? Math.min(...vals) : Math.max(...vals);
    const cells = POLICIES.map((p) => {
      const [mu, lo, hi] = v(p);
      return `<td class="${p !== "peek" && p !== "chosen_shapes" && mu === best ? "best" : ""}" title="95%: ${lo.toFixed(d)} to ${hi.toFixed(d)}" data-csv="${mu.toFixed(3)}">${mu.toFixed(d)}</td>`;
    }).join("");
    const diff = x.chosen_minus_random[m]?.[k];
    const dcell = diff ? `<td data-csv="${diff[0].toFixed(3)} [${diff[1].toFixed(3)}, ${diff[2].toFixed(3)}]">${diff[0] >= 0 ? "+" : "−"}${Math.abs(diff[0]).toFixed(2)}
      <span class="sub">${diff[1].toFixed(2)} to ${diff[2].toFixed(2)}</span></td>` : "<td>–</td>";
    const first = Object.entries(x.policies.chosen.first_pokes).sort((a, b) => b[1] - a[1])[0];
    return `<tr data-i="${i}" class="${i === R.pick ? "picked" : ""}"><td>${esc(x.run.label)}</td>${cells}${dcell}
      <td data-csv="${first[0]} ${first[1]}">${first[0]} <span class="sub">${first[1]} seeds</span></td><td>${x.seeds}</td></tr>`;
  }).join("");
  $("#r-loop").innerHTML = head + body;
  const x = R.all[R.pick];
  if (!x) return;
  const label = $(`#r-measure button[aria-pressed='true']`).textContent;
  $("#r-chart-title").textContent = `${x.run.label}: ${label.toLowerCase()} against pokes`;
  const top = Math.max(...POLICIES.flatMap((p) => x.policies[p][m].map((v) => v[2])));
  lineChart($("#r-chart"), POLICIES.map((p) => ({ key: p, values: x.policies[p][m], emph: p !== "peek" })),
    { height: 260, chance: lower ? null : 0.2, marker: k, yMax: lower ? Math.ceil(top / 4) * 4 : 1 });
}
function drawGapTable() {
  const rows = R.all.filter((x) => x.gap);
  const frac = ([w, n]) => `${w} of ${n}`;
  $("#r-gap").innerHTML = `<tr><th>Run</th><th>True shape fits best</th><th>Lifts</th><th>Pushes</th><th>Sampling floor (mm)</th><th>Shape effect (mm)</th><th>Model gap (mm)</th></tr>`
    + rows.map((x) => `<tr><td>${esc(x.run.label)}</td><td>${frac(x.gap.true_best)}</td><td>${frac(x.gap.lifts)}</td><td>${frac(x.gap.pushes)}</td>
      <td>${x.gap.floor.toFixed(2)}</td><td>${x.gap.shape.toFixed(2)}</td><td>${x.gap.gap.toFixed(2)}</td></tr>`).join("");
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
//                                                 Status and Routing                                                 //
// ================================================================================================================== //
//                    Polls the job status, loads the runs, and opens the tab named in the address                    //
//                 #replay:3 opens poke 3, #replay:3:watch also simulates it, #replay:all runs all 10                 //
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
async function poll() {
  try {
    const st = await api("/api/status"), was = S.status.job?.state;
    S.status = st;
    const j = st.job, el = $("#status");
    if (j.state === "running") el.innerHTML = `<span class="dot live"></span>${esc(j.title)} · step ${j.current + 1} of ${j.steps.length} · ${Math.round(j.elapsed / 60)} min`;
    else if (st.simulating) el.innerHTML = `<span class="dot live"></span>Simulating a poke`;
    else el.innerHTML = `<span class="dot"></span>GPU idle`;
    if (S.section === "run") renderJob(j);
    if (was === "running" && j.state !== "running") {
      await loadRuns(); S.done = {};
      if (S.section === "run") { plan(); logs(); }
      if (S.section === "results") initResults();
    }
  } catch { $("#status").innerHTML = `<span class="dot"></span>The server is not answering`; }
}
async function loadRuns() {
  S.runs = await api("/api/runs");
  const sel = $("#run-pick"), keep = S.run;
  sel.innerHTML = S.runs.map((r) => `<option value="${esc(r.id)}">${esc(r.label)}</option>`).join("");
  S.run = S.runs.some((r) => r.id === keep) ? keep : (S.runs.find((r) => r.id === "ctrl_L0_avg4") ?? S.runs[0])?.id;
  sel.value = S.run;
}

const INIT = { run: initRun, inspect: initInspect, replay: initReplay, results: initResults };
async function route() {
  const [id, arg, act] = (location.hash || "#run").slice(1).split(":");
  if (id === "replay" && arg) T.step = Math.max(0, Math.min(10, +arg || 0));
  if (id === "replay" && act === "watch") T.autoWatch = true;
  if (id === "replay" && arg === "all") T.autoAll = true;
  const sec = INIT[id] ? id : "run";
  S.section = sec;
  $$("main > section").forEach((s) => (s.hidden = s.id !== sec));
  $$("nav a").forEach((a) => { if (a.getAttribute("href") === `#${sec}`) a.setAttribute("aria-current", "page"); else a.removeAttribute("aria-current"); });
  $("#picker").hidden = !["inspect", "replay"].includes(sec);
  window.scrollTo(0, 0);
  if (!S.run && sec !== "run") { $(`#${sec}`).innerHTML = `<p class="quiet">No results yet. Start an experiment on the Run tab.</p>`; return; }
  const fresh = sec === "run" || sec === "results" || S.done[sec] !== S.run;
  try {
    if (fresh) { await INIT[sec](); S.done[sec] = S.run; }
    if (sec === "replay" && T.autoWatch && T.step > 0) { T.autoWatch = false; startWatch(); }
    if (sec === "replay" && T.autoAll) { T.autoAll = false; if (!T.auto) runAll(); }
  } catch (e) { console.error(e); $(`#${sec}`).insertAdjacentHTML("beforeend", `<p class="error">Could not draw this tab: ${esc(e.message)}</p>`); }
  if (sec === "run") poll();
}

$("#run-pick").addEventListener("change", (e) => {
  S.run = e.target.value; S.done = {};
  if (T.timer) togglePlay();
  if (T.auto) stopAll();
  route();
});
window.addEventListener("hashchange", route);
(async () => {
  await loadRuns();
  poll(); setInterval(poll, 3000);
  route();
})();
