// Line charts in plain SVG: hairline grid, 2 px lines, a 10% band for an interval, a crosshair on hover.

const NS = "http://www.w3.org/2000/svg";
const el = (tag, attrs = {}, parent) => {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  if (parent) parent.appendChild(e);
  return e;
};

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
//                                                      Colours                                                       //
// ================================================================================================================== //
//                            One colour per policy and per shape, the same in every chart                            //
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
export const POLICY = {
  chosen: { name: "chosen", color: "#D0391C" },
  random: { name: "random", color: "#2E7D4F" },
  fixed: { name: "fixed", color: "#B4820E" },
  chosen_shapes: { name: "shapes only", color: "#8A3B8F" },
  peek: { name: "peek (reference)", color: "#5E5E6B", dash: "5 4" },
};
export const SHAPE = { true: "#D0391C", missing: "#7A5230", short: "#B4820E", long: "#1E8A6E", curled: "#8A3B8F" };

export function legend(node, keys) {
  node.innerHTML = keys.map((k) => {
    const p = POLICY[k];
    return `<span><i class="ln${p.dash ? " dash" : ""}" style="border-color:${p.color}"></i>${p.name}</span>`;
  }).join("") + `<span><i class="ln" style="border-color:#6E6E7C;border-top-width:1px"></i>uniform prior</span>`;
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
//                                                     Line Chart                                                     //
// ================================================================================================================== //
//            Plain SVG: hairline grid, 2 px lines, a band for the 95% interval, and a crosshair on hover             //
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// series: [{key, values: [y] or [[y, lo, hi]], emph}]   opts: {height, title, chance, marker, yMax, compact}
export function lineChart(node, series, opts = {}) {
  node.innerHTML = "";
  const W = Math.max(220, node.clientWidth || 600), H = opts.height || 260;
  const m = { l: opts.compact ? 30 : 44, r: 14, t: opts.title ? 28 : 10, b: 30 };
  const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, height: H, role: "img", "aria-label": opts.title || "line chart" }, node);
  const n = series[0].values.length, yMax = opts.yMax ?? 1;
  const X = (i) => m.l + (i / (n - 1)) * (W - m.l - m.r), Y = (v) => H - m.b - (v / yMax) * (H - m.t - m.b);
  if (opts.title) el("text", { x: m.l, y: 16, class: "ttl" }, svg).textContent = opts.title;

  const ticks = opts.compact ? [0, 0.5, 1] : [0, 0.25, 0.5, 0.75, 1];
  for (const t of ticks.map((f) => f * yMax)) {
    el("line", { x1: m.l, x2: W - m.r, y1: Y(t), y2: Y(t), stroke: "#E5E5E8", "stroke-width": 1 }, svg);
    el("text", { x: m.l - 8, y: Y(t) + 4, "text-anchor": "end" }, svg).textContent = yMax > 1 ? t.toFixed(0) : t.toFixed(t === 0 || t === 1 ? 0 : 2).replace(/^0\./, ".");
  }
  for (let i = 0; i < n; i += opts.compact ? 5 : 1)
    el("text", { x: X(i), y: H - m.b + 18, "text-anchor": "middle" }, svg).textContent = i;
  if (!opts.compact) el("text", { x: W - m.r, y: H - 2, "text-anchor": "end" }, svg).textContent = "pokes";

  if (opts.chance != null) {
    el("line", { x1: m.l, x2: W - m.r, y1: Y(opts.chance), y2: Y(opts.chance), stroke: "#6E6E7C", "stroke-width": 1, "stroke-dasharray": "2 3" }, svg);
  }
  const val = (v) => (Array.isArray(v) ? v[0] : v);
  for (const s of series) {
    const p = POLICY[s.key] || { color: s.color }, c = s.color || p.color;
    if (Array.isArray(s.values[0])) {
      const up = s.values.map((v, i) => `${X(i)},${Y(v[2])}`), dn = s.values.map((v, i) => `${X(i)},${Y(v[1])}`).reverse();
      el("polygon", { points: up.concat(dn).join(" "), fill: c, opacity: 0.1 }, svg);
    }
  }
  for (const s of series) {
    const p = POLICY[s.key] || { color: s.color }, c = s.color || p.color;
    el("polyline", {
      points: s.values.map((v, i) => `${X(i)},${Y(val(v))}`).join(" "), fill: "none", stroke: c,
      "stroke-width": s.emph === false ? 1.5 : 2, opacity: s.emph === false ? 0.45 : 1,
      "stroke-dasharray": p.dash || "", "stroke-linejoin": "round", "stroke-linecap": "round",
    }, svg);
    const last = s.values[n - 1];
    el("circle", { cx: X(n - 1), cy: Y(val(last)), r: 4, fill: c, stroke: "#FFFFFF", "stroke-width": 2, opacity: s.emph === false ? 0.5 : 1 }, svg);
  }
  if (opts.marker != null) {
    el("line", { x1: X(opts.marker), x2: X(opts.marker), y1: m.t, y2: H - m.b, stroke: "#D0391C", "stroke-width": 1, opacity: 0.5 }, svg);
  }

  // hover: a crosshair and every series' value at that poke
  const cross = el("line", { y1: m.t, y2: H - m.b, stroke: "#4A4A57", "stroke-width": 1, visibility: "hidden" }, svg);
  const tip = document.createElement("div"); tip.className = "tip"; tip.hidden = true; node.appendChild(tip);
  const hit = el("rect", { x: m.l, y: 0, width: W - m.l - m.r, height: H, fill: "transparent" }, svg);
  hit.addEventListener("mousemove", (e) => {
    const r = svg.getBoundingClientRect(), px = ((e.clientX - r.left) / r.width) * W;
    const i = Math.max(0, Math.min(n - 1, Math.round(((px - m.l) / (W - m.l - m.r)) * (n - 1))));
    cross.setAttribute("x1", X(i)); cross.setAttribute("x2", X(i)); cross.setAttribute("visibility", "visible");
    tip.innerHTML = `<div class="h">after ${i} poke${i === 1 ? "" : "s"}</div>` + series.map((s) => {
      const p = POLICY[s.key] || { name: s.key, color: s.color }, v = s.values[i];
      const txt = Array.isArray(v) ? `${v[0].toFixed(2)} <span class="quiet">[${v[1].toFixed(2)}–${v[2].toFixed(2)}]</span>` : v.toFixed(2);
      return `<div class="r"><span><i class="key" style="background:${s.color || p.color}"></i>${p.name}</span><span>${txt}</span></div>`;
    }).join("");
    tip.hidden = false;
    const left = (X(i) / W) * r.width;
    tip.style.left = (left > r.width * 0.6 ? left - tip.offsetWidth - 14 : left + 14) + "px";
    tip.style.top = "6px";
  });
  hit.addEventListener("mouseleave", () => { tip.hidden = true; cross.setAttribute("visibility", "hidden"); });
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
//                                                      Bar Rows                                                      //
// ================================================================================================================== //
//                              Horizontal bars, one per row, with the value at the tip                               //
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Horizontal bars, one per row, value at the tip.   rows: [{label, sub, value, color}]
export function barRows(node, rows, { max = 1, tick = null } = {}) {
  if (node.children.length !== rows.length) {
    node.innerHTML = rows.map(() => `<div class="row"><span class="name"></span><span class="track"><span class="fill"></span></span><span class="v"></span></div>`).join("");
  }
  rows.forEach((r, i) => {
    const row = node.children[i];
    row.querySelector(".name").innerHTML = `<i class="key" style="background:${r.color}"></i>${r.label}${r.sub ? `<small>${r.sub}</small>` : ""}`;
    const f = row.querySelector(".fill");
    f.style.width = `${(100 * r.value) / max}%`; f.style.background = r.color;
    row.querySelector(".v").textContent = r.value.toFixed(2);
    let t = row.querySelector(".tick");
    if (tick != null) { if (!t) { t = document.createElement("span"); t.className = "tick"; row.querySelector(".track").appendChild(t); } t.style.left = `${(100 * tick) / max}%`; t.title = "chance"; }
  });
}
