// Point views drawn like a stipple drawing: no 3-D library, just a canvas.
// World frame is PhysTwin's: metres, the ground is z = 0 and UP IS NEGATIVE z.

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
//                                                Colours and Decoding                                                //
// ================================================================================================================== //
//                 Points arrive as whole numbers of 0.1 mm, or as base64 bytes, and are decoded here                 //
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
export const INK = "#16161D", PAPER = "#FFFFFF", ACCENT = "#D0391C", GRAPHITE = "#4A4A57";

export const fromMM10 = (list) => Float32Array.from(list, (v) => v / 1e4);
export const decode = (b64, Type) => {
  const s = atob(b64), u = new Uint8Array(s.length);
  for (let i = 0; i < s.length; i++) u[i] = s.charCodeAt(i);
  return new Type(u.buffer);
};

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
//                                                       Orbit                                                        //
// ================================================================================================================== //
//                   A shared way of looking: yaw, pitch and zoom. Several views can turn together                    //
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
export class Orbit {
  constructor(yaw = 0.9, pitch = 0.35) { this.yaw = yaw; this.pitch = pitch; this.zoom = 1; this.views = new Set(); }
  set(yaw, pitch, zoom = this.zoom) {
    this.yaw = yaw; this.pitch = Math.max(-1.35, Math.min(1.55, pitch)); this.zoom = Math.max(0.4, Math.min(5, zoom));
    this.views.forEach((v) => v.draw());
  }
  // Look from a world point (the camera) towards a centre. The distance also sets the perspective,
  // so "camera's view" looks as it does through the real camera.
  lookFrom(eye, c) {
    const dx = eye[0] - c[0], dy = eye[1] - c[1], up = -(eye[2] - c[2]);
    this.dist = Math.hypot(dx, dy, up);
    this.set(Math.atan2(-dx, -dy), Math.atan2(up, Math.hypot(dx, dy)), 1);
  }
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
//                                                     Point View                                                     //
// ================================================================================================================== //
//                Points drawn on a canvas like a stipple drawing, with perspective and no 3-D library                //
//                          Layers are point sets, overlays are outlines, arrows and markers                          //
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
export class PointView {
  constructor(canvas, orbit, { aspect = null } = {}) {
    this.cv = canvas; this.ctx = canvas.getContext("2d"); this.orbit = orbit; orbit.views.add(this);
    this.layers = []; this.overlays = []; this.center = [0, 0, 0]; this.radius = 0.2; this.aspect = aspect;
    new ResizeObserver(() => this.resize()).observe(canvas);
    let last = null;
    canvas.addEventListener("pointerdown", (e) => { last = [e.clientX, e.clientY]; canvas.setPointerCapture(e.pointerId); });
    canvas.addEventListener("pointermove", (e) => {
      if (!last) return;
      const o = this.orbit;
      o.set(o.yaw + (e.clientX - last[0]) * 0.008, o.pitch + (e.clientY - last[1]) * 0.008);
      last = [e.clientX, e.clientY];
    });
    canvas.addEventListener("pointerup", () => (last = null));
    canvas.addEventListener("wheel", (e) => { e.preventDefault(); this.orbit.set(this.orbit.yaw, this.orbit.pitch, this.orbit.zoom * Math.exp(-e.deltaY * 0.001)); }, { passive: false });
    this.resize();
  }

  resize() {
    const dpr = window.devicePixelRatio || 1, w = this.cv.clientWidth || 600;
    const h = this.aspect ? w / this.aspect : (+this.cv.getAttribute("height") || 480);
    this.cv.style.height = h + "px";
    this.cv.width = Math.round(w * dpr); this.cv.height = Math.round(h * dpr); this.dpr = dpr;
    this.draw();
  }

  // Centre and size from the points of the first layer (or given).
  frame(pts) {
    let lo = [1e9, 1e9, 1e9], hi = [-1e9, -1e9, -1e9];
    for (let i = 0; i < pts.length; i += 3) for (let a = 0; a < 3; a++) { lo[a] = Math.min(lo[a], pts[i + a]); hi[a] = Math.max(hi[a], pts[i + a]); }
    this.center = lo.map((v, a) => (v + hi[a]) / 2);
    this.radius = 0.5 * Math.hypot(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]);
  }

  // layers: [{pts: Float32Array, color, size, alpha, mark: Uint8Array (1 = drawn in markColor), markColor, markSize}]
  // overlays: [{kind: "poly"|"arrow"|"dots"|"rings", ...}]
  set(layers, overlays = []) { this.layers = layers; this.overlays = overlays; this.draw(); }

  project(x, y, z) {
    const o = this.orbit, c = this.center, cy = Math.cos(o.yaw), sy = Math.sin(o.yaw), cp = Math.cos(o.pitch), sp = Math.sin(o.pitch);
    const qx = x - c[0], qy = y - c[1], u = -(z - c[2]);
    const x1 = qx * cy - qy * sy, y1 = qx * sy + qy * cy;
    const depth = y1 * cp - u * sp, up = u * cp + y1 * sp;
    const D = o.dist || 4 * this.radius;                 // eye distance: perspective as from the camera
    const s = (Math.min(this.cv.width, this.cv.height) / (2.0 * this.radius)) * o.zoom * (D / Math.max(0.05, D + depth));
    return [this.cv.width / 2 - x1 * s, this.cv.height / 2 - up * s, depth];
  }

  draw() {
    const g = this.ctx, W = this.cv.width, H = this.cv.height, dpr = this.dpr || 1;
    g.clearRect(0, 0, W, H);
    if (!this.layers.length) return;
    for (const L of this.layers) this.drawLayer(L, dpr);
    for (const ov of this.overlays) this.drawOverlay(ov, dpr);
  }

  drawLayer(L, dpr) {
    const g = this.ctx, n = L.pts.length / 3, sx = new Float32Array(n), sy = new Float32Array(n), d = new Float32Array(n);
    let dmin = 1e9, dmax = -1e9;
    for (let i = 0; i < n; i++) {
      const p = this.project(L.pts[3 * i], L.pts[3 * i + 1], L.pts[3 * i + 2]);
      sx[i] = p[0]; sy[i] = p[1]; d[i] = p[2];
      if (p[2] < dmin) dmin = p[2]; if (p[2] > dmax) dmax = p[2];
    }
    const BINS = 4, span = Math.max(1e-6, dmax - dmin), base = L.alpha ?? 0.75;
    const groups = L.mark ? [[0, L.color, L.size ?? 1.6], [1, L.markColor, L.markSize ?? L.size ?? 1.6]] : [[0, L.color, L.size ?? 1.6]];
    for (const [flag, color, size] of groups) {
      const s = size * dpr;
      g.fillStyle = color;
      for (let b = BINS - 1; b >= 0; b--) {                 // far to near; nearer is darker
        g.globalAlpha = base * (0.35 + 0.65 * (1 - b / (BINS - 1)));
        for (let i = 0; i < n; i++) {
          if ((L.mark ? L.mark[i] : 0) !== flag) continue;
          const bin = Math.min(BINS - 1, Math.floor(((d[i] - dmin) / span) * BINS));
          if (bin === b) g.fillRect(sx[i] - s / 2, sy[i] - s / 2, s, s);
        }
      }
    }
    g.globalAlpha = 1;
  }

  drawOverlay(ov, dpr) {
    const g = this.ctx;
    if (ov.kind === "poly") {                        // the screen: pale, hatched
      const P = ov.pts.map((p) => this.project(...p));
      g.save(); g.beginPath(); P.forEach((p, i) => (i ? g.lineTo(p[0], p[1]) : g.moveTo(p[0], p[1]))); g.closePath();
      g.fillStyle = "rgba(74,74,87,0.06)"; g.fill(); g.clip();
      g.strokeStyle = "rgba(74,74,87,0.30)"; g.lineWidth = 1 * dpr;
      const W = this.cv.width, H = this.cv.height, step = 9 * dpr;
      g.beginPath(); for (let k = -H; k < W; k += step) { g.moveTo(k, H); g.lineTo(k + H, 0); } g.stroke();
      g.restore();
      g.beginPath(); P.forEach((p, i) => (i ? g.lineTo(p[0], p[1]) : g.moveTo(p[0], p[1]))); g.closePath();
      g.strokeStyle = "rgba(74,74,87,0.75)"; g.lineWidth = 1 * dpr; g.stroke();
      if (ov.label) { g.fillStyle = GRAPHITE; g.font = `${12 * dpr}px "Segoe UI", system-ui, sans-serif`; g.fillText(ov.label, P[0][0] + 6 * dpr, P[0][1] + 16 * dpr); }
    } else if (ov.kind === "arrow") {
      const a = this.project(...ov.from), b = this.project(...ov.to), ang = Math.atan2(b[1] - a[1], b[0] - a[0]), h = 10 * dpr;
      g.strokeStyle = ov.color || ACCENT; g.fillStyle = ov.color || ACCENT; g.lineWidth = 2 * dpr; g.lineCap = "round";
      g.beginPath(); g.moveTo(a[0], a[1]); g.lineTo(b[0], b[1]); g.stroke();
      g.beginPath(); g.moveTo(b[0], b[1]); g.lineTo(b[0] - h * Math.cos(ang - 0.4), b[1] - h * Math.sin(ang - 0.4));
      g.lineTo(b[0] - h * Math.cos(ang + 0.4), b[1] - h * Math.sin(ang + 0.4)); g.closePath(); g.fill();
    } else if (ov.kind === "dots" || ov.kind === "rings") {
      const r = (ov.r || 2.5) * dpr;
      for (let i = 0; i < ov.pts.length; i += 3) {
        const p = this.project(ov.pts[i], ov.pts[i + 1], ov.pts[i + 2]);
        g.beginPath(); g.arc(p[0], p[1], r, 0, 2 * Math.PI);
        if (ov.kind === "dots") { g.fillStyle = ov.color || INK; g.fill(); g.lineWidth = 1.5 * dpr; g.strokeStyle = PAPER; g.stroke(); }
        else { g.lineWidth = 1.2 * dpr; g.strokeStyle = ov.color || INK; g.globalAlpha = ov.alpha ?? 0.6; g.stroke(); g.globalAlpha = 1; }
      }
    }
  }
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
//                                                    Depth Image                                                     //
// ================================================================================================================== //
//             The camera's depth image in graphite, dark near and pale far, hatched behind the occluder              //
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// The pixel box around everything worth showing (object and screen), with a margin.
export function depthBox(w, h, ...masks) {
  let x0 = w, y0 = h, x1 = 0, y1 = 0;
  for (const m of masks) for (let i = 0; i < m.length; i++) if (m[i]) {
    const x = i % w, y = (i / w) | 0;
    if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y;
  }
  const pad = 24;
  return [Math.max(0, x0 - pad), Math.max(0, y0 - pad), Math.min(w, x1 + pad), Math.min(h, y1 + pad)];
}

export function drawDepth(canvas, w, h, depth, blocked, box = [0, 0, w, h]) {
  const full = document.createElement("canvas");
  paintDepth(full, w, h, depth, blocked);
  const [x0, y0, x1, y1] = box, bw = x1 - x0, bh = y1 - y0, k = 3;      // drawn 3x, pixels kept sharp
  canvas.width = bw * k; canvas.height = bh * k; canvas.style.aspectRatio = `${bw} / ${bh}`;
  const g = canvas.getContext("2d");
  g.imageSmoothingEnabled = false;
  g.drawImage(full, x0, y0, bw, bh, 0, 0, bw * k, bh * k);
}

function paintDepth(canvas, w, h, depth, blocked) {
  canvas.width = w; canvas.height = h;
  const g = canvas.getContext("2d"), img = g.createImageData(w, h);
  const vals = []; for (let i = 0; i < depth.length; i += 7) if (depth[i]) vals.push(depth[i]);
  vals.sort((a, b) => a - b);
  const lo = vals[Math.floor(vals.length * 0.02)] || 0, hi = vals[Math.floor(vals.length * 0.98)] || 1;
  const near = [22, 22, 29], mid = [104, 104, 116], far = [226, 226, 230], paper = [255, 255, 255];
  for (let i = 0; i < depth.length; i++) {
    let c;
    if (depth[i]) {
      const t = Math.max(0, Math.min(1, (depth[i] - lo) / Math.max(1, hi - lo)));
      c = t < 0.5 ? near.map((v, k) => v + (mid[k] - v) * (t / 0.5)) : mid.map((v, k) => v + (far[k] - v) * ((t - 0.5) / 0.5));
    } else if (blocked && blocked[i]) {
      const x = i % w, y = (i / w) | 0;
      c = (x + y) % 9 === 0 ? [188, 188, 196] : [244, 244, 246];
    } else c = paper;
    img.data[4 * i] = c[0]; img.data[4 * i + 1] = c[1]; img.data[4 * i + 2] = c[2]; img.data[4 * i + 3] = 255;
  }
  g.putImageData(img, 0, 0);
}
