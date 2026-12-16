/* Interactive figures for the shwfs_lab field guide. Plain DOM, SVG and canvas, no libraries.
   These are small teaching models that run in the browser. They show the idea; the measured
   results quoted in the text come from the Python package. */
(function () {
  "use strict";

  const SVGNS = "http://www.w3.org/2000/svg";

  function setAttrs(node, attrs) {
    for (const [k, v] of Object.entries(attrs || {})) {
      if (v === null || v === undefined || v === false) continue;
      if (k === "html") node.innerHTML = v;
      else if (k === "text") node.textContent = v;
      else if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
      else node.setAttribute(k, v === true ? "" : v);
    }
    return node;
  }
  function fill(node, kids) {
    kids.flat(Infinity).forEach((k) => {
      if (k === null || k === undefined || k === false) return;
      node.appendChild(typeof k === "string" ? document.createTextNode(k) : k);
    });
    return node;
  }
  const el = (tag, attrs, ...kids) => fill(setAttrs(document.createElement(tag), attrs), kids);
  const sv = (tag, attrs, ...kids) => fill(setAttrs(document.createElementNS(SVGNS, tag), attrs), kids);
  const svg = (w, h, label) => sv("svg", { viewBox: `0 0 ${w} ${h}`, role: "img", "aria-label": label });
  const clear = (n) => n.replaceChildren();
  const text = (x, y, s, cls = "s-text-sm", anchor = "start") =>
    sv("text", { x, y, class: cls, "text-anchor": anchor, text: s });
  const path = (pts, cls) =>
    sv("path", { d: pts.map((p, i) => (i ? "L" : "M") + p[0].toFixed(1) + " " + p[1].toFixed(1)).join(" "), class: cls });

  function slider(label, min, max, step, value, fmt, onInput) {
    const input = el("input", { type: "range", min, max, step, value, "aria-label": label });
    const out = el("output", { text: fmt(+value) });
    input.addEventListener("input", () => { out.textContent = fmt(+input.value); onInput(+input.value); });
    return el("div", { class: "slider-row" }, el("span", { text: label }), input, out);
  }
  function button(label, onClick, attrs) {
    return el("button", Object.assign({ class: "btn", type: "button", text: label, onclick: onClick }, attrs));
  }
  function toggle(label, onChange) {
    const b = button(label, () => {
      const on = b.getAttribute("aria-pressed") !== "true";
      b.setAttribute("aria-pressed", String(on));
      onChange(on);
    }, { "aria-pressed": "false" });
    return b;
  }
  const controls = (...kids) => el("div", { class: "controls" }, ...kids);
  const readout = () => el("div", { class: "readout", "aria-live": "polite" });

  /* Seeded random numbers, so every figure starts the same way each visit. */
  function rng(seed) {
    let a = seed >>> 0;
    const u = () => {
      a = (a + 0x6d2b79f5) >>> 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
    u.normal = () => Math.sqrt(-2 * Math.log(u() + 1e-12)) * Math.cos(2 * Math.PI * u());
    return u;
  }

  /* A toy turbulent field: many sine waves with large ones strongest (amplitude ~ f^(-4/3)
     per log-spaced ring, which follows the Kolmogorov spectrum's slope). */
  function field(seed, n = 90) {
    const r = rng(seed), waves = [];
    for (let i = 0; i < n; i++) {
      const f = 0.35 * Math.pow(30, i / (n - 1)), th = r() * 2 * Math.PI;
      waves.push({ kx: 2 * Math.PI * f * Math.cos(th), ky: 2 * Math.PI * f * Math.sin(th),
        a: Math.pow(f, -5 / 6) * 0.2, p: r() * 2 * Math.PI });
    }
    return (x, y) => waves.reduce((s, w) => s + w.a * Math.cos(w.kx * x + w.ky * y + w.p), 0);
  }

  /* Paper to blue for positive, paper to red for negative. */
  function colour(v) {
    const t = Math.max(-1, Math.min(1, v)), k = Math.abs(t);
    const base = [250, 250, 250], to = t > 0 ? [43, 76, 242] : [196, 48, 43];
    return base.map((b, i) => Math.round(b + (to[i] - b) * k));
  }
  function canvas(n, px, label) {
    return el("canvas", { width: n, height: n, "aria-label": label, role: "img",
      style: `width:${px}px;max-width:100%;height:auto;image-rendering:pixelated;border:1px solid var(--rule);background:var(--card)` });
  }
  function paint(cv, fn) {
    const ctx = cv.getContext("2d"), n = cv.width, img = ctx.createImageData(n, n);
    for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) {
      const c = fn(i, j), o = 4 * (j * n + i);
      if (c) { img.data[o] = c[0]; img.data[o + 1] = c[1]; img.data[o + 2] = c[2]; img.data[o + 3] = 255; }
    }
    ctx.putImageData(img, 0, 0);
  }
  const row = (...kids) => el("div", { style: "display:flex;gap:18px;flex-wrap:wrap;justify-content:center;align-items:flex-start" }, ...kids);
  const panel = (title, node) => el("div", { style: "text-align:center" }, node, el("div", { class: "mono", style: "font-size:11px;color:var(--muted)", text: title }));

  const figures = {};

  /* ---- the pipeline: a stepper through one frame ------------------------------------- */
  figures.pipeline = function (body) {
    const steps = [
      ["Starlight", "turbulence.py", "A flat wave arrives from far away. Air of uneven temperature delays some parts more than others, so the wave reaching the telescope is wrinkled."],
      ["Lenslets", "wfs.py", "A grid of small lenses cuts the wave into patches. Each makes its own spot on the camera."],
      ["Spots", "centroid.py", "Measure where each spot landed. A spot that moved means that patch of the wave was tilted."],
      ["Slopes", "reconstruct.py", "Tilts of all patches form a list of slopes. Solve for the surface that has those slopes."],
      ["Mirror", "dm.py", "Push a flexible mirror into the opposite shape, so the reflection comes out flat again."],
      ["Loop", "ao_loop.py", "The air has already moved. Measure what is left over and correct again, a thousand times a second."],
    ];
    const W = 960, s = svg(W, 130, "One frame of adaptive optics, six steps");
    const boxes = steps.map((st, i) => {
      const x = 8 + i * 160;
      const g = sv("g", { tabindex: 0, role: "button", style: "cursor:pointer", "aria-label": st[0] },
        sv("rect", { x, y: 36, width: 130, height: 54, rx: 4, class: "s-box" }),
        text(x + 65, 62, st[0], "s-text", "middle"), text(x + 65, 80, st[1], "s-text-sm", "middle"),
        text(x, 26, "0" + (i + 1)));
      if (i < 5) s.appendChild(path([[x + 130, 63], [x + 156, 63]], "s-line"));
      if (i < 5) s.appendChild(path([[x + 150, 59], [x + 156, 63], [x + 150, 67]], "s-line"));
      s.appendChild(g);
      const pick = () => show(i);
      g.addEventListener("click", pick);
      g.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); show(i); } });
      return g;
    });
    s.appendChild(path([[873, 92], [873, 115], [193, 115], [193, 92]], "s-dash"));
    const out = readout();
    let at = 0;
    function show(i) {
      at = (i + steps.length) % steps.length;
      boxes.forEach((g, k) => g.querySelector("rect").setAttribute("class", k === at ? "s-box-soft" : "s-box"));
      out.innerHTML = `<span class="tag">step ${at + 1} of 6 · ${steps[at][1]}</span>${steps[at][2]}`;
    }
    fill(body, [s, controls(button("← Prev", () => show(at - 1)), button("Next →", () => show(at + 1))), out]);
    show(0);
  };

  /* ---- wavefront and image ----------------------------------------------------------- */
  figures.wave = function (body) {
    const f = field(3);
    const s = svg(960, 250, "A flat wave becomes wrinkled in turbulent air and focuses to a blurred spot");
    const g = sv("g");
    s.appendChild(g);
    const out = readout();
    function draw(k) {
      clear(g);
      for (let w = 0; w < 7; w++) {
        const x = 40 + w * 70, bend = k * Math.max(0, Math.min(1, (w - 1) / 3));
        const pts = [];
        for (let y = 40; y <= 200; y += 4) pts.push([x + bend * 14 * f(y / 90, 0.3), y]);
        g.appendChild(path(pts, "s-line"));
      }
      g.appendChild(sv("rect", { x: 150, y: 24, width: 130, height: 192, rx: 4, class: "s-faint" }));
      g.appendChild(text(215, 236, "TURBULENT AIR", "s-text-sm", "middle"));
      g.appendChild(text(40, 236, "FLAT", "s-text-sm", "middle"));
      g.appendChild(sv("path", { d: "M 530 36 Q 556 120 530 204 Q 504 120 530 36", class: "s-box" }));
      g.appendChild(text(530, 236, "LENS", "s-text-sm", "middle"));
      g.appendChild(path([[800, 40], [800, 200]], "s-line"));
      g.appendChild(text(800, 236, "IMAGE", "s-text-sm", "middle"));
      for (let i = 0; i <= 8; i++) {
        const y = 48 + i * 18, miss = k * 34 * (f(y / 40, 1.7));
        g.appendChild(path([[530, y], [800, 120 + miss]], "s-faint"));
        g.appendChild(sv("circle", { cx: 800, cy: 120 + miss, r: 2.5, class: "s-fill" }));
      }
      out.innerHTML = k === 0
        ? '<span class="tag">no turbulence</span>Every ray meets at one point. A star looks as sharp as the telescope allows.'
        : '<span class="tag">turbulence on</span>Each part of the wave is tilted differently, so the rays land in different places. The star is a smeared blob.';
    }
    fill(body, [s, slider("turbulence", 0, 1, 0.05, 0.6, (v) => v.toFixed(2), draw), out]);
    draw(0.6);
  };

  /* ---- phase screen with frozen flow -------------------------------------------------- */
  figures.screen = function (body) {
    const f = field(11), N = 120;
    const cv = canvas(N, 320, "A patch of turbulent phase seen through a round telescope pupil");
    let r0 = 12, t = 0;
    const out = readout();
    function draw() {
      const k = Math.pow(12 / r0, 5 / 6);
      paint(cv, (i, j) => {
        const x = i / N - 0.5, y = j / N - 0.5;
        return x * x + y * y > 0.25 ? null : colour(f(2 * x - t * 0.02, 2 * y) * k * 1.3);
      });
      const rms = Math.sqrt(1.03 * Math.pow(100 / r0, 5 / 3));
      out.innerHTML = `<span class="tag">D = 1 m, r0 = ${r0} cm, t = ${t} ms at 10 m/s</span>` +
        `Kolmogorov theory: about ${rms.toFixed(1)} rad RMS of wrinkle across the pupil (piston removed). ` +
        `The pattern has slid ${t} cm downwind without changing.`;
    }
    fill(body, [row(cv),
      slider("r0 [cm]", 5, 30, 1, 12, (v) => String(v), (v) => { r0 = v; draw(); }),
      slider("time [ms]", 0, 100, 1, 0, (v) => String(v), (v) => { t = v; draw(); }), out]);
    draw();
  };

  /* ---- lenslet array side view -------------------------------------------------------- */
  figures.lenslets = function (body) {
    const s = svg(960, 290, "Tilted pieces of wavefront move the spots behind each lenslet");
    const g = sv("g");
    s.appendChild(g);
    const out = readout(), f = field(5);
    let tilt = 0.5, wrinkle = 0.5;
    const n = 6, h = 40, top = 25;
    function draw() {
      clear(g);
      const phi = (y) => tilt * (y - 145) * 0.22 + wrinkle * 16 * f(y / 110, 0.4);
      const pts = [];
      for (let y = top; y <= top + n * h; y += 4) pts.push([150 + phi(y), y]);
      g.appendChild(path(pts, "s-line"));
      let first = 0;
      for (let i = 0; i < n; i++) {
        const y0 = top + i * h, mid = y0 + h / 2;
        const slope = (phi(y0 + h) - phi(y0)) / h;
        const spot = mid - slope * 230;
        const cy = Math.max(y0 + 3, Math.min(y0 + h - 3, spot));
        if (i === 0) first = spot - mid;
        g.appendChild(sv("path", { d: `M 420 ${y0 + 2} Q 436 ${mid} 420 ${y0 + h - 2} Q 404 ${mid} 420 ${y0 + 2}`, class: "s-box" }));
        g.appendChild(path([[420, mid], [690, cy]], "s-faint"));
        g.appendChild(path([[682, mid], [698, mid]], "s-faint"));
        g.appendChild(path([[690, y0], [690, y0 + h]], "s-line"));
        g.appendChild(path([[684, y0], [696, y0]], "s-line"));
        g.appendChild(sv("circle", { cx: 690, cy, r: 4.5, class: "s-fill" }));
      }
      g.appendChild(text(150, 285, "WAVEFRONT", "s-text-sm", "middle"));
      g.appendChild(text(420, 285, "LENSLETS", "s-text-sm", "middle"));
      g.appendChild(text(690, 285, "CAMERA", "s-text-sm", "middle"));
      g.appendChild(text(720, 45, "tick = where a flat wave lands"));
      g.appendChild(text(720, 65, "dot = where this wave lands"));
      out.innerHTML = `<span class="tag">top lenslet</span>Spot moved ${first.toFixed(1)} units. ` +
        "Its distance from the tick is proportional to the average tilt of the wave across that lenslet.";
    }
    fill(body, [s,
      slider("overall tilt", -1, 1, 0.05, 0.5, (v) => v.toFixed(2), (v) => { tilt = v; draw(); }),
      slider("wrinkles", 0, 1, 0.05, 0.5, (v) => v.toFixed(2), (v) => { wrinkle = v; draw(); }), out]);
    draw();
  };

  /* ---- centroiding ------------------------------------------------------------------- */
  figures.centroid = function (body) {
    const N = 16, cv = canvas(N, 256, "One noisy spot image of 16 by 16 pixels");
    let photons = 300, sx = 1.6, sy = -0.8, noise = 1.5, seed = 1;
    const out = readout();
    function draw() {
      const g = rng(seed * 101), cx = 7.5 + sx, cy = 7.5 + sy, img = [];
      let tot = 0;
      for (let j = 0; j < N; j++) for (let i = 0; i < N; i++) {
        const v = Math.exp(-((i - cx) ** 2 + (j - cy) ** 2) / (2 * 1.1 ** 2));
        img.push(v); tot += v;
      }
      for (let k = 0; k < img.length; k++) {
        const mean = photons * img[k] / tot;
        img[k] = mean + Math.sqrt(mean) * g.normal() + noise * g.normal();
      }
      const max = Math.max(...img);
      const cog = (thr) => {
        let t = 0, x = 0, y = 0;
        img.forEach((v, k) => {
          const w = thr === null ? v : Math.max(0, v - thr);
          t += w; x += w * (k % N); y += w * Math.floor(k / N);
        });
        return [x / t, y / t];
      };
      const plain = cog(null), th = cog(0.15 * max);
      paint(cv, (i, j) => colour(Math.max(0, img[j * N + i] / max)));
      const ctx = cv.getContext("2d");
      const err = (p) => Math.hypot(p[0] - cx, p[1] - cy).toFixed(2);
      ctx.fillStyle = "#111113"; ctx.fillRect(Math.round(th[0]), Math.round(th[1]), 1, 1);
      out.innerHTML = `<span class="tag">error in pixels</span>Plain centre of gravity: <b>${err(plain)}</b>. ` +
        `With threshold (black pixel): <b>${err(th)}</b>. Fewer photons make both worse, plain first, ` +
        "because noise far from the spot has a long lever arm.";
    }
    fill(body, [row(cv),
      slider("photons", 30, 3000, 10, 300, (v) => String(v), (v) => { photons = v; draw(); }),
      slider("read noise", 0, 5, 0.25, 1.5, (v) => v.toFixed(2), (v) => { noise = v; draw(); }),
      slider("true x shift", -4, 4, 0.1, 1.6, (v) => v.toFixed(1), (v) => { sx = v; draw(); }),
      controls(button("New noise", () => { seed++; draw(); })), out]);
    draw();
  };

  /* ---- Zernike modes ------------------------------------------------------------------ */
  figures.zernike = function (body) {
    const modes = [
      ["tip", (p, t) => 2 * p * Math.cos(t)], ["tilt", (p, t) => 2 * p * Math.sin(t)],
      ["defocus", (p) => Math.sqrt(3) * (2 * p * p - 1)],
      ["astigmatism", (p, t) => Math.sqrt(6) * p * p * Math.cos(2 * t)],
      ["coma", (p, t) => Math.sqrt(8) * (3 * p * p * p - 2 * p) * Math.cos(t)],
      ["spherical", (p) => Math.sqrt(5) * (6 * p ** 4 - 6 * p * p + 1)],
    ];
    const amp = [0.4, 0, 0.5, 0, 0.3, 0], N = 120;
    const cv = canvas(N, 300, "A wavefront built from Zernike modes");
    const out = readout();
    function draw() {
      paint(cv, (i, j) => {
        const x = (i + 0.5) / N * 2 - 1, y = (j + 0.5) / N * 2 - 1, p = Math.hypot(x, y), t = Math.atan2(y, x);
        return p > 1 ? null : colour(modes.reduce((s, m, k) => s + amp[k] * m[1](p, t), 0) / 2);
      });
      const rms = Math.hypot(...amp);
      out.innerHTML = `<span class="tag">root sum of squares</span>RMS wrinkle = ${rms.toFixed(2)} rad. ` +
        "Because the modes are orthonormal, the total is just the Pythagorean sum of the sliders.";
    }
    const sliders = modes.map((m, k) =>
      slider(m[0], -1, 1, 0.05, amp[k], (v) => v.toFixed(2), (v) => { amp[k] = v; draw(); }));
    fill(body, [row(cv), sliders, out]);
    draw();
  };

  /* ---- reconstruction in one dimension ------------------------------------------------- */
  figures.integrate = function (body) {
    const s = svg(960, 270, "Slopes are integrated back into a wavefront");
    const g = sv("g");
    s.appendChild(g);
    const out = readout(), f = field(21), N = 16;
    let noise = 0.1, smooth = false, seed = 1;
    function draw() {
      clear(g);
      const r = rng(seed * 7);
      const truth = Array.from({ length: N + 1 }, (_, i) => f(i / 9, 0.2));
      let slopes = Array.from({ length: N }, (_, i) => truth[i + 1] - truth[i] + noise * r.normal() * 0.5);
      if (smooth) slopes = slopes.map((v, i) => ((slopes[i - 1] ?? v) + 2 * v + (slopes[i + 1] ?? v)) / 4);
      const rec = [0];
      slopes.forEach((d) => rec.push(rec[rec.length - 1] + d));
      const mean = (a) => a.reduce((x, y) => x + y, 0) / a.length;
      const mt = mean(truth), mr = mean(rec), X = (i) => 40 + i * 55, Y = (v) => 100 - v * 55;
      g.appendChild(path(truth.map((v, i) => [X(i), Y(v - mt)]), "s-dash"));
      g.appendChild(path(rec.map((v, i) => [X(i), Y(v - mr)]), "s-line"));
      rec.forEach((v, i) => g.appendChild(sv("circle", { cx: X(i), cy: Y(v - mr), r: 3.5, class: "s-node" })));
      slopes.forEach((d, i) => g.appendChild(sv("rect", { x: X(i) + 14, width: 26, y: d > 0 ? 225 - d * 70 : 225, height: Math.abs(d * 70), class: "s-fill-soft" })));
      g.appendChild(path([[40, 225], [920, 225]], "s-faint"));
      g.appendChild(text(40, 265, "MEASURED SLOPES"));
      g.appendChild(text(920, 20, "dashed = true wave, solid = rebuilt", "s-text-sm", "end"));
      const err = Math.sqrt(mean(rec.map((v, i) => (v - mr - truth[i] + mt) ** 2)));
      out.innerHTML = `<span class="tag">error ${err.toFixed(3)} rad</span>Each rebuilt point adds up all the slopes before it, so noise accumulates. ` +
        "Real reconstructors solve for every point at once, using every neighbour, which averages the noise down. The overall height (piston) cannot be known from slopes.";
    }
    fill(body, [s,
      slider("slope noise", 0, 1, 0.02, 0.1, (v) => v.toFixed(2), (v) => { noise = v; draw(); }),
      controls(button("New noise", () => { seed++; draw(); }), toggle("Smooth slopes", (on) => { smooth = on; draw(); })), out]);
    draw();
  };

  /* ---- sky numbers -------------------------------------------------------------------- */
  figures.sky = function (body) {
    let r0 = 12, v = 10;
    const out = readout();
    function draw() {
      const m = r0 / 100;
      const seeing = 0.98 * 500e-9 / m * 206265, tau = 0.314 * m / v * 1000, fg = 0.427 * v / m;
      out.innerHTML = '<span class="tag">at 500 nm, single layer</span>' +
        `Seeing = 0.98 λ / r0 = <b>${seeing.toFixed(2)} arcsec</b><br>` +
        `Coherence time = 0.314 r0 / v = <b>${tau.toFixed(1)} ms</b><br>` +
        `Greenwood frequency = 0.427 v / r0 = <b>${fg.toFixed(0)} Hz</b>`;
    }
    fill(body, [
      slider("r0 [cm]", 5, 30, 1, 12, (x) => String(x), (x) => { r0 = x; draw(); }),
      slider("wind [m/s]", 1, 30, 1, 10, (x) => String(x), (x) => { v = x; draw(); }), out]);
    draw();
  };

  /* ---- the control loop ---------------------------------------------------------------- */
  figures.loop = function (body) {
    const s = svg(960, 260, "Disturbance and what is left after correction");
    const g = sv("g");
    s.appendChild(g);
    const out = readout();
    let gain = 0.5, lat = 2, speed = 1, wrong = false;
    function draw() {
      clear(g);
      const N = 200, d = [], u = [0, 0, 0, 0], res = [];
      for (let k = 0; k < N; k++) {
        const t = k * speed;
        d.push(Math.sin(t / 17) + 0.45 * Math.sin(t / 5.3 + 1));
        const applied = u[u.length - lat];
        const e = d[k] + applied;
        res.push(e);
        u.push(0.99 * u[u.length - 1] - (wrong ? -1 : 1) * gain * e);
      }
      const X = (k) => 20 + k * 4.6, Y = (v) => 130 - Math.max(-2.3, Math.min(2.3, v)) * 52;
      g.appendChild(path([[20, 130], [940, 130]], "s-faint"));
      g.appendChild(path(d.map((v, k) => [X(k), Y(v)]), "s-dash"));
      const big = res.some((v) => Math.abs(v) > 3);
      g.appendChild(path(res.map((v, k) => [X(k), Y(v)]), big ? "s-red" : "s-line"));
      g.appendChild(text(940, 20, "dashed = turbulence, solid = what is left", "s-text-sm", "end"));
      const rms = (a) => Math.sqrt(a.slice(40).reduce((x, y) => x + y * y, 0) / (a.length - 40));
      out.innerHTML = big
        ? '<span class="tag" style="color:var(--red)">unstable</span>The correction arrives so late, or with the wrong sign, that it adds to the error. Each round makes it bigger.'
        : `<span class="tag">residual ${(100 * rms(res) / rms(d)).toFixed(0)}% of the disturbance</span>More gain follows faster changes, until the delay makes it overshoot.`;
    }
    fill(body, [s,
      slider("gain", 0.05, 1.5, 0.05, 0.5, (v) => v.toFixed(2), (v) => { gain = v; draw(); }),
      slider("delay [frames]", 1, 4, 1, 2, (v) => String(v), (v) => { lat = v; draw(); }),
      slider("wind speed", 0.2, 4, 0.1, 1, (v) => v.toFixed(1), (v) => { speed = v; draw(); }),
      controls(toggle("Bug: flip the sign", (on) => { wrong = on; draw(); })), out]);
    draw();
  };

  /* ---- pick a result ------------------------------------------------------------------- */
  figures.results = function (body) {
    const names = ["integrator", "no prediction", "linear, all winds", "linear, this wind", "linear conv", "CNN"];
    const cases = [["5 m/s", [0.869, 0.868, 0.879, 0.857, 0.880, 0.885]], ["10 m/s", [0.806, 0.791, 0.842, 0.803, 0.847, 0.866]],
      ["20 m/s", [0.502, 0.562, 0.714, 0.782, 0.740, 0.828]], ["30 m/s", [0.234, 0.363, 0.457, 0.802, 0.498, 0.653]],
      ["20 m/s, noisy", [0.467, 0.534, 0.602, 0.661, 0.640, 0.712]]];
    const notes = ["Little to predict: the air barely moves in 2 ms, so all methods are close.",
      "The CNN is slightly ahead.", "Delay matters now. Prediction raises Strehl a lot.",
      "Faster than anything the CNN was trained on. The linear filter fitted for this wind wins clearly.",
      "Five times more sensor noise. The CNN is still ahead."];
    const s = svg(960, 230, "Strehl ratio of six controllers");
    const g = sv("g");
    s.appendChild(g);
    const out = readout();
    const buttons = cases.map((c, i) => button(c[0], () => show(i)));
    function show(i) {
      clear(g);
      buttons.forEach((b, k) => b.setAttribute("aria-pressed", String(k === i)));
      const vals = cases[i][1], best = Math.max(...vals);
      vals.forEach((v, k) => {
        g.appendChild(text(190, 30 + k * 34, names[k], "s-text", "end"));
        g.appendChild(sv("rect", { x: 200, y: 16 + k * 34, width: v * 660, height: 20, class: v === best ? "s-fill" : "s-fill-soft" }));
        g.appendChild(text(208 + v * 660, 30 + k * 34, v.toFixed(3), "s-text"));
      });
      out.innerHTML = `<span class="tag">Strehl, measured by the Python code</span>${notes[i]}`;
    }
    fill(body, [controls(buttons), s, out]);
    show(2);
  };

  document.querySelectorAll("[data-fig]").forEach((fig) => {
    const name = fig.getAttribute("data-fig");
    const body = fig.querySelector(".fig-body");
    try {
      if (figures[name]) figures[name](body);
      body.querySelectorAll(":scope > svg").forEach((s) => {
        const wrap = el("div", { class: "fig-scroll" });
        s.replaceWith(wrap);
        wrap.appendChild(s);
      });
    } catch (err) {
      body.textContent = "This figure failed to load.";
      console.error(name, err);
    }
  });
})();
