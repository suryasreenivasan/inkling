const $ = id => document.getElementById(id);
const net = Net.create(MODEL), K = MODEL.labels.length, ELSE = K - 1;
const calm = matchMedia("(prefers-reduced-motion: reduce)");
const PAD = 720;
let strokes = [];      // finished and current strokes, in pad units
let marks = [];        // pieces of the drawing with how much each one mattered
let result = null, image = new Float32Array(784);
let picked = null;     // filter chosen in the inside view: { layer, i }
let taught = [];       // [{ name, drawings }]
let source = "";       // what someone else was asked to draw, for examples
let replay = 0, markTimer = 0, queued = false;
let pen = { x: PAD / 2, y: PAD / 2, down: false, shown: false };

const labels = () => [...MODEL.labels, ...taught.map(t => t.name)];
const colour = name => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const percent = v => v > 0 && v < .01 ? "<1%" : Math.round(v * 100) + "%";
const a = word => word === "eyeglasses" ? word : (/^[aeiou]/i.test(word) ? "an " : "a ") + word;

/* Drawing pad */
function trace(g, xs, ys) {
  g.beginPath();
  g.moveTo(xs[0], ys[0]);
  if (xs.length === 1) g.lineTo(xs[0] + .01, ys[0]);
  for (let i = 1; i < xs.length; i++) g.lineTo(xs[i], ys[i]);
  g.stroke();
}
function drawPad() {
  const g = $("pad").getContext("2d");
  g.clearRect(0, 0, PAD, PAD);
  g.lineCap = g.lineJoin = "round";
  const most = Math.max(...marks.map(m => Math.abs(m.effect)), .5);
  g.strokeStyle = colour("--mark");
  // Highlighter goes under the ink. Wider means it mattered more.
  for (const m of marks) if (m.effect > most * .12) {
    g.lineWidth = 18 + 40 * m.effect / most;
    trace(g, m.xs, m.ys);
  }
  g.strokeStyle = colour("--ink"); g.lineWidth = 13;
  for (const [xs, ys] of strokes) trace(g, xs, ys);
  g.strokeStyle = colour("--against"); g.lineWidth = 9; g.setLineDash([.1, 16]);
  for (const m of marks) if (m.effect < -most * .12) trace(g, m.xs.map(x => x + 16), m.ys.map(y => y + 16));
  g.setLineDash([]);
  if (pen.shown) {
    g.lineWidth = 3; g.strokeStyle = colour(pen.down ? "--against" : "--want");
    g.beginPath(); g.arc(pen.x, pen.y, 14, 0, 7); g.stroke();
  }
  $("empty").hidden = strokes.length > 0 || pen.shown;
}

function changed() {
  marks = [];
  clearTimeout(markTimer);
  markTimer = setTimeout(findMarks, 180);
  if (!queued) { queued = true; requestAnimationFrame(() => { queued = false; think(); }); }
}

function big() { // ignore a stray dot, which would be blown up to fill the picture
  const xs = strokes.flatMap(s => s[0]), ys = strokes.flatMap(s => s[1]);
  const span = v => v.reduce((m, x) => Math.max(m, x), -1e9) - v.reduce((m, x) => Math.min(m, x), 1e9);
  return xs.length > 1 && Math.max(span(xs), span(ys)) > 40;
}

function think() {
  if (big()) { image = Ink.raster(Ink.normalise(strokes).strokes); result = net.run(image); }
  else { image = new Float32Array(784); result = null; }
  drawPad(); showGuess(); showInside();
}

/* Which lines mattered: rub out one short piece at a time and guess again. */
function findMarks() {
  if (queued) think(); // on a slow device the frame may not have run yet
  if (!result) return;
  const n = Ink.normalise(strokes), parts = Ink.pieces(n.strokes, 45).slice(0, 90);
  const best = leader(), logit = p => Math.log((p + 1e-6) / (1 - p + 1e-6)), full = logit(result.probs[best]);
  const images = Ink.without(n.strokes, parts);
  marks = parts.map(([xs, ys], i) => ({
    xs: xs.map(x => x / n.k + n.x0), ys: ys.map(y => y / n.k + n.y0),
    effect: full - logit(net.run(images[i]).probs[best])
  }));
  drawPad();
}

/* Guess */
const leader = () => result.probs.indexOf(Math.max(...result.probs));
function buildBars() {
  $("bars").replaceChildren(...labels().map(name => {
    const li = document.createElement("li");
    li.innerHTML = '<span class="name"></span><span class="track"><span class="fill" style="display:block"></span></span><span class="pct">0%</span>';
    li.firstChild.textContent = name;
    return li;
  }));
}
$("ideas").lastElementChild.replaceChildren(...MODEL.labels.slice(0, -1).map(name => {
  const li = document.createElement("li"); li.textContent = name; return li;
}));
function say(el, text) { if (el.textContent !== text) el.textContent = text; }
function showGuess() {
  const names = labels(), best = result ? leader() : -1;
  [...$("bars").children].forEach((li, i) => {
    const p = result ? result.probs[i] : 0;
    li.className = i === best ? "top" : "";
    li.querySelector(".fill").style.transform = `scaleX(${p})`;
    li.lastChild.textContent = percent(p);
  });
  // Before there is a drawing, a list of ideas is more use than a column of zeros.
  $("ideas").hidden = !!result; $("bars").hidden = $("key").hidden = !result;
  let guess = "Waiting for a drawing.", why = "";
  if (result) {
    const p = result.probs[best];
    if (best === ELSE) { guess = "I’m not sure."; why = "This doesn’t look like anything it knows."; }
    else if (p < MODEL.sure) { guess = "I’m not sure."; why = `Closest is ${a(names[best])}, at ${percent(p)}. It only answers above ${percent(MODEL.sure)}.`; }
    else {
      guess = p > .9 ? `That’s ${a(names[best])}.` : `Looks like ${a(names[best])}.`;
      why = "The yellow lines are the ones it would miss most if you erased them.";
    }
    if (source) why = `Someone was asked to draw ${a(source)}. ` + why;
  }
  say($("guess"), guess); say($("why"), why);
}

/* Inside view */
function rgb(name) {
  const h = colour(name); return [1, 3, 5].map(i => parseInt(h.slice(i, i + 2), 16));
}
function paint(canvas, values, w, max, on = "--ink", off = "--paper", neg = "") {
  const g = canvas.getContext("2d"), h = values.length / w, px = g.createImageData(w, h);
  const A = rgb(off), B = rgb(on), C = neg ? rgb(neg) : B;
  canvas.width = w; canvas.height = h;
  values.forEach((v, i) => {
    const t = Math.min(1, Math.abs(v) / (max || 1)), to = v < 0 ? C : B;
    for (let c = 0; c < 3; c++) px.data[i * 4 + c] = A[c] + (to[c] - A[c]) * t;
    px.data[i * 4 + 3] = 255;
  });
  g.putImageData(px, 0, 0);
}
const cells = [[], []];
function buildInside() {
  [["layer1", 12], ["layer2", 24]].forEach(([id, n], layer) => {
    for (let i = 0; i < n; i++) {
      const b = document.createElement("button");
      b.type = "button"; b.setAttribute("aria-pressed", "false");
      b.setAttribute("aria-label", `${layer ? "Second" : "First"} layer filter ${i + 1}`);
      const map = document.createElement("canvas"); map.className = "map";
      if (!layer) { const k = document.createElement("canvas"); k.className = "kernel"; b.append(k); }
      b.append(map);
      b.onclick = () => { picked = picked && picked.layer === layer && picked.i === i ? null : { layer, i }; showInside(); };
      $(id).append(b); cells[layer].push(b);
    }
  });
}
function showInside() {
  [[12, 24], [24, 10]].forEach(([n, size], layer) => {
    const all = result ? result[layer ? "map2" : "map1"] : new Float32Array(n * size * size);
    const max = all.reduce((m, v) => Math.max(m, v), 0);
    cells[layer].forEach((b, i) => {
      paint(b.lastChild, all.subarray(i * size * size, (i + 1) * size * size), size, max);
      b.setAttribute("aria-pressed", !!picked && picked.layer === layer && picked.i === i);
      if (!layer) {
        const k = net.weights.W0.subarray(i * 25, i * 25 + 25);
        paint(b.firstChild, k, 5, Math.max(...k.map(Math.abs)), "--want", "--paper", "--avoid");
      }
    });
  });
  const f = result ? result.features : new Float32Array(64);
  paint($("summary"), f, 64, Math.max(...f));
  showSeen();
}
function showSeen() {
  const c = $("seen"), g = c.getContext("2d"), S = 10, small = document.createElement("canvas");
  paint(small, image, 28, 1);
  c.width = c.height = 280; g.imageSmoothingEnabled = false; g.drawImage(small, 0, 0, 280, 280);
  let text = "28 × 28 pixels: your drawing centred, shrunk and redrawn with the pen width used in training.";
  if (picked && result) {
    // One cell of a map looks at a patch of the input: 5 wide in layer one,
    // 10 wide (moving 2 at a time) in layer two.
    const { layer, i } = picked, size = layer ? 10 : 24, step = layer ? 2 : 1, patch = layer ? 10 : 5;
    const map = result[layer ? "map2" : "map1"].subarray(i * size * size, (i + 1) * size * size);
    const max = Math.max(...map), at = map.indexOf(max);
    if (max > 0) {
      g.fillStyle = colour("--mark");
      map.forEach((v, n) => {
        g.globalAlpha = .75 * v / max;
        g.fillRect(((n % size) * step + (patch - step) / 2) * S, (Math.floor(n / size) * step + (patch - step) / 2) * S, step * S, step * S);
      });
      g.globalAlpha = 1; g.strokeStyle = colour("--against"); g.lineWidth = 3;
      g.strokeRect((at % size) * step * S, Math.floor(at / size) * step * S, patch * S, patch * S);
      text = `${layer ? "Second" : "First"} layer, filter ${i + 1}. Yellow shows where it reacted, and the outlined ${patch} × ${patch} patch is where it reacted most.`;
    } else text = `${layer ? "Second" : "First"} layer, filter ${i + 1} found nothing it reacts to in this drawing.`;
  }
  say($("look"), text);
}

/* Input: mouse, touch and pen */
let active = null;
function point(e) {
  const r = $("pad").getBoundingClientRect(), fit = v => Math.max(0, Math.min(PAD, v));
  return [fit((e.clientX - r.left) * PAD / r.width), fit((e.clientY - r.top) * PAD / r.height)];
}
function own() { stopReplay(); if (source) { source = ""; strokes = []; } }
$("pad").addEventListener("pointerdown", e => {
  if (active !== null || e.button) return;
  own(); active = e.pointerId; $("pad").setPointerCapture(active);
  pen.shown = pen.down = false;
  const [x, y] = point(e); strokes.push([[x], [y]]); changed();
});
$("pad").addEventListener("pointermove", e => {
  if (e.pointerId !== active) return;
  const s = strokes[strokes.length - 1];
  const list = e.getCoalescedEvents ? e.getCoalescedEvents() : [];
  for (const q of list.length ? list : [e]) { const [x, y] = point(q); s[0].push(x); s[1].push(y); }
  changed();
});
for (const type of ["pointerup", "pointercancel"]) $("pad").addEventListener(type, e => { if (e.pointerId === active) active = null; });

$("pad").addEventListener("keydown", e => {
  const move = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[e.key];
  if ((e.ctrlKey || e.metaKey) && e.key === "z") { e.preventDefault(); undo(); return; }
  if (!move && e.key !== " ") return;
  e.preventDefault();
  if (!pen.shown) own();
  pen.shown = true;
  if (move) {
    const d = e.shiftKey ? 6 : 24, fit = v => Math.max(0, Math.min(PAD, v));
    pen.x = fit(pen.x + move[0] * d); pen.y = fit(pen.y + move[1] * d);
    if (pen.down) { const s = strokes[strokes.length - 1]; s[0].push(pen.x); s[1].push(pen.y); changed(); }
  } else if (!e.repeat) {
    pen.down = !pen.down;
    if (pen.down) { strokes.push([[pen.x], [pen.y]]); changed(); }
  }
  drawPad();
});
$("pad").addEventListener("blur", () => { pen.shown = pen.down = false; drawPad(); });

function stopReplay() { cancelAnimationFrame(replay); replay = 0; }
function undo() { stopReplay(); active = null; pen.down = false; strokes.pop(); if (!strokes.length) source = ""; changed(); }
function clear() { stopReplay(); active = null; pen.down = false; strokes = []; source = ""; changed(); }
$("undo").onclick = undo;
$("clear").onclick = clear;

let last = -1;
$("example").onclick = () => {
  clear();
  let n; do n = Math.floor(Math.random() * EXAMPLES.length); while (n === last);
  last = n; source = EXAMPLES[n].label;
  const raw = EXAMPLES[n].strokes, mx = Math.max(...raw.flatMap(s => s[0])), my = Math.max(...raw.flatMap(s => s[1])), k = 2.2;
  const full = raw.map(([xs, ys]) => [xs.map(x => (PAD - mx * k) / 2 + x * k), ys.map(y => (PAD - my * k) / 2 + y * k)]);
  if (calm.matches) { strokes = full; changed(); return; }
  const parts = Ink.pieces(full, 28), total = parts.length, start = performance.now(), time = Math.min(1800, total * 22);
  const owner = []; // which stroke each piece belongs to
  full.forEach((s, i) => Ink.pieces([s], 28).forEach(() => owner.push(i)));
  let shown = 0;
  const tick = now => {
    const want = Math.min(total, Math.ceil((now - start) / time * total));
    for (; shown < want; shown++) {
      const [xs, ys] = parts[shown];
      if (shown && owner[shown] === owner[shown - 1]) { strokes.at(-1)[0].push(...xs.slice(1)); strokes.at(-1)[1].push(...ys.slice(1)); }
      else strokes.push([[...xs], [...ys]]);
    }
    changed();
    replay = shown < total ? requestAnimationFrame(tick) : 0;
  };
  replay = requestAnimationFrame(tick);
};

/* Teaching */
let shots = [];
const MOST = 3;
function thumbs() {
  $("shots").replaceChildren(...shots.map((s, i) => {
    const c = document.createElement("canvas");
    paint(c, Ink.raster(Ink.normalise(s).strokes), 28, 1);
    c.setAttribute("role", "img"); c.setAttribute("aria-label", `Your drawing ${i + 1}`);
    return c;
  }));
  $("learn").disabled = shots.length < 3;
}
$("add").onclick = () => {
  if (!big()) return say($("lesson"), "Draw it on the pad first.");
  if (source) return say($("lesson"), "That one is someone else’s doodle. Draw your own.");
  if (shots.length >= 10) return say($("lesson"), "10 is plenty. Press Teach it.");
  shots.push(strokes.map(([xs, ys]) => [xs.map(Math.round), ys.map(Math.round)]));
  clear(); thumbs();
  say($("lesson"), shots.length < 3 ? `${shots.length} added. ${3 - shots.length} more to go.` : `${shots.length} added. ${shots.length < 5 ? "Ready, though 5 works better." : "Ready."}`);
};
function relearn() {
  net.extra.length = 0;
  if (taught.length) net.extra.push(...Net.teach(Net.lesson(net, MODEL, taught.map(t => t.drawings)), taught.length));
  buildBars();
  $("taught").replaceChildren(...taught.map((t, i) => {
    const li = document.createElement("li"), b = document.createElement("button");
    li.append(`${t.name} (from ${t.drawings.length} drawings)`); b.type = "button"; b.textContent = "Forget";
    b.setAttribute("aria-label", `Forget ${t.name}`);
    b.onclick = () => { taught.splice(i, 1); save(); relearn(); think(); say($("lesson"), `Forgot ${t.name}.`); $("name").focus(); };
    li.append(b); return li;
  }));
}
function save() { try { localStorage.setItem("inkling-taught", JSON.stringify(taught)); } catch { /* private mode: it lasts until the tab closes */ } }
$("teach").onsubmit = e => {
  e.preventDefault();
  const name = $("name").value.trim();
  if (shots.length < 3) return say($("lesson"), "Add at least 3 drawings.");
  if (!name) { $("name").focus(); return say($("lesson"), "Give it a name first."); }
  if (labels().some(l => l.toLowerCase() === name.toLowerCase())) return say($("lesson"), `It already knows ${name}. Pick another name.`);
  if (taught.length >= MOST) return say($("lesson"), `It can hold ${MOST} new things. Forget one first.`);
  say($("lesson"), "Learning…"); $("learn").disabled = true;
  setTimeout(() => {
    taught.push({ name, drawings: shots }); shots = []; $("name").value = "";
    relearn(); save(); thumbs(); think();
    say($("lesson"), `Learned ${name}. Draw one on the pad to test it.`);
  }, 40);
};
function restore() {
  try {
    const list = JSON.parse(localStorage.getItem("inkling-taught") || "[]");
    const good = v => Array.isArray(v) && v.length > 0 && v.every(Number.isFinite);
    taught = list.filter(t => typeof t.name === "string" && Array.isArray(t.drawings) && t.drawings.length >= 3 &&
      t.drawings.every(d => Array.isArray(d) && d.length && d.every(s => good(s[0]) && good(s[1]) && s[0].length === s[1].length))).slice(0, MOST);
  } catch { taught = []; }
}

/* Results table */
function results() {
  const s = MODEL.stats, pc = v => (v * 100).toFixed(1) + "%";
  $("stats").textContent = `On ${s.tested.toLocaleString("en-US")} drawings it had never seen, it picked the right answer ${pc(s.accuracy)} of the time. Rows are what people were asked to draw, and columns are what it guessed.`;
  const t = $("confusion"), names = MODEL.labels;
  t.createCaption().textContent = "Percent of each row";
  const head = t.createTHead().insertRow(); head.append(document.createElement("td"));
  for (const n of names) { const th = document.createElement("th"), sp = document.createElement("span"); th.scope = "col"; sp.textContent = n; th.append(sp); head.append(th); }
  const body = t.createTBody();
  MODEL.confusion.forEach((row, i) => {
    const tr = body.insertRow(), th = document.createElement("th"), sum = row.reduce((x, y) => x + y);
    th.scope = "row"; th.textContent = names[i]; tr.append(th);
    row.forEach((v, j) => {
      const td = tr.insertCell(), p = v / sum;
      td.textContent = p >= .005 ? Math.round(p * 100) : "";
      td.style.background = i === j ? `color-mix(in srgb, var(--mark) ${Math.round(p * 100)}%, var(--paper))`
        : `color-mix(in srgb, var(--against) ${Math.min(70, Math.round(p * 700))}%, var(--paper))`;
    });
  });
}

/* Theme */
function setTheme(dark) {
  document.documentElement.dataset.theme = dark ? "dark" : "light";
  $("theme").textContent = dark ? "Light" : "Dark";
  $("theme").setAttribute("aria-label", `Switch to ${dark ? "light" : "dark"} colours`);
}
const night = matchMedia("(prefers-color-scheme: dark)");
let chosen = null;
try { chosen = localStorage.getItem("inkling-theme"); } catch { /* fine without it */ }
setTheme(chosen ? chosen === "dark" : night.matches);
night.addEventListener("change", e => { if (!chosen) { setTheme(e.matches); drawPad(); showInside(); } });
$("theme").onclick = () => {
  chosen = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
  try { localStorage.setItem("inkling-theme", chosen); } catch { /* fine without it */ }
  setTheme(chosen === "dark"); drawPad(); showInside(); thumbs();
};

restore(); buildInside(); relearn(); results(); think();
