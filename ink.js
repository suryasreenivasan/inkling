// Pen strokes -> the same kind of 28x28 picture the network was trained on.
// A stroke is [xs, ys]. This mirrors dev/raster.py line for line.
const Ink = (() => {
  const SIDE = 28, SUB = 4, N = SIDE * SUB;
  const SCALE = SIDE / (256 + 16 * 2 + 16), RADIUS = 8 * SCALE;

  // Drop points that sit within `eps` of a straight line (Ramer-Douglas-Peucker).
  function simplify(xs, ys, eps) {
    const keep = new Uint8Array(xs.length);
    keep[0] = keep[xs.length - 1] = 1;
    const todo = [[0, xs.length - 1]];
    while (todo.length) {
      const [a, b] = todo.pop();
      const dx = xs[b] - xs[a], dy = ys[b] - ys[a], L = dx * dx + dy * dy;
      let far = eps * eps, at = -1;
      for (let i = a + 1; i < b; i++) {
        const t = L ? Math.max(0, Math.min(1, ((xs[i] - xs[a]) * dx + (ys[i] - ys[a]) * dy) / L)) : 0;
        const d = (xs[i] - xs[a] - t * dx) ** 2 + (ys[i] - ys[a] - t * dy) ** 2;
        if (d > far) { far = d; at = i; }
      }
      if (at > 0) { keep[at] = 1; todo.push([a, at], [at, b]); }
    }
    const pick = v => v.filter((_, i) => keep[i]);
    return [pick(xs), pick(ys)];
  }

  // What Quick, Draw! did to every drawing: move it to the corner, scale the
  // longest side to 255, round, and simplify.
  function normalise(strokes) {
    let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
    for (const [xs, ys] of strokes) for (let i = 0; i < xs.length; i++) {
      x0 = Math.min(x0, xs[i]); x1 = Math.max(x1, xs[i]);
      y0 = Math.min(y0, ys[i]); y1 = Math.max(y1, ys[i]);
    }
    const k = 255 / Math.max(x1 - x0, y1 - y0, 1e-9);
    const out = strokes.map(([xs, ys]) => simplify(
      xs.map(x => Math.round((x - x0) * k)), ys.map(y => Math.round((y - y0) * k)), 2));
    return { strokes: out, x0, y0, k };
  }

  function frame(strokes) {
    let mx = 0, my = 0;
    for (const [xs, ys] of strokes) { mx = Math.max(mx, ...xs); my = Math.max(my, ...ys); }
    return [mx, my];
  }

  // Mark every dot (a quarter of a pixel wide) the pen would cover.
  function dots([xs, ys], [mx, my], hit) {
    const px = xs.map(x => (x + (256 - mx) / 2 + 24) * SCALE);
    const py = ys.map(y => (y + (256 - my) / 2 + 24) * SCALE);
    for (let i = 0; i < Math.max(1, px.length - 1); i++) {
      const j = Math.min(i + 1, px.length - 1);
      const dx = px[j] - px[i], dy = py[j] - py[i], L = dx * dx + dy * dy;
      const lo = v => Math.max(0, Math.floor((v - RADIUS) * SUB)), hi = v => Math.min(N - 1, Math.ceil((v + RADIUS) * SUB));
      for (let r = lo(Math.min(py[i], py[j])); r <= hi(Math.max(py[i], py[j])); r++) {
        const Y = (r + 0.5) / SUB;
        for (let c = lo(Math.min(px[i], px[j])); c <= hi(Math.max(px[i], px[j])); c++) {
          const X = (c + 0.5) / SUB;
          const t = L ? Math.max(0, Math.min(1, ((X - px[i]) * dx + (Y - py[i]) * dy) / L)) : 0;
          if ((X - px[i] - t * dx) ** 2 + (Y - py[i] - t * dy) ** 2 <= RADIUS * RADIUS) hit[r * N + c] = 1;
        }
      }
    }
    return hit;
  }

  function shrink(hit) {
    const out = new Float32Array(SIDE * SIDE);
    for (let r = 0; r < N; r++) for (let c = 0; c < N; c++)
      if (hit[r * N + c]) out[(r >> 2) * SIDE + (c >> 2)] += 1 / (SUB * SUB);
    return out;
  }

  function raster(strokes) {
    const hit = new Uint8Array(N * N), f = frame(strokes);
    for (const s of strokes) dots(s, f, hit);
    return shrink(hit);
  }

  // Cut strokes into short pieces, `len` long on the 255 scale.
  function pieces(strokes, len) {
    const out = [];
    for (const [xs, ys] of strokes) {
      let px = [xs[0]], py = [ys[0]], room = len;
      for (let i = 1; i < xs.length; i++) {
        let ax = xs[i - 1], ay = ys[i - 1], d = Math.hypot(xs[i] - ax, ys[i] - ay);
        while (d > room) {
          ax += (xs[i] - ax) * room / d; ay += (ys[i] - ay) * room / d; d -= room;
          px.push(ax); py.push(ay); out.push([px, py]);
          px = [ax]; py = [ay]; room = len;
        }
        px.push(xs[i]); py.push(ys[i]); room -= d;
      }
      if (px.length > 1 || xs.length === 1) out.push([px, py]);
    }
    return out;
  }

  // For each piece, the picture with only that piece rubbed out.
  function without(strokes, parts) {
    const f = frame(strokes), count = new Uint16Array(N * N);
    const hits = parts.map(p => dots(p, f, new Uint8Array(N * N)));
    for (const h of hits) for (let i = 0; i < h.length; i++) count[i] += h[i];
    return hits.map(h => shrink(count.map((c, i) => c > h[i] ? 1 : 0)));
  }

  return { normalise, raster, pieces, without, simplify };
})();
