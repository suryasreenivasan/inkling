// The network, in plain JavaScript. Same layers as dev/net.py:
// 28x28 -> 12 filters 5x5 -> shrink -> 24 filters 3x3 -> shrink -> 64 -> scores
const Net = (() => {
  function floats(text) {
    const raw = atob(text), bytes = new Uint8Array(raw.length);
    for (let i = 0; i < raw.length; i++) bytes[i] = raw.charCodeAt(i);
    return new Float32Array(bytes.buffer);
  }

  // Slide `cout` filters over the picture, then ReLU (negative answers become 0).
  function conv(x, cin, size, W, b, k) {
    const cout = b.length, o = size - k + 1, out = new Float32Array(cout * o * o);
    for (let f = 0; f < cout; f++) for (let r = 0; r < o; r++) for (let c = 0; c < o; c++) {
      let sum = b[f], w = f * cin * k * k;
      for (let ch = 0; ch < cin; ch++) for (let i = 0; i < k; i++) {
        let at = (ch * size + r + i) * size + c;
        for (let j = 0; j < k; j++) sum += W[w++] * x[at++];
      }
      if (sum > 0) out[(f * o + r) * o + c] = sum;
    }
    return out;
  }

  // Keep the largest value in each 2x2 block.
  function pool(x, ch, size) {
    const o = size / 2, out = new Float32Array(ch * o * o);
    for (let f = 0; f < ch; f++) for (let r = 0; r < o; r++) for (let c = 0; c < o; c++) {
      const a = (f * size + 2 * r) * size + 2 * c;
      out[(f * o + r) * o + c] = Math.max(x[a], x[a + 1], x[a + size], x[a + size + 1]);
    }
    return out;
  }

  function dense(x, W, b) {
    const out = new Float32Array(b.length);
    for (let i = 0, w = 0; i < b.length; i++) {
      let sum = b[i];
      for (let j = 0; j < x.length; j++) sum += W[w++] * x[j];
      out[i] = sum;
    }
    return out;
  }

  function softmax(z) {
    const top = Math.max(...z), e = Array.from(z, v => Math.exp(v - top)), sum = e.reduce((a, b) => a + b);
    return e.map(v => v / sum);
  }

  function create(model) {
    const w = {};
    for (const name in model.weights) w[name] = floats(model.weights[name]);
    const extra = []; // rows added by teaching: { w: 64 numbers, b }

    function head(f) {
      const z = Array.from(dense(f, w.W3, w.b3));
      for (const row of extra) z.push(score(row, f));
      return z;
    }
    function run(image) {
      const map1 = conv(image, 1, 28, w.W0, w.b0, 5);
      const map2 = conv(pool(map1, 12, 24), 12, 12, w.W1, w.b1, 3);
      const features = dense(pool(map2, 24, 10), w.W2, w.b2).map(v => Math.max(0, v));
      const scores = head(features);
      return { map1, map2, features, scores, probs: softmax(scores) };
    }
    return { run, head, extra, weights: w };
  }

  function score(row, f) {
    let s = row.b;
    for (let j = 0; j < f.length; j++) s += row.w[j] * f[j];
    return s;
  }

  // Loss and gradient for the taught rows only. Everything learned from
  // Quick, Draw! stays frozen, so its scores (`old`) never change.
  function headGradient(rows, data, pull) {
    const g = rows.map(() => ({ w: new Float64Array(64), b: 0 }));
    let loss = 0, total = 0;
    for (const d of data) {
      const p = softmax([...d.old, ...rows.map(r => score(r, d.f))]);
      loss -= d.weight * Math.log(p[d.y] + 1e-12); total += d.weight;
      rows.forEach((_, i) => {
        const k = d.old.length + i, err = d.weight * (p[k] - (d.y === k ? 1 : 0));
        for (let j = 0; j < 64; j++) g[i].w[j] += err * d.f[j];
        g[i].b += err;
      });
    }
    // `pull` gently drags weights toward zero, which matters with so few examples.
    rows.forEach((r, i) => {
      for (let j = 0; j < 64; j++) { g[i].w[j] = g[i].w[j] / total + pull * r.w[j]; loss += total * pull * r.w[j] ** 2 / 2; }
      g[i].b /= total;
    });
    return { loss: loss / total, g };
  }

  function teach(data, count, steps = 250, pull = 0.001) {
    const rows = Array.from({ length: count }, () => ({ w: new Float64Array(64), b: 0 }));
    const m = rows.map(() => new Float64Array(65)), v = rows.map(() => new Float64Array(65));
    for (let t = 1; t <= steps; t++) {
      const { g } = headGradient(rows, data, pull);
      rows.forEach((r, i) => {
        for (let j = 0; j < 65; j++) { // Adam
          const d = j < 64 ? g[i].w[j] : g[i].b;
          m[i][j] += 0.1 * (d - m[i][j]); v[i][j] += 0.001 * (d * d - v[i][j]);
          const step = 0.03 * (m[i][j] / (1 - 0.9 ** t)) / (Math.sqrt(v[i][j] / (1 - 0.999 ** t)) + 1e-8);
          if (j < 64) r.w[j] -= step; else r.b -= step;
        }
      });
    }
    return rows;
  }

  // Slightly turned and squashed copies, so five drawings go further.
  function variants(strokes) {
    const out = [strokes];
    for (const [turn, squash] of [[.12, 1], [-.12, 1], [0, .85], [0, 1.18], [.2, .92], [-.2, 1.08]]) {
      const c = Math.cos(turn), s = Math.sin(turn);
      out.push(strokes.map(([xs, ys]) => [
        xs.map((x, i) => (x * c - ys[i] * s) * squash), xs.map((x, i) => x * s + ys[i] * c)]));
    }
    return out;
  }

  // sets: one list of drawings per new category.
  function lesson(net, model, sets, weight = 2) {
    const base = model.labels.length, data = [];
    const bytes = Uint8Array.from(atob(model.bank), c => c.charCodeAt(0));
    const old = f => Array.from(dense(f, net.weights.W3, net.weights.b3));
    for (let n = 0; n < bytes.length / 64; n++) {
      const f = Float32Array.from(bytes.subarray(n * 64, n * 64 + 64), v => v * model.bankScale);
      data.push({ f, old: old(f), y: Math.floor(n / model.bankEach), weight: 1 });
    }
    sets.forEach((drawings, i) => {
      const all = drawings.flatMap(variants);
      for (const d of all) {
        const f = net.run(Ink.raster(Ink.normalise(d).strokes)).features;
        data.push({ f, old: old(f), y: base + i, weight: weight * model.bankEach / all.length });
      }
    });
    return data;
  }

  return { create, softmax, teach, lesson, headGradient };
})();
