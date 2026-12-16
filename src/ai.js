// The computer player: look-ahead search (alpha-beta) that asks a neural network
// how good the final positions are. Needs engine.js.

// ---- small neural network ----
function makeNet(json) {
  const L = json.layers.map(l => ({ n: l.b.length, m: l.w[0].length, w: Float32Array.from(l.w.flat()), b: Float32Array.from(l.b) }));
  const first = L[0], cols = new Float32Array(first.w.length);      // input layer by columns: most inputs are 0
  for (let i = 0; i < first.n; i++) for (let j = 0; j < first.m; j++) cols[j * first.n + i] = first.w[i * first.m + j];
  const out = L.map(l => new Float32Array(l.n));
  return { L, cols, out, size: first.n };
}
const addCol = (a, cols, n, j, x) => { for (let i = 0, o = j * n; i < n; i++) a[i] += x * cols[o + i]; };
function finish(net) {                                             // all layers after the first
  for (let k = 1; k < net.L.length; k++) {
    const l = net.L[k], x = net.out[k - 1], y = net.out[k];
    for (let i = 0; i < l.n; i++) {
      let s = l.b[i];
      for (let j = 0, o = i * l.m; j < l.m; j++) if (x[j] > 0) s += x[j] * l.w[o + j];     // ReLU
      y[i] = s;
    }
  }
  return net.out[net.L.length - 1];
}

// How good is position s for the player to move? -1 = lost, +1 = won
function netValue(net, s) {
  const a = net.out[0], n = net.size, c = net.cols, base = s[22] * 9, me = s[22];
  a.set(net.L[0].b);
  for (let i = 0; i < 18; i++) {
    const h = base + i > 17 ? base + i - 18 : base + i, x = s[h];
    if (x) addCol(a, c, n, i, x / 12);
    if (x < 3) addCol(a, c, n, 18 + 18 * x + i, 1);
    if (x & 1) addCol(a, c, n, 72 + i, 1);
    if (h === s[20] || h === s[21]) addCol(a, c, n, 90 + i, 1);
  }
  addCol(a, c, n, 108, s[18 + me] / 82);
  addCol(a, c, n, 109, s[19 - me] / 82);
  return Math.tanh(finish(net)[0]);
}

// The simple hand-written judge, used as a sparring partner
function simpleValue(_, s) {
  const me = s[22];
  return Math.tanh((s[18 + me] - s[19 - me] + 12 * ((s[20 + me] >= 0) - (s[21 - me] >= 0))) / 40);
}

// ---- search ----
function finalValue(s) {                                           // game over, for the player in s[22]
  const d = s[18 + s[22]] - s[19 - s[22]];
  return d === 0 ? 0 : Math.sign(d) * (1 + Math.abs(d) / 200);
}

function makeSearch(net, judge = netValue) {
  const stack = Array.from({ length: 64 }, () => new Int16Array(24));
  const zob = new Map(); let nodes = 0, ticks = 0, deadline = 0, rootDepth = 0;
  const key = s => String.fromCharCode.apply(null, s.map(x => x + 1));
  const STOP = { stop: true };

  function order(s, first) {
    const me = s[22], list = [];
    for (let i = 0; i < 9; i++) {
      const st = s[me * 9 + i]; if (!st) continue;
      const sow = st === 1 ? 1 : st - 1, last = (me * 9 + i + sow) % 18;
      let p = i / 10;
      if ((last >= 9 ? 1 : 0) !== me && last !== s[20 + me]) {
        const c = s[last] + 1 + Math.floor((sow - 1) / 18);
        if (c % 2 === 0) p += c + 1; else if (c === 3 && s[20 + me] < 0) p += 15;
      }
      if (i === first) p += 1000;
      list.push([p, i]);
    }
    return list.sort((a, b) => b[0] - a[0]);
  }

  function visit(s, depth, alpha, beta, ply) {
    if (s[23]) return finalValue(s);
    if (depth <= 0) { nodes++; return judge(net, s); }
    if ((++ticks & 127) === 0 && performance.now() > deadline && rootDepth > 1) throw STOP;
    let k = null, hit = null;
    if (depth > 1) {
      k = key(s); hit = zob.get(k);
      if (hit && hit.d >= depth) {
        if (hit.f === 0) return hit.v;
        if (hit.f === 1 && hit.v >= beta) return hit.v;
        if (hit.f === 2 && hit.v <= alpha) return hit.v;
      }
    }
    let best = -9, move = -1; const a0 = alpha, child = stack[ply];
    for (const [, i] of order(s, hit ? hit.m : -1)) {
      child.set(s); play(child, i);
      const v = -visit(child, depth - 1, -beta, -alpha, ply + 1);
      if (v > best) { best = v; move = i; }
      if (v > alpha) alpha = v;
      if (alpha >= beta) break;
    }
    if (k) { if (zob.size > 400000) zob.clear(); zob.set(k, { d: depth, v: best, m: move, f: best >= beta ? 1 : best <= a0 ? 2 : 0 }); }
    return best;
  }

  // Returns {move, value, depth, nodes, scores}; stops at maxDepth or when time (ms) is up
  return function think(s, { depth = 30, ms = 1000, all = false } = {}) {
    nodes = 0; deadline = performance.now() + ms; zob.clear();
    let moves = legalMoves(s), res = null;
    if (!moves.length) return null;
    for (rootDepth = 1; rootDepth <= depth; rootDepth++) {
      try {
        let alpha = -9; const scores = [];
        for (const i of moves) {
          const c = new Int16Array(s); play(c, i);
          const v = -visit(c, rootDepth - 1, -9, all ? 9 : -alpha, 0);
          scores.push([v, i]); if (v > alpha) alpha = v;
        }
        scores.sort((a, b) => b[0] - a[0]);                        // stable: equal scores keep their order
        moves = scores.map(x => x[1]);
        res = { move: moves[0], value: scores[0][0], depth: rootDepth, nodes, scores };
        if (Math.abs(res.value) >= 1 || (moves.length === 1 && rootDepth >= 2)) break;
      } catch (e) { if (e !== STOP) throw e; break; }
    }
    res.nodes = nodes; return res;
  };
}

// ---- the original network (January 2025): no look-ahead, picks its favourite hole ----
function oldMove(net, s) {
  const me = s[22], a = net.out[0], x = [];
  for (let i = 0; i < 18; i++) x.push(s[(me * 9 + i) % 18]);
  x.push(s[18 + me], s[19 - me], s[20 + me] < 0 ? -1 : s[20 + me] % 9, s[21 - me] < 0 ? -1 : s[21 - me] % 9);
  a.set(net.L[0].b); x.forEach((v, j) => addCol(a, net.cols, net.size, j, v));
  const y = finish(net), ok = legalMoves(s);
  let fav = 0; for (let i = 1; i < 9; i++) if (y[i] > y[fav]) fav = i;
  return { move: ok.reduce((b, i) => y[i] > y[b] ? i : b, ok[0]), wanted: fav };
}

// ---- difficulty levels ----
// t = carelessness: how often a worse move is played. Level 5 thinks for 2 seconds.
const LEVELS = { 1: { depth: 1, t: 0.22 }, 2: { depth: 2, t: 0.07 }, 3: { depth: 3 }, 4: { depth: 5 }, 5: { ms: 2000 } };
function chooseMove(level, s, think, oldNet, ply = 99) {
  if (level === 'old') return oldMove(oldNet, s);
  const o = LEVELS[level], early = ply < 8, t = o.t || (early ? 0.008 : 0);      // a little variety in the opening
  const r = think(s, { depth: o.depth || 30, ms: o.ms || 6000, all: t > 0 });
  if (t) {
    const p = r.scores.map(([v]) => Math.exp((v - r.scores[0][0]) / t)); let x = Math.random() * p.reduce((a, b) => a + b);
    r.move = r.scores[p.findIndex(q => (x -= q) < 0)]?.[1] ?? r.move;
  }
  return r;
}
