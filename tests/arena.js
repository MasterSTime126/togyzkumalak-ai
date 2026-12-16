// AI against AI, using the same files as the game. Every random opening is played twice, once from each side.
// deno run --allow-read tests/arena.js <A> <B> [pairs] [--weights file] [--old file]
// players: net:DEPTH  simple:DEPTH  net@MS  simple@MS  level:1-5  old  random      e.g. net:4 old 50
// run_arena.py runs many of these at once and writes weights/results.json
const here = new URL('..', import.meta.url).pathname, read = f => Deno.readTextFileSync(f);
const opt = (n, d) => { const i = Deno.args.indexOf(n); return i < 0 ? d : Deno.args.splice(i, 2)[1]; };
const weights = opt('--weights', here + 'weights/value.json'), oldFile = opt('--old', here + 'weights/old_2025.json'), asJson = opt('--json', '');
const E = new Function(read(here + 'src/engine.js') + read(here + 'src/ai.js') +
  'return {newGame,legalMoves,play,makeNet,makeSearch,netValue,simpleValue,oldMove,chooseMove}')();
let seed = +opt('--seed', 12345); const rnd = n => (seed = (seed * 1103515245 + 12345) % 2147483648, Math.floor(seed / 2147483648 * n));
const stats = { wanted: 0, illegal: 0 };
function player(name) {
  const [, kind, sep, x] = name.match(/^(\w+?)(?:([:@])(\d+))?$/);
  if (kind === 'random') return s => { const m = E.legalMoves(s); return m[rnd(m.length)]; };
  if (kind === 'old') { const net = E.makeNet(JSON.parse(read(oldFile))); return s => { const r = E.oldMove(net, s); stats.wanted++; if (r.move !== r.wanted) stats.illegal++; return r.move; }; }
  if (kind === 'level') { const th = E.makeSearch(E.makeNet(JSON.parse(read(weights)))); return (s, n) => E.chooseMove(+x, s, th, null, n).move; }
  const think = kind === 'net' ? E.makeSearch(E.makeNet(JSON.parse(read(weights)))) : E.makeSearch(null, E.simpleValue);
  const o = sep === ':' ? { depth: +x, ms: 60000 } : { ms: +x };
  return s => { const r = think(s, o); depths[name] = depths[name] || [0, 0]; depths[name][0] += r.depth; depths[name][1]++; return r.move; };
}
const depths = {}, [a, b, pairs = 50] = Deno.args, A = player(a), B = player(b);
let w = 0, d = 0, l = 0, plies = 0, margin = 0;
for (let g = 0; g < pairs; g++) {
  const open = E.newGame(); for (let i = 0; i < 4; i++) { const m = E.legalMoves(open); E.play(open, m[rnd(m.length)]); }
  for (const side of [0, 1]) {
    const s = new Int16Array(open); let n = 0;
    while (!s[23] && n++ < 600) E.play(s, (s[22] === side ? A : B)(s, n + 3));
    const x = s[18 + side] - s[19 - side]; plies += n; margin += x; x > 0 ? w++ : x < 0 ? l++ : d++;
  }
}
const n = w + d + l;
if (asJson) { console.log(JSON.stringify({ w, d, l, margin, depths, stats })); Deno.exit(0); }
console.log(`${a} vs ${b}: ${w} won, ${d} drawn, ${l} lost of ${n} = ${(100 * (w + d / 2) / n).toFixed(1)}%  (average score difference ${(margin / n).toFixed(1)}, ${(plies / n).toFixed(0)} moves)` +
  Object.entries(depths).map(([k, v]) => `  ${k} depth ${(v[0] / v[1]).toFixed(1)}`).join('') + (stats.wanted ? `  old net wanted an illegal hole ${(100 * stats.illegal / stats.wanted).toFixed(0)}% of the time` : ''));
