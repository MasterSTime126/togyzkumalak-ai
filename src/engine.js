// Togyzkumalak rules. Holes 0-8 belong to player 0 and 9-17 to player 1,
// counter-clockwise. A position is one small array so the AI can copy it fast:
// [0..17] stones, [18,19] kazans, [20,21] tuzdyks (hole number or -1), [22] turn, [23] over
const WIN = 82;

function newGame() {
  const s = new Int16Array(24).fill(9, 0, 18);
  s[20] = s[21] = -1;
  return s;
}

function legalMoves(s) {
  const out = [];
  if (!s[23]) for (let i = 0; i < 9; i++) if (s[s[22] * 9 + i]) out.push(i);
  return out;
}

// Plays hole i (0-8) of the player to move, changing s. `path`, if given, collects every
// hole a stone drops into, for the animation. Returns {last, taken, tuzdyk}.
function play(s, i, path) {
  const me = s[22], opp = 1 - me, start = me * 9 + i, stones = s[start];
  s[start] = stones === 1 ? 0 : 1;
  let sow = stones === 1 ? 1 : stones - 1, last = start, taken = 0, tuz = false;
  while (sow--) {
    last = last === 17 ? 0 : last + 1;
    if (last === s[20]) s[18]++;
    else if (last === s[21]) s[19]++;
    else s[last]++;
    if (path) path.push(last);
  }
  if ((last >= 9 ? 1 : 0) === opp && last !== s[20 + me]) {
    const c = s[last];
    if (c % 2 === 0) taken = c;
    else if (c === 3 && s[20 + me] < 0 && last % 9 !== 8 &&
             (s[20 + opp] < 0 || s[20 + opp] % 9 !== last % 9)) { taken = 3; tuz = true; s[20 + me] = last; }
    if (taken) { s[18 + me] += taken; s[last] = 0; }
  }
  s[22] = opp;
  if (s[18] >= WIN || s[19] >= WIN) s[23] = 1;
  else {
    let any = 0;
    for (let h = opp * 9; h < opp * 9 + 9; h++) any |= s[h];
    if (!any) {                                   // atsyz kalu: the opponent cannot move
      for (let h = me * 9; h < me * 9 + 9; h++) { s[18 + me] += s[h]; s[h] = 0; }
      s[23] = 1;
    }
  }
  return { last, taken, tuzdyk: tuz };
}
