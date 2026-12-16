"""Run: python3 tests/test_rules.py   (add --js to also check the JavaScript engine with deno)"""
import json, os, random, subprocess, sys, tempfile
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'train'))
from rules import Game


def board(p0, p1, kazan=(0, 0), tuz=(-1, -1), turn=0):
    g = Game(); g.holes = list(p0) + list(p1); g.kazan = list(kazan); g.tuzdyk = list(tuz); g.turn = turn
    return g

Z = [0] * 9
def put(**kw): r = Z[:]; [r.__setitem__(int(k[1:]) - 1, v) for k, v in kw.items()]; return r


def test_opening():
    g = Game(); g.move(0)
    assert g.holes == [1] + [10] * 8 + [9] * 9 and g.kazan == [0, 0] and g.turn == 1

def test_opening_capture():
    g = Game(); g.move(1)                      # last stone makes 10 in the opponent's first hole
    assert g.kazan == [10, 0] and g.holes[9] == 0

def test_single_stone_moves_on():
    g = board(put(h3=1), put(h5=4)); g.move(2)
    assert g.holes[2] == 0 and g.holes[3] == 1

def test_old_bug_own_ninth_hole():             # k9.py took the opponent's stones here
    g = board(put(h7=3, h9=5), [9] * 8 + [10]); g.move(6)
    assert g.kazan == [0, 0] and g.holes[17] == 10

def test_old_bug_opponent_ninth_hole():        # k9.py took nothing here
    g = board(put(h1=4, h9=10), [9] * 9); g.move(8)
    assert g.kazan == [10, 0] and g.holes[17] == 0

def test_single_stone_captures():              # k9.py never captured with a single stone
    g = board(put(h1=2, h9=1), put(h1=3, h5=7)); g.move(8)
    assert g.kazan == [4, 0]

def test_tuzdyk_and_its_income():
    g = board(put(h1=5, h9=3), put(h2=2, h5=7)); g.move(8)
    assert g.tuzdyk == [10, -1] and g.kazan == [3, 0]
    g.move(4); g.holes[0] = 12; g.turn = 0; before = g.kazan[0]; g.move(0)
    assert g.kazan[0] >= before + 1 and g.holes[10] == 0

def test_no_tuzdyk_in_ninth_hole():
    g = board(put(h1=1, h9=10), put(h1=1, h2=1, h3=1, h4=1, h5=1, h6=1, h7=1, h8=1, h9=2)); g.move(8)
    assert g.tuzdyk[0] == -1 and g.holes[17] == 3

def test_no_symmetrical_tuzdyk():
    g = board(put(h1=5, h9=3), put(h2=2, h5=7), tuz=(-1, 1)); g.move(8)
    assert g.tuzdyk[0] == -1 and g.holes[10] == 3

def test_only_one_tuzdyk():
    g = board(put(h1=5, h9=3), put(h2=2, h5=7), tuz=(13, -1)); g.holes[13] = 0; g.holes[14] = 7; g.move(8)
    assert g.tuzdyk[0] == 13 and g.holes[10] == 3

def test_atsyz_kalu():
    g = board(put(h1=5, h9=1), put(h1=1), kazan=(70, 80)); g.move(8)
    assert g.over and g.kazan == [77, 80]

def test_big_sow_passes_its_own_hole():
    g = board(put(h1=20), [1] * 9); g.move(0)
    assert g.holes[0] == 2 and g.holes[1] == 2

def random_games(n, seed):
    rnd = random.Random(seed); games = []
    for _ in range(n):
        g = Game(); moves, states = [], [g.state()]
        while not g.over and len(moves) < 600:
            m = rnd.choice(g.legal_moves()); g.move(m); moves.append(m); states.append(g.state())
            assert sum(g.holes) + sum(g.kazan) == 162
        games.append((moves, states))
    return games

def test_batch_engine(n=400):
    import torch
    from batch import start, step
    games = random_games(n, 1); checked = 0
    for dev in ['cpu'] + (['cuda'] if torch.cuda.is_available() else []):
        h, k, t = start(n, dev); alive = list(range(n)); ply = 0
        while alive:
            a = torch.tensor([games[i][0][ply] for i in alive], device=dev)
            h, k, t, done, diff = step(h, k, t, a); ply += 1; keep = []
            H, K, T, D, F = h.tolist(), k.tolist(), t.tolist(), done.tolist(), diff.tolist()
            for j, i in enumerate(alive):
                s = games[i][1][ply]; turn = s[22]
                assert H[j] == (s[:18] if turn == 0 else s[9:18] + s[:9])
                assert K[j] == [s[18 + turn], s[19 - turn]] and D[j] == bool(s[23]) and F[j] == s[19 - turn] - s[18 + turn]
                assert T[j] == [-1 if s[20 + p] < 0 else (s[20 + p] - 9 * turn) % 18 for p in (turn, 1 - turn)]
                checked += 1
                if not D[j] and ply < len(games[i][0]): keep.append(j)
            idx = torch.tensor(keep, device=dev, dtype=torch.long); h, k, t = h[idx], k[idx], t[idx]; alive = [alive[j] for j in keep]
    print(f'   batch engine: {checked} positions identical')

def js_engine(n=3000):
    games = random_games(n, 2)
    with tempfile.NamedTemporaryFile('w', suffix='.json', delete=False) as f: json.dump(games, f)
    src = open(os.path.join(ROOT, 'src/engine.js')).read() + '''
const games = JSON.parse(Deno.readTextFileSync(Deno.args[0])); let n = 0, tuz = 0;
for (const [moves, states] of games) { const s = newGame();
  moves.forEach((m, i) => { if (!legalMoves(s).includes(m)) throw "illegal"; if (play(s, m).tuzdyk) tuz++;
    if ([...s].join() !== states[i + 1].join()) throw `differs at ${i}: ${[...s]} vs ${states[i + 1]}`; n++; }); }
console.log(`   js engine: ${n} positions identical, ${tuz} tuzdyks`);'''
    with tempfile.NamedTemporaryFile('w', suffix='.js', delete=False) as j: j.write(src)
    subprocess.run(['deno', 'run', '--quiet', '--no-config', f'--allow-read={f.name}', j.name, f.name], check=True)
    L = sorted(len(g[0]) for g in games); unfinished = sum(not g[1][-1][23] for g in games)
    print(f'   random games: median {L[len(L)//2]} moves, longest {L[-1]}, unfinished at 600: {unfinished}')
    os.unlink(f.name); os.unlink(j.name)

if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'): fn(); print('ok', name)
    if '--js' in sys.argv: js_engine(); print('ok js engine')
