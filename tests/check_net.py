"""Checks that the JavaScript network gives the same answers as PyTorch. Run: python3 tests/check_net.py weights/value.pt weights/value.json"""
import json, os, random, subprocess, sys, tempfile, torch
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT + '/train')
from rules import Game
from batch import features
from train import ValueNet
net = ValueNet(); net.load_state_dict(torch.load(sys.argv[1], map_location='cpu', weights_only=True)); net.eval()
rnd, S, H, K, T = random.Random(3), [], [], [], []
for _ in range(60):
    g = Game()
    while not g.over:
        s = g.state(); t = s[22]; S.append(s); H.append(s[:18] if t == 0 else s[9:18] + s[:9]); K.append([s[18 + t], s[19 - t]])
        T.append([-1 if s[20 + p] < 0 else (s[20 + p] - 9 * t) % 18 for p in (t, 1 - t)]); g.move(rnd.choice(g.legal_moves()))
with torch.no_grad(): want = net(features(torch.tensor(H), torch.tensor(K), torch.tensor(T))).tolist()
d = tempfile.mkdtemp(); json.dump([S, want], open(d + '/d.json', 'w'))
open(d + '/t.js', 'w').write(open(ROOT + '/src/engine.js').read() + open(ROOT + '/src/ai.js').read() + '''
const [S, W] = JSON.parse(Deno.readTextFileSync(Deno.args[0])), net = makeNet(JSON.parse(Deno.readTextFileSync(Deno.args[1])));
let worst = 0; S.forEach((s, i) => worst = Math.max(worst, Math.abs(netValue(net, Int16Array.from(s)) - W[i])));
const t = performance.now(); let n = 0; while (performance.now() - t < 1000) for (const s of S) { netValue(net, s); n++; }
console.log(`${S.length} positions, biggest difference ${worst.toFixed(5)}, speed ${n} positions/s`); if (worst > 0.01) Deno.exit(1);''')
subprocess.run(['deno', 'run', '--quiet', '--no-config', f'--allow-read={d},{os.path.abspath(sys.argv[2])}', d + '/t.js', d + '/d.json', os.path.abspath(sys.argv[2])], check=True)
