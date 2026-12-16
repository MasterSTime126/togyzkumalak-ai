"""Teach a neural network togyzkumalak by letting it play itself.

The network looks at a board and answers one question: "how good is this for the
player to move?" (-1 = lost, +1 = won). Each round:
  1. thousands of games are played at once; every move looks two moves ahead and
     picks the position the network likes best (plus some random moves, to explore)
  2. the network learns from what really happened in those games
Run: python3 train/train.py --minutes 30
"""
import argparse, json, math, os, time
import torch
import torch.nn as nn
from batch import start, step, features, WIN

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class ValueNet(nn.Module):
    def __init__(self, a=128, b=32):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(110, a), nn.ReLU(), nn.Linear(a, b), nn.ReLU(), nn.Linear(b, 1), nn.Tanh())

    def forward(self, x):
        return self.net(x).squeeze(-1)


def result(diff):
    """Final score -> target: mostly win/loss, a little for the margin."""
    d = diff.float()
    return 0.8 * torch.sign(d) + 0.2 * (d / 60).clamp(-1, 1)


def heuristic(h, k, t):
    """What a simple hand-written program would say: score difference + tuzdyk bonus."""
    return torch.tanh(((k[:, 0] - k[:, 1]).float() + 12 * ((t[:, 0] >= 0).float() - (t[:, 1] >= 0).float())) / 40)


@torch.no_grad()
def look(value, h, k, t, plies):
    """Value of each of the 9 moves for the player to move (-9 = illegal)."""
    n = h.shape[0]
    q = torch.full((n * 9,), -9.0, device=h.device)
    idx = (h[:, :9] > 0).flatten().nonzero().squeeze(1)
    b = idx // 9
    h2, k2, t2, done, diff = step(h[b], k[b], t[b], idx % 9)
    v = result(diff)
    live = (~done).nonzero().squeeze(1)
    if len(live):
        if plies == 1:
            v[live] = -value(h2[live], k2[live], t2[live])
        else:
            v[live] = -look(value, h2[live], k2[live], t2[live], plies - 1).max(1).values
    q[idx] = v
    return q.view(n, 9)


def net_value(net):
    def f(h, k, t):
        return torch.cat([net(features(h[i:i + 262144], k[i:i + 262144], t[i:i + 262144])) for i in range(0, len(h), 262144)])
    return f


@torch.no_grad()
def selfplay(net, games, device, eps, lam):
    """Play games to the end; return positions and what they turned out to be worth."""
    h, k, t = start(games, device)
    ids = torch.arange(games, device=device)
    opening = torch.randint(0, 14, (games,), device=device)      # random first moves -> varied games
    value, hist = net_value(net), []
    for ply in range(400):
        q = look(value, h, k, t, 2)
        best, a = q.max(1)
        noise = torch.where(q > -5, torch.rand_like(q), -1.0)
        rnd = (ply < opening[ids]) | (torch.rand(len(ids), device=device) < eps)
        a = torch.where(rnd, noise.argmax(1), a)
        h2, k2, t2, done, diff = step(h, k, t, a)
        hist.append((h, k, t, ids, best, done, diff))
        live = (~done).nonzero().squeeze(1)
        if not len(live):
            break
        h, k, t, ids = h2[live], k2[live], t2[live], ids[live]
    target = torch.zeros(games, device=device)                   # value for the player to move next
    H, K, T, Y = [], [], [], []
    wins = 0
    for h, k, t, ids, best, done, diff in reversed(hist):
        y = torch.where(done, result(diff), -target[ids])
        wins += int((done & (diff.abs() > 0)).sum())
        H.append(h); K.append(k); T.append(t); Y.append(y)
        target[ids] = lam * y + (1 - lam) * best                 # mix the real outcome with the 2-move look-ahead
    return torch.cat(H), torch.cat(K), torch.cat(T), torch.cat(Y), len(hist)


@torch.no_grad()
def match(va, vb, pairs, device, plies=2):
    """Score of A against B (1 = win, 0.5 = draw); each random opening is played from both sides."""
    h, k, t = start(pairs, device)
    for _ in range(6):
        a = torch.where(h[:, :9] > 0, torch.rand((len(h), 9), device=device), -1.0).argmax(1)
        h, k, t, done, _d = step(h, k, t, a)
        h, k, t = h[~done], k[~done], t[~done]
    h, k, t = torch.cat([h, h]), torch.cat([k, k]), torch.cat([t, t])
    n = len(h); a_turn = torch.arange(n, device=device) < n // 2
    score = 0.0
    for _ in range(500):
        if not len(h):
            break
        a = torch.zeros(len(h), dtype=torch.long, device=device)
        for who, v in ((True, va), (False, vb)):
            i = (a_turn == who).nonzero().squeeze(1)
            if len(i):
                a[i] = look(v, h[i], k[i], t[i], plies).argmax(1)
        h, k, t, done, diff = step(h, k, t, a)
        r = (torch.sign(diff.float()) + 1) / 2
        score += torch.where(a_turn, r, 1 - r)[done].sum().item()
        h, k, t, a_turn = h[~done], k[~done], t[~done], ~a_turn[~done]
    return (score + 0.5 * len(h)) / n


def export(net, path, info):
    layers = [m for m in net.net if isinstance(m, nn.Linear)]
    json.dump({'info': info, 'layers': [{'w': [[round(x, 4) for x in r] for r in l.weight.tolist()],
                                         'b': [round(x, 4) for x in l.bias.tolist()]} for l in layers]}, open(path, 'w'))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--minutes', type=float, default=30)
    ap.add_argument('--games', type=int, default=3072)
    ap.add_argument('--resume')
    ap.add_argument('--out', default=os.path.join(ROOT, 'weights'))
    o = ap.parse_args()
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.manual_seed(7)
    net = ValueNet().to(dev)
    if o.resume:
        net.load_state_dict(torch.load(o.resume, map_location=dev, weights_only=True))
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    t0, rnd, total, games, buf, log = time.time(), 0, 0, 0, [], []
    frac = 0.0
    while frac < 1:
        frac = min(1, (time.time() - t0) / 60 / o.minutes)
        lam = 0.9 - 0.25 * frac
        for g in opt.param_groups:
            g['lr'] = 1e-3 * (0.03 + 0.97 * 0.5 * (1 + math.cos(math.pi * frac)))
        net.eval()
        *data, plies = selfplay(net, o.games, dev, 0.08 * (1 - frac) + 0.02, lam)
        buf = (buf + [data])[-6:]
        games += o.games; total += len(data[0])
        H, K, T, Y = (torch.cat([b[i] for b in buf]) for i in range(4))
        net.train(); ls = 0.0; steps = max(60, len(data[0]) * 2 // 4096)
        for _ in range(steps):
            i = torch.randint(0, len(H), (4096,), device=dev)
            loss = ((net(features(H[i], K[i], T[i])) - Y[i]) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step(); ls += loss.item()
        rnd += 1
        if rnd % 10 == 1 or frac >= 1:
            net.eval()
            s = match(net_value(net), heuristic, 400, dev)
            log.append(dict(minutes=round((time.time() - t0) / 60, 2), games=games, positions=total, vs_simple=round(s, 4)))
            print(f"{(time.time()-t0)/60:6.1f} min  round {rnd:4d}  games {games:8d}  positions {total/1e6:7.2f}M  loss {ls/steps:.4f}  vs simple program {100*s:5.1f}%", flush=True)
            torch.save(net.state_dict(), os.path.join(o.out, 'value.pt'))
            json.dump(log, open(os.path.join(o.out, 'training_log.json'), 'w'))
    export(net, os.path.join(o.out, 'value.json'), dict(games=games, positions=total, minutes=round((time.time() - t0) / 60, 1)))
