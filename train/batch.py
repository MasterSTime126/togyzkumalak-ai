"""The same rules for thousands of boards at once (PyTorch).

Boards are always seen by the player to move: holes 0-8 are mine, 9-17 are the
opponent's. tuz[:,0] is my tuzdyk (9-17 or -1), tuz[:,1] the opponent's (0-8 or -1).
"""
import torch

WIN = 82


def start(n, device):
    return (torch.full((n, 18), 9, device=device, dtype=torch.int16),
            torch.zeros((n, 2), device=device, dtype=torch.int16),
            torch.full((n, 2), -1, device=device, dtype=torch.int16))


def step(holes, kazan, tuz, a):
    """Play legal move a[n] on every board.

    Returns the boards seen by the next player, which games ended, and the
    score difference for the player who has just moved.
    """
    n = holes.shape[0]
    dev = holes.device
    rows = torch.arange(n, device=dev)
    a = a.long()
    h = holes.long().clone()
    k = kazan.long().clone()
    mine, theirs = tuz[:, 0].long(), tuz[:, 1].long()

    stones = h[rows, a]
    sow = torch.where(stones == 1, 1, stones - 1)
    h[rows, a] = (stones > 1).long()
    dist = (torch.arange(18, device=dev)[None] - a[:, None] - 1) % 18
    h += (sow // 18)[:, None] + (dist < (sow % 18)[:, None]).long()

    for who, t in ((0, mine), (1, theirs)):
        has = t >= 0
        idx = t.clamp(min=0)
        k[:, who] += torch.where(has, h[rows, idx], 0)
        h[rows, idx] = torch.where(has, 0, h[rows, idx])

    last = (a + sow) % 18
    count = h[rows, last]                       # 0 means it fell into a tuzdyk
    opp_side = last >= 9
    take = opp_side & (count > 0) & (count % 2 == 0)
    new_tuz = (opp_side & (count == 3) & (mine < 0) & (last != 17)
               & ((theirs < 0) | (theirs + 9 != last)))
    gone = take | new_tuz
    k[:, 0] += torch.where(gone, count, 0)
    h[rows, last] = torch.where(gone, 0, count)
    mine = torch.where(new_tuz, last, mine)

    won = (k >= WIN).any(1)
    stuck = ~won & (h[:, 9:].sum(1) == 0)
    k[:, 0] += torch.where(stuck, h[:, :9].sum(1), 0)
    h[:, :9] = torch.where(stuck[:, None], 0, h[:, :9])

    out_h = torch.cat([h[:, 9:], h[:, :9]], 1).to(torch.int16)
    out_k = k.flip(1).to(torch.int16)
    out_t = torch.stack([torch.where(theirs >= 0, theirs + 9, -1),
                         torch.where(mine >= 0, mine - 9, -1)], 1).to(torch.int16)
    return out_h, out_k, out_t, won | stuck, (k[:, 0] - k[:, 1])


def features(holes, kazan, tuz):
    """110 numbers describing a board to the neural network."""
    h = holes.float()
    t = torch.zeros((h.shape[0], 18), device=h.device)
    rows = torch.arange(h.shape[0], device=h.device)
    for c in (0, 1):
        x = tuz[:, c].long()
        t[rows, x.clamp(min=0)] = torch.maximum(t[rows, x.clamp(min=0)], (x >= 0).float())
    return torch.cat([h / 12, (h == 0).float(), (h == 1).float(), (h == 2).float(),
                      (holes % 2).float(), t, kazan.float() / 82], 1)
