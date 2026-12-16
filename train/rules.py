"""Togyzkumalak rules, written to be easy to read.

Holes are numbered 0-17 counter-clockwise: 0-8 belong to player 0, 9-17 to
player 1. This is the reference version; batch.py (fast, GPU) and
src/engine.js (the game) are tested against it.
"""
WIN = 82


class Game:
    def __init__(self):
        self.holes = [9] * 18
        self.kazan = [0, 0]
        self.tuzdyk = [-1, -1]      # tuzdyk[p] = hole number owned by player p, on the opponent's side
        self.turn = 0
        self.over = False

    def legal_moves(self):
        if self.over:
            return []
        return [i for i in range(9) if self.holes[self.turn * 9 + i]]

    def _drop(self, hole):
        """One stone lands in a hole. A tuzdyk passes it straight to its owner."""
        for p in (0, 1):
            if hole == self.tuzdyk[p]:
                self.kazan[p] += 1
                return
        self.holes[hole] += 1

    def move(self, i):
        """Play hole i (0-8) of the player whose turn it is."""
        assert i in self.legal_moves(), f"illegal move {i}"
        me, opp = self.turn, 1 - self.turn
        start = me * 9 + i
        stones = self.holes[start]

        # A single stone moves on; otherwise one stone stays behind.
        self.holes[start] = 0 if stones == 1 else 1
        sow = 1 if stones == 1 else stones - 1
        last = start
        for _ in range(sow):
            last = (last + 1) % 18
            self._drop(last)

        if last // 9 == opp and last != self.tuzdyk[me]:
            count = self.holes[last]
            if count % 2 == 0:
                self.kazan[me] += count
                self.holes[last] = 0
            elif (count == 3 and self.tuzdyk[me] == -1          # only one per game
                  and last % 9 != 8                             # never the 9th hole
                  and (self.tuzdyk[opp] == -1 or self.tuzdyk[opp] % 9 != last % 9)):
                self.tuzdyk[me] = last
                self.kazan[me] += 3
                self.holes[last] = 0

        self.turn = opp
        if max(self.kazan) >= WIN:
            self.over = True
        elif not any(self.holes[opp * 9: opp * 9 + 9]):         # atsyz kalu: no stones to move
            for h in range(me * 9, me * 9 + 9):
                self.kazan[me] += self.holes[h]
                self.holes[h] = 0
            self.over = True

    def state(self):
        return self.holes + self.kazan + self.tuzdyk + [self.turn, int(self.over)]
