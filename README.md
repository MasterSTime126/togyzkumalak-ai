# Togyzkumalak AI

A playable togyzkumalak (тоғызқұмалақ) with a computer opponent that taught itself the game.
It finishes the "AI togyzkumalak" project from January 2025. The original files are untouched in
`USB drive/Aldiyar/Pluthon/Projects/AI togyzkumalak`.

## Play

Open `togyzkumalak.html` in a browser. Nothing to install, and it works offline (with a plainer font).

- Click a hole, or press 1-9. Hovering shows where the last stone will land and what it captures.
- Five levels, two players on one device, and "The 2025 AI": the original network from 2025.
- English, Russian and Kazakh. The game is saved in the browser.

## How strong is it?

Share of points won (a draw counts as half). Every random opening was played from both sides.

| Match | Games | Score |
|---|---|---|
| The 2025 AI against random moves | 800 | 18.6% |
| New AI against random moves | 96 | 100.0% |
| New AI against The 2025 AI | 96 | 100.0% |
| New AI against simple hand-written program | 320 | 89.4% |
| New AI, 1 move ahead against simple program, 1 move ahead | 800 | 83.4% |
| New AI, 4 moves ahead against simple program, 4 moves ahead | 320 | 94.8% |
| Beginner against random moves | 400 | 94.6% |
| Easy against Beginner | 400 | 98.2% |
| Medium against Easy | 400 | 96.5% |
| Hard against Medium | 160 | 78.4% |
| Master against Hard | 48 | 82.3% |

"New AI" and "simple program" had 0.1 seconds per move in the matches without a depth. The network learned in
35 minutes on a laptop RTX 3050, from 1,603,584 games against itself.

Two things to know:

- It has only been tested against other programs, not against strong human players.
- The "% to win" bar is the network's own estimate, not a measured probability.

## How it works

1. **Rules** (`src/engine.js`, `train/rules.py`, `train/batch.py`). The same rules three times: for the game,
   for reading, and for thousands of boards at once on the GPU. The tests check that all three agree.
2. **Neural network** (`train/train.py`). It looks at a board and says how good it is for the player to move.
   It started knowing nothing and learned only from games against itself.
3. **Look-ahead** (`src/ai.js`). The computer tries its moves, your replies, its replies and so on, and asks
   the network about the positions at the end. This is alpha-beta search.

## What was wrong in the 2025 version

| Problem | Where |
|---|---|
| Captures were wrong when the last stone landed in a 9th hole | `k9.py`, `easyAI.py` |
| A single stone could never capture | `k9.py`, `easyAI.py` |
| A tuzdyk was made by any passing stone, not just the last one | `k9.py` |
| The reward was the squared score difference, so catching up was punished | `k9.py` |
| `make_move` returned one value, training expected three | `k9.py`, `main.py` |
| The network was shown the board from the wrong player's side | `main.py` |
| It learned from each move alone, with no idea who won in the end | `main.py` |

## Run it yourself

```bash
python3 tests/test_rules.py --js                                   # rules: Python, GPU and JavaScript agree
python3 tests/check_net.py weights/value.pt weights/value.json     # the network gives the same answers in the game
python3 tests/run_arena.py                                         # AI against AI, writes weights/results.json
python3 train/train.py --minutes 35                                # train again (replaces weights/value.*)
python3 build.py                                                   # put everything into togyzkumalak.html
```

Needs Python with PyTorch, and Deno for the JavaScript tests. Playing needs neither.

## Rules used

- The first to collect 82 of the 162 stones wins; 81 each is a draw.
- One tuzdyk per player, never in the 9th hole, and never in the same hole number as the opponent's.
- If a player has no stones to move, the game ends and the stones left go to the player on whose side they are.
