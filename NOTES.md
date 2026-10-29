# MSDM5002 Final Project – Team Notes: choosing our submission

**Plan:** each of us writes our own version of the program, we run all four in one round-robin
tournament on the same machine, and we submit the version that wins. This repo contains Zhang Qi's
version (`msdm5002_project.py`) plus the tools to test and compare everyone's code.

## 1. Files in this repo

| File | What it is |
| --- | --- |
| `msdm5002_project.py` | Zhang Qi's version of the program |
| `test_project.py` | Headless self-check for **any** version: 13 tests + one AI-vs-AI game with timing |
| `pk.py` | Head-to-head (2 programs) or round-robin tournament (3+ programs) under competition rules |
| `NOTES.md` | This file |

Requirements: Python 3.8+, `pip install pygame numpy`.

## 2. Prepare your version

1. Put your file in the repo folder and name it after yourself, e.g. `member2.py`.
2. Keep the course rules:
   - only `main`, `best_move` and `check_result` changed;
   - only `pygame`, `numpy` and `time` imported;
   - no hard-coded board size;
   - every move under 5 s.
3. `main(...)` must stay under `if __name__ == "__main__":`. Otherwise importing your file opens a window.
4. Run the self-check on your own file:

```bash
python test_project.py member2.py
```

You should see 13 `[PASS]` lines. A failed check in the `check_result` tests usually means overlines
(six in a row) or missing edges are not handled exactly as the rules say.

## 3. Run the tournament

Copy Zhang Qi's file to a name-based copy so the standings are easy to read, then run all four together:

```bash
cp msdm5002_project.py zhangqi.py
python pk.py zhangqi.py member2.py member3.py member4.py --seeds 1 2 3 4 5 | tee results.txt
```

What `pk.py` does:

- Every pair of programs plays one match per seed: 2 rounds on the same random board, each side Black once.
- A full board counts as a White win.
- At 1–1, less total thinking time wins the match.
- An illegal move, a crash or a move over 5 s loses that round.
- Wins are judged by a referee built into `pk.py`, not by anyone's own `check_result`, so all versions are judged the same way.
- At the end it prints standings: matches won, then rounds won, then less total time.

Useful options:

```bash
python pk.py zhangqi.py member2.py                  # just two versions, seeds 1 2 3
python pk.py member2.py random                      # sanity check against random moves, a few seconds
python pk.py zhangqi.py member2.py --show           # also print each final board (X = Black, O = White)
```

**How long it takes:** a game lasts up to 221 moves. With about 1 s per move that is 3–5 minutes, and
many games end much sooner. Four programs give 6 pairs × 2 rounds = 12 games per seed, so 5 seeds can
take a few hours in the worst case. Start with `--seeds 1 2 3`, or run it overnight.

## 4. Fairness rules for the selection

- Run **all four versions in one tournament on one machine**. Thinking time depends on the computer, so
  times from different laptops cannot be compared.
- Close other heavy programs while it runs. Background load slows everyone and adds noise to the time tie-breaks.
- Fix the seeds before anyone looks at results, and do not tune your code for those particular seeds.
  If two versions are close, run extra seeds (e.g. `--seeds 6 7 8 9 10`).
- Keep `results.txt` and share it in the group chat, so the decision is transparent.

## 5. Why thinking time matters

If both teams defend well, both rounds often end on a full board. That is a White win each time, so the
match ends 1–1 and is **decided by total thinking time**. A fast version that defends solidly can
beat a slower, "smarter" one. Watch the `time(s)` column in the standings, not only the wins.

## 6. About Zhang Qi's version (for comparison)

- **Order of decisions:**
  1. Opening point on an empty board.
  2. Win now.
  3. Block the opponent's five.
  4. Our VCF (a forced win by continuous fours).
  5. If the opponent has a VCF (e.g. an open three), keep only the moves that stop it.
  6. Otherwise, Monte Carlo tree search (UCT) over at most 14 candidate moves.
- **Speed:** board scores are kept per five-point window and updated incrementally, at most 20 windows per stone.
- **Time per move:** 0.3–1.6 s, less as the board fills; forced moves are instant.
- **Results against its own first version** (plain heuristic MCTS, 1 s per move):
  - seed 5: won 2–0;
  - seed 1: 1–1, won on time (155.6 s vs 215.0 s).
- **Slowest move measured:** 1.55 s.

## 7. After we choose

- [ ] Copy the winning file to the file name the course requires
- [ ] Set the last line to `main(human_color=+1)` and play one game by hand
- [ ] Run `python test_project.py <file>` one last time
- [ ] One person submits the code for the group
- [ ] Each of us writes and submits our **own** individual report (3–5 page PDF), including the peer evaluation table

Open questions: submission deadline, required file name, who uploads the code.
