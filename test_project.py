"""Headless self-check for a five-in-a-row program.

    python test_project.py                    # tests msdm5002_project.py
    python test_project.py member2.py         # tests any other version

It never opens a game window: only check_result() and best_move() are
tested, plus one quick computer-vs-computer game without graphics.
"""
import importlib.util
import sys
import time
import numpy as np

_path = sys.argv[1] if len(sys.argv) > 1 else "msdm5002_project.py"
_spec = importlib.util.spec_from_file_location("player", _path)
P = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(P)               # main() is not run (__main__ guard)
print(f"testing {_path}\n")

NR, NC = P.NUM_OF_ROWS, P.NUM_OF_COLS
ONES_H = np.ones((NR, NC - 1), bool)
ONES_V = np.ones((NR - 1, NC), bool)
passed = failed = 0


def check(name, ok):
    global passed, failed
    passed += bool(ok)
    failed += not ok
    print(f"[{'PASS' if ok else 'FAIL'}] {name}")


def empty():
    return np.zeros((NR, NC), int)


def win(b, eH=ONES_H, eV=ONES_V):
    return P.check_result((b, eH, eV))


# ---------------- check_result -----------------
b = empty(); b[3, 2:7] = 1
check("horizontal five wins", win(b)[0])
b[3, 7] = 1
check("six in a row is NOT a win", not win(b)[0])
e = ONES_H.copy(); e[3, 6] = False
g, line = win(b, e)
check("six split by a missing edge -> exactly five wins",
      g and sorted(map(tuple, line.tolist())) == [(3, k) for k in range(2, 7)])
b = empty(); b[3, 2:7] = 1; e = ONES_H.copy(); e[3, 4] = False
check("five with a missing edge inside is NOT a win", not win(b, e)[0])
b = empty()
for k in range(5):
    b[2 + k, 8 - k] = -1
check("anti-diagonal five wins (diagonals always connected)", win(b)[0])
b = empty(); b[5:10, 0] = 1; v = ONES_V.copy(); v[6, 0] = False
check("vertical line broken by a missing edge is NOT a win",
      not win(b, ONES_H, v)[0])
b = empty()
check("empty board: game not over, line all -1",
      (not win(b)[0]) and (win(b)[1] == -1).all())
rng = np.random.default_rng(0)
b = rng.choice([1, -1], (NR, NC))
check("full board -> game over", win(b)[0])


# ---------------- best_move tactics -----------------
def bm(b, color):
    t = time.time()
    m = P.best_move((b, ONES_H, ONES_V), color)
    return tuple(int(x) for x in m), time.time() - t


b = empty(); b[8, 3:7] = -1; b[2, 2:5] = 1; b[3, 3] = 1
m, t = bm(b, -1)
check(f"White completes its five {m}", m in [(8, 2), (8, 7)])
b = empty(); b[8, 3:7] = -1; b[8, 2] = 1; b[2, 2:4] = 1; b[5, 5] = 1
m, t = bm(b, 1)
check(f"Black blocks White's four {m}", m == (8, 7))
b = empty(); b[8, 4:7] = 1; b[2, 2] = -1; b[3, 3] = -1; b[12, 6] = -1
m, t = bm(b, 1)
check(f"Black turns its open three into an open four {m}",
      m in [(8, 3), (8, 7)])
b = empty(); b[8, 4:7] = -1; b[2, 2] = 1; b[3, 3] = 1; b[12, 6] = 1
m, t = bm(b, 1)
check(f"Black answers White's open three {m}",
      m in [(8, 2), (8, 3), (8, 7), (8, 8)])

# ---------------- one full game without graphics -----------------
np.random.seed(5002)
eH = np.random.random((NR, NC - 1)) < P.CONNECTIVITY_HORIZONTAL
eV = np.random.random((NR - 1, NC)) < P.CONNECTIVITY_VERTICAL
b = empty(); st = (b, eH, eV); turn, tmax, ttot = 1, 0.0, {1: 0.0, -1: 0.0}
while True:
    t = time.time(); r, c = P.best_move(st, turn); dt = time.time() - t
    tmax = max(tmax, dt); ttot[turn] += dt
    assert b[r, c] == 0, "illegal move"
    b[r, c] = turn
    over, line = P.check_result(st)
    if over:
        break
    turn = -turn
winner = {1: "Black", -1: "White"}[int(b[line[0, 0], line[0, 1]])] \
    if line[0, 0] >= 0 else "Draw (= White)"
print(f"self-play: {int((b != 0).sum())} moves, result {winner}, "
      f"total time B/W {ttot[1]:.1f}s/{ttot[-1]:.1f}s, slowest move {tmax:.2f}s")
check("every move under 5 seconds", tmax < 5)

print(f"\n{passed} passed, {failed} failed")
