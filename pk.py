"""PK / tournament runner for MSDM5002 five-in-a-row programs.

Two programs   -> head-to-head matches
Three or more  -> round robin (every pair meets on every seed) + standings

    python pk.py zhangqi.py member2.py                         # seeds 1 2 3
    python pk.py zhangqi.py member2.py member3.py member4.py --seeds 1 2 3
    python pk.py zhangqi.py random                             # quick sanity check
    python pk.py a.py b.py --seeds 7 8 --show                  # print final boards

Competition rules imitated:
  * a match = 2 rounds on the same random board, each program plays Black once
  * full board (draw) = White wins
  * 1-1 -> less total thinking time wins the match
  * an illegal move, a crash or a move over 5 s loses that round
The referee below is independent of every player's own check_result(),
so all programs are judged by the same code. No game window is opened.
"""
import argparse
import importlib.util
import itertools
import os
import sys
import time

import numpy as np

TIME_LIMIT = 5.0


# ---------------------------------------------------------------- referee
def referee(board, edgeH, edgeV):
    """Return (gameover, winner): winner +1 / -1, or -1 for a full board."""
    NR, NC = board.shape

    def conn(r, c, dr, dc):
        r2, c2 = r + dr, c + dc
        if not (0 <= r2 < NR and 0 <= c2 < NC):
            return False
        if dr == 0:
            return bool(edgeH[r, min(c, c2)])
        if dc == 0:
            return bool(edgeV[min(r, r2), c])
        return True                                  # diagonals

    for r in range(NR):
        for c in range(NC):
            p = board[r, c]
            if p == 0:
                continue
            for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
                if conn(r, c, -dr, -dc) and board[r - dr, c - dc] == p:
                    continue                         # not the start of the line
                n, rr, cc = 1, r, c
                while conn(rr, cc, dr, dc) and board[rr + dr, cc + dc] == p:
                    n, rr, cc = n + 1, rr + dr, cc + dc
                if n == 5:                           # exactly five
                    return True, int(p)
    if not (board == 0).any():
        return True, -1                              # full board -> White
    return False, 0


# ---------------------------------------------------------------- players
def load(path, tag):
    """Import a .py file under a unique module name (files may share names)."""
    if path == "random":
        return None
    spec = importlib.util.spec_from_file_location(f"player_{tag}", path)
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, os.path.dirname(os.path.abspath(path)))
    spec.loader.exec_module(mod)          # main() is NOT run (__main__ guard)
    return mod


def random_player(state, color):
    empty = np.argwhere(state[0] == 0)
    r, c = empty[np.random.randint(len(empty))]
    return int(r), int(c)


def show(board):
    sym = {1: "X", -1: "O", 0: "."}
    print("\n".join(" ".join(sym[int(v)] for v in row) for row in board))


def play_round(black, white, consts, seed, show_board):
    """Return (winner +1/-1, moves, used{+1,-1}, slowest{+1,-1}, note)."""
    NR, NC, CH, CV = consts
    np.random.seed(seed)                  # same board for both rounds
    edgeH = np.random.random((NR, NC - 1)) < CH
    edgeV = np.random.random((NR - 1, NC)) < CV
    board = np.zeros((NR, NC), dtype=int)
    players = {1: black, -1: white}
    used, slowest = {1: 0.0, -1: 0.0}, {1: 0.0, -1: 0.0}
    turn, moves = 1, 0
    while True:
        side = "Black" if turn == 1 else "White"
        t0 = time.time()
        try:
            r, c = players[turn]((board.copy(), edgeH.copy(), edgeV.copy()), turn)
            r, c = int(r), int(c)
        except Exception as e:
            return -turn, moves, used, slowest, f"{side} crashed: {e!r}"
        dt = time.time() - t0
        used[turn] += dt
        slowest[turn] = max(slowest[turn], dt)
        if dt > TIME_LIMIT:
            return -turn, moves, used, slowest, f"{side} took {dt:.1f}s (>5s)"
        if not (0 <= r < NR and 0 <= c < NC) or board[r, c] != 0:
            return -turn, moves, used, slowest, f"{side} illegal move ({r},{c})"
        board[r, c] = turn
        moves += 1
        over, winner = referee(board, edgeH, edgeV)
        if over:
            if show_board:
                show(board)
            note = "full board (= White)" if not (board == 0).any() and \
                winner == -1 else ""
            return winner, moves, used, slowest, note
        turn = -turn


def play_match(a, b, fn, consts, seed, show_board, stats):
    """Two rounds on one board; returns the name of the match winner."""
    wins, tot = {a: 0, b: 0}, {a: 0.0, b: 0.0}
    for blk, wht in ((a, b), (b, a)):
        w, n, used, slow, note = play_round(fn[blk], fn[wht], consts, seed,
                                            show_board)
        winner = blk if w == 1 else wht
        wins[winner] += 1
        tot[blk] += used[1]
        tot[wht] += used[-1]
        print(f"  seed {seed}: {blk} (Black) vs {wht} (White) -> {winner} wins, "
              f"{n} moves, time B/W {used[1]:.1f}/{used[-1]:.1f}s, "
              f"slowest {slow[1]:.2f}/{slow[-1]:.2f}s {note}", flush=True)
    if wins[a] != wins[b]:
        m = max(wins, key=wins.get)
        how = "2-0"
    else:
        m = min(tot, key=tot.get)
        how = f"1-1, on time {tot[a]:.1f}s vs {tot[b]:.1f}s"
    for k in (a, b):
        stats[k]["rounds"] += wins[k]
        stats[k]["time"] += tot[k]
        stats[k]["played"] += 1
    stats[m]["matches"] += 1
    print(f"  => match won by {m} ({how})\n", flush=True)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("programs", nargs="+", help=".py files, or 'random'")
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--show", action="store_true", help="print final boards")
    args = ap.parse_args()
    if len(args.programs) < 2:
        ap.error("give at least two programs")

    names, fn, consts = [], {}, None
    for k, path in enumerate(args.programs):
        name = os.path.basename(path)
        if name in fn:
            name = f"{name}#{k}"
        mod = load(path, k)
        fn[name] = mod.best_move if mod else random_player
        names.append(name)
        if mod is not None and consts is None:    # board constants
            consts = (mod.NUM_OF_ROWS, mod.NUM_OF_COLS,
                      mod.CONNECTIVITY_HORIZONTAL, mod.CONNECTIVITY_VERTICAL)
    consts = consts or (17, 13, 0.85, 0.7)
    print(f"board {consts[0]}x{consts[1]}, seeds {args.seeds}, "
          f"programs: {', '.join(names)}\n")

    stats = {n: dict(matches=0, rounds=0, time=0.0, played=0) for n in names}
    for a, b in itertools.combinations(names, 2):
        print(f"### {a}  vs  {b}")
        for seed in args.seeds:
            play_match(a, b, fn, consts, seed, args.show, stats)

    order = sorted(names, key=lambda n: (-stats[n]["matches"],
                                         -stats[n]["rounds"], stats[n]["time"]))
    print("STANDINGS (matches won, then rounds won, then less total time)")
    print(f"{'program':<28}{'matches':>9}{'rounds':>8}{'played':>8}{'time(s)':>10}")
    for n in order:
        s = stats[n]
        print(f"{n:<28}{s['matches']:>9}{s['rounds']:>8}{s['played']:>8}"
              f"{s['time']:>10.1f}")


if __name__ == "__main__":
    main()
