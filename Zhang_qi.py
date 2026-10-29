import pygame as pg
import numpy as np
import time

#%% Constants that may be modified during tests ###############################

COLOR_EDGE  = [209, 139,  71] # dark  brown
COLOR_BOARD = [255, 206, 158] # light brown
COLOR_STONE  = {+1: [  0,   0,   0], # black
                -1: [255, 255, 255]} # white
COLOR_BORDER = {+1: [ 75,  75,  75], # dark  grey
                -1: [235, 235, 235]} # light grey
COLOR_HIGHLIGHT = [255,   0,   0] # red

WINDOW_WIDTH  = 640
WINDOW_HEIGHT = 720
WINDOW_CAPTION = 'Five-in-a-row'

NUM_OF_ROWS = 17 # N_R
NUM_OF_COLS = 13 # N_C

PAD_x = WINDOW_WIDTH  / NUM_OF_COLS
PAD_y = WINDOW_HEIGHT / NUM_OF_ROWS

SEP_x = (WINDOW_WIDTH -2*PAD_x) / (NUM_OF_COLS-1) # separation between columns
SEP_y = (WINDOW_HEIGHT-2*PAD_y) / (NUM_OF_ROWS-1) # separation between rows

STONE_RADIUS = min(SEP_x, SEP_y) * 0.3

CONNECTIVITY_HORIZONTAL = .85 # C_H = P(a horizontal edge exists)
CONNECTIVITY_VERTICAL   = .7  # C_V = P(a vertical   edge exists)

#%% Utility functions that you can use ########################################

def draw_board(state):
    """ This function draws an empty board in the game window.
    """
    board, edgeH, edgeV = state
    
    surface = pg.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))
    surface.fill(COLOR_BOARD)

    def draw_line(xy1, xy2, thickness):
        pg.draw.line(surface, COLOR_EDGE, xy1, xy2, thickness)
    
    for r in range(NUM_OF_ROWS):
        for c in range(NUM_OF_COLS):
            x = PAD_x + c * SEP_x
            y = PAD_y + r * SEP_y
            pg.draw.circle(surface, COLOR_EDGE, (x, y), STONE_RADIUS/2)
            if c > 0: draw_line((x-SEP_x, y), (x, y), 3*edgeH[r, c-1])
            if r > 0: draw_line((x, y-SEP_y), (x, y), 3*edgeV[r-1, c])
                        
    pg.display.set_caption(WINDOW_CAPTION)
    pg.display.update()
    return surface

def draw_stone(surface, r, c, color, highlight=False):
    """ This function draws a stone in the rth row and cth column of
        the game board (0 <= r < NUM_OF_ROWS and 0 <= c < NUM_OF_COLS).
        
        If color = +1, the stone is black.
        If color = -1, the stone is white.
        If highlight = True, the stone has a highlighted border.
    """
    x = PAD_x + c * SEP_x
    y = PAD_y + r * SEP_y

    def draw_circle(color, width=0):
        pg.draw.circle(surface, color, [x, y], STONE_RADIUS, width)
    
    draw_circle(COLOR_STONE[color])
    draw_circle(COLOR_BORDER[color], 2)
    if highlight: draw_circle(COLOR_HIGHLIGHT, 3)
    pg.display.update()

def print_result(surface, winner):
    """ The function prints the game result
        in the upper left corner of the game window.
    """
    if   winner ==  0: msg, c = 'Draw!'      , COLOR_EDGE
    elif winner == +1: msg, c = 'Black wins!', COLOR_STONE[+1]
    elif winner == -1: msg, c = 'White wins!', COLOR_STONE[-1]
    
    font = pg.font.Font('freesansbold.ttf', 32)
    text = font.render(msg, True, c)
    textRect = text.get_rect()
    textRect.topleft = (0, 0)
    surface.blit(text, textRect)
    pg.display.update()

#%% Functions that you need to complete #######################################

### TODO
def best_move(state, color):
    """ Given the current state=(board, edgeH, edgeV), 
        this function uses your designed strategy,
        which must be related to Monte Carlo tree search (MCTS),
        to select and return the best point (r, c) to place a stone at.
        
        If color = +1, the stone is black.
        If color = -1, the stone is white.
        
        Keep in mind that this function does not change board[r, c].
        
        You can write between the two rows of #.
    """
    ###########################################################################
    # ======================== Strategy overview ==========================
    # 1. Tactics : opening point / win now / block a four /
    #              VCF (Victory by Continuous Fours) search.
    # 2. Defence : if the opponent has a VCF (an open three is the simplest
    #              case), keep only the candidate moves that refute it.
    # 3. MCTS    : UCT search over the remaining candidates.
    #     Selection : UCB1
    #     Expansion : top-k moves of a "five-window" heuristic, forced
    #                 moves respected; a small VCF check marks proven nodes
    #     Simulation: short heuristic rollout + static evaluation
    #     Backprop  : visit count N and value W, flipped between players
    # Efficiency: geometry cached between calls; all scores are updated
    # incrementally in O(20 windows) per stone instead of re-scanning.
    # =====================================================================
    t_start = time.time()
    board, edgeH, edgeV = state
    NR, NC = board.shape                    # never hard-code 17 x 13
    N = NR * NC
    RN = range(N)
    me = 1 if color > 0 else -1
    n_stones = int(np.count_nonzero(board))

    A = (1, 10, 120, 2500, 1000000, 0)  # move value of a window with k own
    A3, A4 = A[3], A[4]                 # stones (and no enemy stone)
    V = (0, 1, 8, 60, 500, 0)           # leaf evaluation of such a window
    ATTW = (0, 1.0, 1.0)                # indexed by player: [+1] / [-1]
    DEFW = (0, 0.85, 1.15)              # draw = White wins -> White defends
    ROOT_K, NODE_K, ROLL = 14, 7, 8
    C_UCT = 0.8

    # ---------- 1. geometry (cached for the same board edges) ----------
    key = (NR, NC, edgeH.tobytes(), edgeV.tobytes())
    try:
        geo = best_move.geo
    except Exception:
        geo = None
    if geo is None or geo[0] != key:
        # d = 0 horizontal (needs edgeH), 1 vertical (needs edgeV),
        # d = 2 '\' and 3 '/' diagonals (always connected)
        DIRS = ((0, 1), (1, 0), (1, 1), (1, -1))
        nxt = [[-1] * N for _ in range(4)]
        prv = [[-1] * N for _ in range(4)]
        for r in range(NR):
            for c in range(NC):
                for d, (dr, dc) in enumerate(DIRS):
                    r2, c2 = r + dr, c + dc
                    if not (0 <= r2 < NR and 0 <= c2 < NC):
                        continue
                    if d == 0 and not edgeH[r, c]:
                        continue
                    if d == 1 and not edgeV[r, c]:
                        continue
                    nxt[d][r * NC + c] = r2 * NC + c2
                    prv[d][r2 * NC + c2] = r * NC + c
        # window = 5 consecutive connected points: the only places
        # where a line of five can ever appear
        windows, cell_wins = [], [[] for _ in RN]
        for i in RN:
            for d in range(4):
                cells, j = [i], i
                for _ in range(4):
                    j = nxt[d][j]
                    if j < 0:
                        break
                    cells.append(j)
                if len(cells) == 5:
                    for k in cells:
                        cell_wins[k].append(len(windows))
                    windows.append(tuple(cells))
        geo = (key, nxt, prv, windows, [tuple(x) for x in cell_wins])
        try:
            best_move.geo = geo
        except Exception:
            pass
    _, nxt, prv, windows, cell_wins = geo
    NW = len(windows)

    # ---------- 2. incremental game state ----------
    # st = (b, C, S, E); C[p][w] = stones of p in window w,
    # S[p][i] = sum of A[...] over p's live windows through point i,
    # E[p]    = sum of V[...] over p's live windows. Index -1 = White.
    b0 = board.ravel().tolist()
    cb, cw = [0] * NW, [0] * NW
    for w in range(NW):
        for j in windows[w]:
            if b0[j] == 1:
                cb[w] += 1
            elif b0[j] == -1:
                cw[w] += 1
    SB, SW, eb, ew = [0] * N, [0] * N, 0, 0
    for w in range(NW):
        x, y = cb[w], cw[w]
        if y == 0:
            eb += V[x]
            for j in windows[w]:
                SB[j] += A[x]
        if x == 0:
            ew += V[y]
            for j in windows[w]:
                SW[j] += A[y]
    st0 = (b0, [None, cb, cw], [None, SB, SW], [0, eb, ew])

    # adaptive thinking time: the competition breaks ties by total time
    hot = max([cb[w] for w in range(NW) if cw[w] == 0] +
              [cw[w] for w in range(NW) if cb[w] == 0] + [0])
    if n_stones < 4 or hot <= 1:
        BUDGET = 0.3                    # opening / nothing left to fight for
    elif hot == 2:
        BUDGET = 0.8
    else:
        BUDGET = 1.6 if me == 1 else 1.0  # Black must win, White must hold
    BUDGET *= 0.4 + 0.6 * b0.count(0) / N  # fewer chances as the board fills
    deadline = t_start + BUDGET

    def play(st, i, p):
        b, C, S, E = st
        b[i] = p
        own, opp, So, Sx = C[p], C[-p], S[p], S[-p]
        for w in cell_wins[i]:
            k, m = own[w], opp[w]
            own[w] = k + 1
            if m == 0:
                d = A[k + 1] - A[k]
                for j in windows[w]:
                    So[j] += d
                E[p] += V[k + 1] - V[k]
            if k == 0:
                d = A[m]
                for j in windows[w]:
                    Sx[j] -= d
                E[-p] -= V[m]

    def unplay(st, i, p):
        b, C, S, E = st
        b[i] = 0
        own, opp, So, Sx = C[p], C[-p], S[p], S[-p]
        for w in cell_wins[i]:
            k, m = own[w] - 1, opp[w]
            own[w] = k
            if m == 0:
                d = A[k + 1] - A[k]
                for j in windows[w]:
                    So[j] -= d
                E[p] -= V[k + 1] - V[k]
            if k == 0:
                d = A[m]
                for j in windows[w]:
                    Sx[j] += d
                E[-p] += V[m]

    def copy(st):
        b, C, S, E = st
        return (b[:], [None, C[1][:], C[-1][:]],
                [None, S[1][:], S[-1][:]], E[:])

    def is_win(b, i, p):
        """Would a stone of p at i form EXACTLY five in a row?"""
        for d in range(4):
            n, j = 1, nxt[d][i]
            while j >= 0 and b[j] == p:
                n += 1
                j = nxt[d][j]
            j = prv[d][i]
            while j >= 0 and b[j] == p:
                n += 1
                j = prv[d][j]
            if n == 5:
                return True
        return False

    def all_wins(st, p):
        b, Sp = st[0], st[2][p]
        return [i for i in RN if Sp[i] >= A4 and b[i] == 0
                and is_win(b, i, p)]

    def new_wins(st, i, p):
        """Winning points of p created by p's stone at i."""
        b, C = st[0], st[1]
        own, opp, res = C[p], C[-p], set()
        for w in cell_wins[i]:
            if own[w] == 4 and opp[w] == 0:
                for j in windows[w]:
                    if b[j] == 0:
                        if is_win(b, j, p):
                            res.add(j)
                        break
        return res

    budget = [0]
    def vcf(st, p, depth, path=(), failed=None):
        """Find a sequence of fours for p (to move) that wins by force.
        Precondition: the opponent has no four on the board."""
        if failed is None:
            failed = set()
        budget[0] -= 1
        if budget[0] < 0 or depth == 0:
            return None
        b, Sp = st[0], st[2][p]
        cand = [i for i in RN if Sp[i] >= A3 and b[i] == 0]
        cand.sort(key=Sp.__getitem__, reverse=True)
        for i in cand:
            play(st, i, p)
            W = new_wins(st, i, p)
            if len(W) >= 2:                    # open four / double four
                unplay(st, i, p)
                return [i]
            if W:
                j = W.pop()                    # the forced reply
                key2 = frozenset(path + (i, j))
                if key2 not in failed and not is_win(b, j, -p):
                    play(st, j, -p)
                    if not new_wins(st, j, -p):
                        seq = vcf(st, p, depth - 1, path + (i, j), failed)
                        if seq is not None:
                            unplay(st, j, -p)
                            unplay(st, i, p)
                            return [i, j] + seq
                        failed.add(key2)
                    unplay(st, j, -p)
            unplay(st, i, p)
            if budget[0] < 0:
                break
        return None

    def ranked(st, p, k):
        b, S = st[0], st[2]
        Sp, So, aw, dw = S[p], S[-p], ATTW[p], DEFW[p]
        mv = [i for i in RN if b[i] == 0]
        mv.sort(key=lambda i: Sp[i] * aw + So[i] * dw, reverse=True)
        return mv[:k]

    def gen_moves(st, p, k):
        """Candidate moves at a tree node (forced moves first)."""
        w = all_wins(st, p)
        if w:
            return w[:1]
        w = all_wins(st, -p)
        if w:
            return w[:1]
        return ranked(st, p, k)

    # ---------- 3. tactical layer ----------
    if n_stones == 0:                       # opening: central, well-connected
        best_i, best_v = 0, -1e9
        for i in RN:
            r, c = divmod(i, NC)
            v = len(cell_wins[i]) - 0.5 * (abs(r - (NR - 1) / 2)
                                           + abs(c - (NC - 1) / 2))
            if v > best_v:
                best_i, best_v = i, v
        return divmod(best_i, NC)

    w = all_wins(st0, me)                   # win now
    if w:
        return divmod(w[0], NC)
    w = all_wins(st0, -me)                  # block the opponent's five
    if w:
        return divmod(max(w, key=lambda i: st0[2][me][i]), NC)

    work = copy(st0)
    budget[0] = 5000
    seq = vcf(work, me, 12)                 # own VCF -> play it
    if seq:
        return divmod(seq[0], NC)

    cands = ranked(st0, me, ROOT_K)
    budget[0] = 3000
    opp_seq = vcf(work, -me, 12)            # does the opponent threaten VCF?
    if opp_seq:
        extra = opp_seq + [i for i in RN if work[0][i] == 0
                           and st0[2][me][i] >= A3]   # counter-fours
        for i in extra:
            if i not in cands:
                cands.append(i)

        def refuted(m):
            """True if after our move m the opponent has no VCF."""
            play(work, m, me)
            W = new_wins(work, m, me)
            ok = True
            if len(W) == 1:                 # our four: forced reply first
                j = W.pop()
                if is_win(work[0], j, -me):
                    ok = False
                else:
                    play(work, j, -me)
                    if new_wins(work, j, -me):
                        ok = False
                    else:
                        budget[0] = 600
                        ok = vcf(work, -me, 10) is None
                    unplay(work, j, -me)
            elif not W:
                budget[0] = 600
                ok = vcf(work, -me, 10) is None
            unplay(work, m, me)
            return ok

        safe = []
        for m in cands:
            if time.time() > deadline - 0.6:
                break
            if refuted(m):
                safe.append(m)
        if safe:
            cands = safe[:ROOT_K]
    if len(cands) == 1:
        return divmod(cands[0], NC)

    # ---------- 4. Monte Carlo tree search ----------
    rnd = np.random.default_rng().random(60000).tolist()
    rp = [0]

    def rand_int(n):
        rp[0] = (rp[0] + 1) % 60000
        return int(rnd[rp[0]] * n)

    def leaf_value(E, p, empties):
        s = E[1] - E[-1] + 25.0 * p                 # Black's view + tempo
        s -= 60.0 * (1.0 - empties / N)             # full board -> White
        s = max(-3000.0, min(3000.0, s)) / 120.0
        vb = 1.0 / (1.0 + 2.718281828459045 ** (-s))
        return vb if me == 1 else 1.0 - vb

    WHITE = 1.0 if me == -1 else 0.0               # value of a full board

    def rollout(st, p, empties):
        b, S, E = st[0], st[2], st[3]
        for _ in range(ROLL):
            if empties == 0:
                return WHITE
            Sp, So, aw, dw = S[p], S[-p], ATTW[p], DEFW[p]
            sc = [Sp[i] * aw + So[i] * dw if b[i] == 0 else -1.0
                  for i in RN]
            i = max(RN, key=sc.__getitem__)
            if Sp[i] >= A4 or So[i] >= A4:          # fours on the board
                if all_wins(st, p):
                    return 1.0 if p == me else 0.0
                blk = all_wins(st, -p)
                if len(blk) >= 2:
                    return 0.0 if p == me else 1.0
                if blk:
                    i = blk[0]
            else:
                thr = sc[i] * 0.7
                pool = [j for j in RN if sc[j] >= thr]
                i = pool[rand_int(len(pool))]
            play(st, i, p)
            empties -= 1
            p = -p
        return leaf_value(E, p, empties)

    class Node:
        __slots__ = ('move', 'player', 'parent', 'children',
                     'untried', 'N', 'W', 'terminal')

        def __init__(self, move, player, parent):
            self.move, self.player, self.parent = move, player, parent
            self.children, self.untried = [], None
            self.N, self.W = 0, 0.0
            self.terminal = None        # value for self.player if decided

    root = Node(None, -me, None)
    root.untried = cands[::-1]          # pop() returns the best first
    empties0 = b0.count(0)
    log, sqrt = np.log, np.sqrt

    while time.time() < deadline:
        st = copy(st0)
        empties, node, p = empties0, root, me

        # (1) Selection
        while node.terminal is None and not node.untried and node.children:
            lnN = log(node.N)
            node = max(node.children, key=lambda ch:
                       ch.W / ch.N + C_UCT * sqrt(lnN / ch.N))
            play(st, node.move, node.player)
            empties -= 1
            p = -node.player

        # (2) Expansion (+ tiny VCF check to prove nodes)
        if node.terminal is None:
            if node.untried is None:
                node.untried = gen_moves(st, p, NODE_K)[::-1]
            if node.untried:
                i = node.untried.pop()
                win = is_win(st[0], i, p)
                play(st, i, p)
                empties -= 1
                child = Node(i, p, node)
                if win:
                    child.terminal = 1.0
                elif empties == 0:
                    child.terminal = 1.0 if p == -1 else 0.0
                elif not new_wins(st, i, p):
                    budget[0] = 40
                    if vcf(st, -p, 6) is not None:
                        child.terminal = 0.0     # opponent wins by force
                node.children.append(child)
                node = child
                p = -p

        # (3) Simulation
        if node.terminal is not None:
            v = node.terminal
        else:
            vr = rollout(st, p, empties)
            v = vr if node.player == me else 1.0 - vr

        # (4) Backpropagation
        while node is not None:
            node.N += 1
            node.W += v
            v = 1.0 - v
            node = node.parent

        # early stop: proven move, or the leader can no longer be caught
        if not root.untried and root.N & 31 == 0:
            alive = [ch for ch in root.children if ch.terminal != 0.0]
            if len(alive) <= 1 or any(ch.terminal == 1.0 for ch in alive):
                break
            now = time.time()
            rate = root.N / max(now - t_start, 1e-3)
            n1, n2 = sorted(ch.N for ch in alive)[-2:][::-1]
            if n1 - n2 > rate * (deadline - now) or (
                    root.N > 1500 and n1 > 0.65 * root.N):
                break

    kids = [ch for ch in root.children if ch.terminal != 0.0] or root.children
    if kids:
        best = max(kids, key=lambda ch: (ch.terminal == 1.0, ch.N))
        r, c = divmod(best.move, NC)
    else:
        r, c = divmod(cands[0], NC)
    ###########################################################################
    return r, c

### TODO
def check_result(state):
    """ Given the current state=(board, edgeH, edgeV),
        this function checks if a player has already won the game.
        
        This function returns (gameover, winning_line).
        
        gameover: bool
            * True if a player has won or the game ends in a draw.
            * False if the game has not yet ended.
        
        winning_line: a 5*2 NumPy array
            * The positions (r, c) of the five stones that make a player win.
            * If no one wins (yet), its 10 elements are all -1.
            
        You can write between the two rows of #.
    """
    ###########################################################################
    board, edgeH, edgeV = state
    NR, NC = board.shape

    def connected(r, c, dr, dc):
        """Are (r, c) and (r+dr, c+dc) connected on this board?"""
        r2, c2 = r + dr, c + dc
        if not (0 <= r2 < NR and 0 <= c2 < NC):
            return False
        if dr == 0:                        # horizontal neighbour
            return bool(edgeH[r, min(c, c2)])
        if dc == 0:                        # vertical neighbour
            return bool(edgeV[min(r, r2), c])
        return True                        # diagonals are always connected

    for r in range(NR):
        for c in range(NC):
            p = board[r, c]
            if p == 0:
                continue
            for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
                # count each maximal line only once: start from its first stone
                if connected(r, c, -dr, -dc) and board[r - dr, c - dc] == p:
                    continue
                line = [(r, c)]
                rr, cc = r, c
                while connected(rr, cc, dr, dc) and board[rr + dr, cc + dc] == p:
                    rr, cc = rr + dr, cc + dc
                    line.append((rr, cc))
                if len(line) == 5:         # EXACTLY five (six or more: no win)
                    return True, np.array(line)

    if not (board == 0).any():             # board full -> draw
        return True, np.ones((5, 2), dtype=int) * -1
    ###########################################################################
    return False, np.ones((5, 2)) * -1

### TODO
def main(human_color):
    """ This function is the cornerstone of the program.
        In short, it creates a game window, initializes the game,
        and updates the game according to two players' movements.
        
        If human_color = +1, you are Black, and the computer is White.
        If human_color = -1, you are White, and the computer is Black.
        Otherwise, the window is closed.
       (Optionally, it shows a game between the computer and itself.)
        
        The computer places its stones according to best_move(state, color).
        
        Several variables (running, gameover, congratulated, previous_move)
        have been defined for you.
        You must update them according to the progress of the game.
        
        You can write between the two rows of #.
    """
    pg.init()
    board = np.zeros((NUM_OF_ROWS, NUM_OF_COLS)).astype(int)

    random = np.random.random
    edgeH = random((NUM_OF_ROWS, NUM_OF_COLS-1)) < CONNECTIVITY_HORIZONTAL
    edgeV = random((NUM_OF_ROWS-1, NUM_OF_COLS)) < CONNECTIVITY_VERTICAL

    state = (board, edgeH, edgeV)
    surface = draw_board(state)
    
    running = True # turns False once you try to close the game window
    gameover = False # turns True once the game has ended
    congratulated = False # turns True once the game result is printed
    
    previous_move = None # after the first move, it stores the position
                         # (r, c) at which a stone has just been placed
    
    ###########################################################################   
    if human_color in (+1, -1):
        computer_colors = (-human_color,)
    else:
        computer_colors = (+1, -1)   # optional task (h): computer vs computer
        # (if you skip task (h), use instead:  running = False)

    turn = +1                        # Black moves first
    winning_line = np.ones((5, 2), dtype=int) * -1

    def place_stone(r, c, color):
        """Put a stone on the board and move the highlight to it."""
        nonlocal previous_move
        board[r, c] = color
        if previous_move is not None:          # redraw old stone w/o border
            pr, pc = previous_move
            draw_stone(surface, pr, pc, board[pr, pc], highlight=False)
        draw_stone(surface, r, c, color, highlight=True)
        previous_move = (r, c)

    while running:
        # ---- 1. handle window events (close button, human clicks) ----
        for event in pg.event.get():
            if event.type == pg.QUIT:
                running = False

            if (event.type == pg.MOUSEBUTTONDOWN and not gameover
                    and turn not in computer_colors):
                x, y = event.pos
                r = round((y - PAD_y) / SEP_y)
                c = round((x - PAD_x) / SEP_x)
                if (0 <= r < NUM_OF_ROWS and 0 <= c < NUM_OF_COLS
                        and board[r, c] == 0):          # valid & empty
                    place_stone(r, c, turn)
                    gameover, winning_line = check_result(state)
                    turn = -turn

        # ---- 2. computer's turn ----
        if running and not gameover and turn in computer_colors:
            r, c = best_move(state, turn)
            if not (0 <= r < NUM_OF_ROWS and 0 <= c < NUM_OF_COLS
                    and board[r, c] == 0):              # safety fallback
                r, c = np.argwhere(board == 0)[0]
            place_stone(int(r), int(c), turn)
            gameover, winning_line = check_result(state)
            turn = -turn
            pg.event.clear(pg.MOUSEBUTTONDOWN)  # ignore clicks made while thinking

        # ---- 3. game over: highlight winning line, print result once ----
        if gameover and not congratulated:
            winning_line = np.asarray(winning_line).astype(int)
            if winning_line[0, 0] >= 0:
                winner = board[winning_line[0, 0], winning_line[0, 1]]
                for r, c in winning_line:
                    draw_stone(surface, r, c, winner, highlight=True)
            else:
                winner = 0                       # draw
            print_result(surface, winner)
            congratulated = True                 # window is now locked

        time.sleep(0.01)                         # avoid 100% CPU busy loop
    ###########################################################################
    
    pg.quit()
    return state

if __name__ == '__main__':
    
    SEED = 5002 # used to initalize board; you can change it
    WINDOW_CAPTION += f' (seed: {SEED})'
    
    np.random.seed(SEED)
    state = main(human_color=+1)