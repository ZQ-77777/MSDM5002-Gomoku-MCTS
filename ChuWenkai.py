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
    """Self-contained tactical MCTS-Solver with incremental exact-five rules.

    Competition contract: depends only on np, time, and Python built-ins.
    Does not access GUI state, constants, other functions, files, or caches.
    The input arrays are read-only from this function's perspective.
    Returns (-1, -1) for a terminal board; otherwise returns a legal point.
    """
    started = time.perf_counter()
    hard_deadline = started + 4.35
    if color not in (-1, 1):
        raise ValueError('color must be +1 or -1')
    board, edgeH, edgeV = state
    rows, cols = board.shape
    size = rows * cols
    us = 0 if color == 1 else 1
    them = 1 - us
    stones = [int(value) for value in np.asarray(board).reshape(-1)]
    full = (1 << size) - 1
    occupied = [0, 0]
    for p, value in enumerate(stones):
        if value:
            occupied[0 if value == 1 else 1] |= 1 << p
    empty = full ^ (occupied[0] | occupied[1])
    if not empty:
        return -1, -1

    def points(bits):
        result = []
        while bits:
            bit = bits & -bits
            result.append(bit.bit_length() - 1)
            bits ^= bit
        return result

    def linked(r, c, dr, dc):
        if dr == 0:
            return bool(edgeH[r, c])
        if dc == 0:
            return bool(edgeV[r, c])
        return True

    # Geometry is rebuilt from this call's edges. No persistent global state
    # or function attributes are needed, even when games are interleaved.
    masks, borders, cells = [], [], []
    affected = [[] for _ in range(size)]
    for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
        for r in range(rows):
            for c in range(cols):
                rr, cc = r + 4 * dr, c + 4 * dc
                if not (0 <= rr < rows and 0 <= cc < cols):
                    continue
                if not all(linked(r + k * dr, c + k * dc, dr, dc)
                           for k in range(4)):
                    continue
                line = [(r + k * dr) * cols + c + k * dc for k in range(5)]
                boundary = []
                pr, pc = r - dr, c - dc
                nr, nc = rr + dr, cc + dc
                if (0 <= pr < rows and 0 <= pc < cols and
                        linked(pr, pc, dr, dc)):
                    boundary.append(pr * cols + pc)
                if (0 <= nr < rows and 0 <= nc < cols and
                        linked(rr, cc, dr, dc)):
                    boundary.append(nr * cols + nc)
                index = len(masks)
                masks.append(sum(1 << p for p in line))
                borders.append(sum(1 << p for p in boundary))
                cells.append(line)
                for p in line + boundary:
                    affected[p].append(index)
    if not masks:
        return divmod(points(empty)[0], cols)

    # Integer scores support cheap reversible updates. Connected boundary
    # cells participate in affected[], so extending five into six removes wins.
    weights = (0, 2, 20, 220, 8000, 0)
    central = [1. / (1. + abs(p // cols - (rows - 1) / 2.) +
                     abs(p % cols - (cols - 1) / 2.)) + .015 * len(affected[p])
               for p in range(size)]
    rank_cache = {}
    solved_cache = {}

    class Position:
        def __init__(self):
            self.bits = occupied.copy()
            self.empty = empty
            self.score = [[0] * size for _ in range(2)]
            self.level = [[-1] * len(masks) for _ in range(2)]
            self.threat_cell = [[-1] * len(masks) for _ in range(2)]
            self.threat_count = [[0] * size for _ in range(2)]
            self.threats = [0, 0]
            self.wins = [0, 0]
            self.total = [0, 0]
            self.potential = [0, 0]
            for wid in range(len(masks)):
                self.refresh(wid)

        def refresh(self, wid):
            mask, boundary = masks[wid], borders[wid]
            for side in (0, 1):
                own, other = self.bits[side], self.bits[1 - side]
                old = self.level[side][wid]
                level = -1 if (other & mask or own & boundary) else (own & mask).bit_count()
                new_threat = ((mask & self.empty).bit_length() - 1) if level == 4 else -1
                old_threat = self.threat_cell[side][wid]
                if old_threat != new_threat:
                    if old_threat >= 0:
                        self.threat_count[side][old_threat] -= 1
                        if not self.threat_count[side][old_threat]:
                            self.threats[side] &= ~(1 << old_threat)
                    if new_threat >= 0:
                        self.threat_count[side][new_threat] += 1
                        self.threats[side] |= 1 << new_threat
                    self.threat_cell[side][wid] = new_threat
                if old != level:
                    self.potential[side] += int(level >= 0) - int(old >= 0)
                    delta = (weights[level] if level >= 0 else 0) - (weights[old] if old >= 0 else 0)
                    if delta:
                        self.total[side] += delta
                        score = self.score[side]
                        for p in cells[wid]:
                            score[p] += delta
                    self.wins[side] += int(level == 5) - int(old == 5)
                    self.level[side][wid] = level

        def play(self, p, side):
            bit = 1 << p
            self.bits[side] |= bit
            self.empty &= ~bit
            for wid in affected[p]:
                self.refresh(wid)

        def undo(self, p, side):
            bit = 1 << p
            self.bits[side] &= ~bit
            self.empty |= bit
            for wid in affected[p]:
                self.refresh(wid)

        def outcome(self):
            if self.wins[0]:
                return 0
            if self.wins[1] or not self.empty:
                return 1  # competition: White wins a full-board draw
            return -1

        def ranked(self, side, bits=None):
            key = (self.bits[0], self.bits[1], side)
            if bits is None and key in rank_cache:
                return rank_cache[key]
            legal = points(self.empty if bits is None else bits & self.empty)
            own, other = self.score[side], self.score[1 - side]
            ordered = sorted(legal, key=lambda p: own[p] + 1.05 * other[p] + central[p], reverse=True)
            if bits is None and len(rank_cache) < 4096:
                rank_cache[key] = ordered
            return ordered

        def proven(self):
            result = self.outcome()
            # Invalid Black windows can never become valid as stones are
            # only added. No viable Black window proves White wins eventually.
            return 1 if result < 0 and not self.potential[0] else result

        def forcing(self, side):
            bits = 0
            for wid, level in enumerate(self.level[side]):
                if level == 3:
                    bits |= masks[wid] & self.empty
            return self.ranked(side, bits)

    position = Position()
    if position.outcome() >= 0:
        return -1, -1
    if position.threats[us]:
        return divmod(position.ranked(us, position.threats[us])[0], cols)
    threats = position.threats[them]
    if threats:
        # With no immediate own win, a single enemy winning point forces a
        # block. Two distinct points cannot both be blocked in one move.
        return divmod(position.ranked(us, threats)[0], cols)
    legal = position.ranked(us)
    if position.proven() >= 0:
        return divmod(legal[0], cols)  # strategic proof, not GUI game-over
    if len(legal) == 1:
        return divmod(legal[0], cols)

    # A proof search explores forcing attacks: every defender turn must have
    # exactly one legal saving reply, or two distinct threats prove a fork.
    # Failure/time/depth cutoff means UNKNOWN, never a proven loss.
    proof_cache = {}

    def forced_win(side, depth, deadline):
        if time.perf_counter() >= deadline:
            return None
        own_threats = position.threats[side]
        if own_threats:
            return position.ranked(side, own_threats)[0]
        enemy_threats = position.threats[1 - side]
        if enemy_threats.bit_count() > 1 or depth < 2:
            return None
        key = (position.bits[0], position.bits[1], side, depth)
        if key in proof_cache:
            return proof_cache[key]
        choices = (points(enemy_threats) if enemy_threats else position.forcing(side))
        for move in choices:
            if time.perf_counter() >= deadline:
                return None
            position.play(move, side)
            won = position.proven() == side
            if not won and position.proven() < 0 and not position.threats[1 - side]:
                replies = position.threats[side]
                if replies.bit_count() > 1:
                    won = True
                elif replies and depth > 2:
                    reply = replies.bit_length() - 1
                    position.play(reply, 1 - side)
                    if position.proven() == side:
                        won = True
                    elif position.proven() < 0:
                        won = forced_win(side, depth - 2, deadline) is not None
                    position.undo(reply, 1 - side)
            position.undo(move, side)
            if won:
                proof_cache[key] = move
                return move
        if time.perf_counter() < deadline:
            proof_cache[key] = None
        return None

    attacking = position.forcing(us)
    defending = position.forcing(them)
    tactical = bool(attacking or defending)
    proof_deadline = min(started + (.16 if tactical else .03), hard_deadline)
    winning_move = forced_win(us, 8, proof_deadline) if attacking else None
    if winning_move is not None:
        return divmod(winning_move, cols)

    def exact_search(side, deadline):
        """Return a proved winner/move; -1 means unresolved, including timeout."""
        key = (position.bits[0], position.bits[1], side)
        if key in solved_cache:
            return solved_cache[key]
        result = position.proven()
        if result >= 0:
            return result, None
        if time.perf_counter() >= deadline:
            return -1, None
        own, enemy = position.threats[side], position.threats[1 - side]
        if own:
            answer = (side, position.ranked(side, own)[0])
            solved_cache[key] = answer
            return answer
        if enemy.bit_count() > 1:
            return 1 - side, position.ranked(side, enemy)[0]
        moves = points(enemy) if enemy else position.ranked(side)
        unresolved = False
        for move in moves:
            if time.perf_counter() >= deadline:
                return -1, None
            position.play(move, side)
            winner, _ = exact_search(1 - side, deadline)
            position.undo(move, side)
            if winner == side:
                solved_cache[key] = (side, move)
                return side, move
            unresolved |= winner < 0
        if unresolved:
            return -1, None
        solved_cache[key] = (1 - side, moves[0])
        return solved_cache[key]

    if position.empty.bit_count() <= 7:
        winner, move = exact_search(us, min(started + .30, hard_deadline))
        if winner >= 0 and move is not None:
            return divmod(move, cols)

    # Probe dangerous root replies before spending time on ordinary playouts.
    # Only a discovered forcing win refutes a move; timeout is never 'safe'.
    refuted, danger = set(), None
    if defending:
        defense_deadline = min(started + .28, hard_deadline)
        danger = forced_win(them, 6, min(defense_deadline, time.perf_counter() + .035))
        if danger is not None:
            probes = list(dict.fromkeys([danger] + legal[:12] + defending[:8]))
            for move in probes:
                if time.perf_counter() >= defense_deadline:
                    break
                position.play(move, us)
                if position.proven() == us:
                    position.undo(move, us)
                    return divmod(move, cols)
                proof = forced_win(them, 6, min(defense_deadline, time.perf_counter() + .012))
                if proof is not None:
                    refuted.add(move)
                    solved_cache[(position.bits[0], position.bits[1], them)] = (them, proof)
                position.undo(move, us)

    # Nodes store exact proof results separately from sampled rewards. All
    # non-forced legal actions remain available through progressive widening.
    # Only exhausting ALL legal actions can prove a node lost.
    class Node:
        def __init__(self, side, move=None):
            self.side, self.move = side, move
            self.children = []
            self.visits, self.total = 0, 0.
            self.key = (position.bits[0], position.bits[1], side)
            self.solved = position.proven()
            self.best = None
            self.moves = []
            if self.key in solved_cache:
                self.solved, self.best = solved_cache[self.key]
                return
            if self.solved >= 0:
                return
            own = position.threats[side]
            enemy = position.threats[1 - side]
            if own:
                self.solved = side
                self.best = position.ranked(side, own)[0]
            elif enemy.bit_count() > 1:
                self.solved = 1 - side
            elif enemy:
                # Every omitted action loses immediately; this reduction is
                # complete for proving wins AND losses.
                self.moves = points(enemy)
            else:
                self.moves = position.ranked(side)

    root = Node(us)
    root.moves.sort(key=lambda p: (p in refuted, p != danger))
    stone_count = size - position.empty.bit_count()
    base_budget = (.18 if stone_count < 6 else .38) + (.20 if tactical else 0.)
    max_budget = (.85 if not tactical else 1.35)
    if position.empty.bit_count() <= 16:
        base_budget = .28
    deadline = min(started + max_budget, hard_deadline)
    random_values = np.random.random(2048)
    random_index = 0

    def random_number():
        nonlocal random_values, random_index
        if random_index == len(random_values):
            random_values = np.random.random(2048)
            random_index = 0
        value = float(random_values[random_index])
        random_index += 1
        return value

    def update_proof(node):
        if node.solved >= 0:
            return
        for child in node.children:
            if child.solved == node.side:
                node.solved, node.best = node.side, child.move
                solved_cache[node.key] = (node.solved, node.best)
                return
        if (len(node.children) == len(node.moves) and node.children and
                all(child.solved == 1 - node.side for child in node.children)):
            node.solved = 1 - node.side
            solved_cache[node.key] = (node.solved, node.moves[0])

    iterations, stable, last_leader = 0, 0, None
    while time.perf_counter() < deadline and iterations < 12000 and root.solved < 0:
        history, path = [], [root]
        node = root
        while node.solved < 0:
            unsolved = [child for child in node.children if child.solved < 0]
            width = min(len(node.moves), 4 + int(node.visits ** .5))
            if len(node.children) < len(node.moves) and (len(node.children) < width or not unsolved):
                move = node.moves[len(node.children)]
                position.play(move, node.side)
                history.append((move, node.side))
                child = Node(1 - node.side, move)
                node.children.append(child)
                node = child
                path.append(node)
                # A depth-two tactical proof at newly expanded nodes detects
                # forks that biased playouts might otherwise underestimate.
                if node.solved < 0 and not position.threats[1 - node.side]:
                    proof = forced_win(node.side, 6 if len(path) == 2 else 2,
                                       min(deadline, time.perf_counter() + (.012 if len(path) == 2 else .006)))
                    if proof is not None:
                        node.solved, node.best = node.side, proof
                        solved_cache[node.key] = (node.solved, proof)
                if node.solved < 0 and position.empty.bit_count() <= 5:
                    winner, move = exact_search(node.side, min(deadline, time.perf_counter() + .008))
                    if winner >= 0:
                        node.solved, node.best = winner, move
                break
            if not unsolved:
                update_proof(node)
                break
            log_n = float(np.log(max(2, node.visits)))
            sign = 1. if node.side == us else -1.
            node_choice = max(unsolved, key=lambda child:
                sign * child.total / child.visits +
                1.25 * (log_n / child.visits) ** .5)
            position.play(node_choice.move, node.side)
            history.append((node_choice.move, node.side))
            node = node_choice
            path.append(node)

        side, result = node.side, node.solved
        for depth in range(40):
            if result >= 0 or time.perf_counter() >= deadline:
                break
            result = position.proven()
            if result >= 0:
                break
            own = position.threats[side]
            enemy = position.threats[1 - side]
            if depth >= 20 and not own and not enemy:
                break  # finish tactical continuations, shorten quiet rollouts
            if own:
                result = side
                break
            if enemy.bit_count() > 1:
                result = 1 - side
                break
            if enemy:
                move = enemy.bit_length() - 1
            else:
                choices = position.ranked(side)[:5]
                value = random_number()
                rank = 0 if value < .60 else 1 if value < .80 else 2 if value < .91 else 3 if value < .97 else 4
                move = choices[min(rank, len(choices) - 1)]
            position.play(move, side)
            history.append((move, side))
            side = 1 - side
        if result < 0:
            result = position.proven()
        if result >= 0:
            reward = 1. if result == us else -1.
        else:
            own, other = position.total[us], position.total[them]
            reward = .5 * (own - other) / (own + other + 300.)
        # Rollout outcomes update statistics only. They never become proofs.
        for move, side in reversed(history):
            position.undo(move, side)
        for ancestor in reversed(path):
            ancestor.visits += 1
            ancestor.total += reward
            update_proof(ancestor)
        iterations += 1

        if iterations % 24 == 0 and root.children:
            available = [child for child in root.children if child.solved != them]
            if not available:
                available = root.children
            leaders = sorted(available, key=lambda child: child.visits, reverse=True)
            leader = leaders[0]
            stable = stable + 1 if leader.move == last_leader else 0
            last_leader = leader.move
            elapsed = time.perf_counter() - started
            # Stability is a heuristic time-saving condition, not a proof.
            if elapsed >= base_budget and iterations >= 72 and stable >= 2:
                second = leaders[1] if len(leaders) > 1 else None
                margin = (leader.total / leader.visits - second.total / second.visits) if second else 1.
                if second is None or leader.visits >= 1.35 * second.visits and margin >= .10:
                    break

    if root.solved == us and root.best is not None:
        move = root.best
    elif root.children:
        available = [child for child in root.children if child.solved != them]
        chosen = max(available or root.children,
                     key=lambda child: (child.visits, child.total / child.visits))
        move = chosen.move
    else:
        move = legal[0]
    return divmod(int(move), cols)

### TODO
def check_result(state):
    """Return terminal status and exactly five connected winning coordinates.

    A maximal connected run must have length five, not six or more. A missing
    horizontal/vertical edge splits a run; diagonal edges always exist.
    A full-board draw returns True and the all-minus-one sentinel.
    """
    board, edgeH, edgeV = state
    rows, cols = board.shape
    no_line = np.full((5, 2), -1, dtype=int)

    def linked(r, c, dr, dc):
        if dr == 0:
            return bool(edgeH[r, min(c, c + dc)])
        if dc == 0:
            return bool(edgeV[min(r, r + dr), c])
        return True

    for r in range(rows):
        for c in range(cols):
            color = board[r, c]
            if color == 0:
                continue
            for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
                pr, pc = r - dr, c - dc
                if (0 <= pr < rows and 0 <= pc < cols and
                        board[pr, pc] == color and linked(pr, pc, dr, dc)):
                    continue  # only inspect the start of a maximal run
                line = [(r, c)]
                rr, cc = r, c
                while True:
                    nr, nc = rr + dr, cc + dc
                    if not (0 <= nr < rows and 0 <= nc < cols):
                        break
                    if board[nr, nc] != color or not linked(rr, cc, dr, dc):
                        break
                    line.append((nr, nc))
                    rr, cc = nr, nc
                    if len(line) > 5:
                        break
                if len(line) == 5:
                    return True, np.asarray(line, dtype=int)
    return not bool(np.any(board == 0)), no_line

### TODO
def main(human_color):
    """Run human versus computer; invalid human colors close the window.

    Both players' newest moves are highlighted. Finished boards stay locked
    until the player chooses another round or exits. Returns the final state.
    """
    pg.init()
    board = np.zeros((NUM_OF_ROWS, NUM_OF_COLS)).astype(int)
    random = np.random.random
    edgeH = random((NUM_OF_ROWS, NUM_OF_COLS-1)) < CONNECTIVITY_HORIZONTAL
    edgeV = random((NUM_OF_ROWS-1, NUM_OF_COLS)) < CONNECTIVITY_VERTICAL
    state = (board, edgeH, edgeV)
    surface = draw_board(state)
    running = human_color in (-1, 1)
    gameover = False
    congratulated = False
    previous_move = None
    turn = +1
    winning_line = np.full((5, 2), -1, dtype=int)
    clock = pg.time.Clock()

    # Keep the result and winning stones visible; controls occupy the top
    # margin to the right of the skeleton's result text.
    available_fonts = set(pg.font.get_fonts())
    chinese_font = next((name for name in (
        'microsoftyahei', 'simhei', 'pingfangsc', 'notosanscjksc',
        'wenquanyimicrohei') if name in available_fonts), None)
    font_size = max(10, min(18, int(PAD_y * .4), WINDOW_WIDTH // 32))
    controls_font = (pg.font.SysFont(chinese_font, font_size) if chinese_font
                     else pg.font.Font(None, font_size + 3))
    again_label = '再来一局 (R)' if chinese_font else 'Play again (R)'
    exit_label = '退出 (Esc)' if chinese_font else 'Exit (Esc)'
    gap = max(4, WINDOW_WIDTH // 80)
    button_height = controls_font.get_height() + 10
    again_width = controls_font.size(again_label)[0] + 20
    exit_width = controls_font.size(exit_label)[0] + 20
    exit_button = pg.Rect(WINDOW_WIDTH - gap - exit_width, 4,
                          exit_width, button_height)
    again_button = pg.Rect(exit_button.left - gap - again_width, 4,
                           again_width, button_height)

    def draw_controls():
        for rect, label, background in (
                (again_button, again_label, (48, 103, 68)),
                (exit_button, exit_label, (92, 70, 52))):
            pg.draw.rect(surface, background, rect, border_radius=5)
            text = controls_font.render(label, True, (255, 255, 255))
            surface.blit(text, text.get_rect(center=rect.center))
        pg.display.update()

    def restart():
        nonlocal board, edgeH, edgeV, state, surface, gameover
        nonlocal congratulated, previous_move, turn, winning_line
        board = np.zeros((NUM_OF_ROWS, NUM_OF_COLS), dtype=int)
        edgeH = random((NUM_OF_ROWS, NUM_OF_COLS-1)) < CONNECTIVITY_HORIZONTAL
        edgeV = random((NUM_OF_ROWS-1, NUM_OF_COLS)) < CONNECTIVITY_VERTICAL
        state = (board, edgeH, edgeV)
        surface = draw_board(state)
        gameover = False
        congratulated = False
        previous_move = None
        turn = +1
        winning_line = np.full((5, 2), -1, dtype=int)
        pg.display.set_caption(WINDOW_CAPTION)

    def place(r, c):
        nonlocal previous_move, turn, gameover, winning_line
        if previous_move is not None:
            pr, pc = previous_move
            draw_stone(surface, pr, pc, int(board[pr, pc]))
        board[r, c] = turn
        draw_stone(surface, r, c, turn, highlight=True)
        previous_move = (r, c)
        gameover, winning_line = check_result(state)
        turn = -turn

    try:
        while running:
            for event in pg.event.get():
                if event.type == pg.QUIT:
                    running = False
                    break
                if gameover:
                    if not congratulated:
                        continue  # wait until the result and controls are drawn
                    key = event.key if event.type == pg.KEYDOWN else None
                    click = (event.type == pg.MOUSEBUTTONDOWN and
                             event.button == 1)
                    if key == pg.K_r or (click and again_button.collidepoint(event.pos)):
                        restart()
                        # Discard the rest of this old round's event batch.
                        break
                    if key == pg.K_ESCAPE or (click and exit_button.collidepoint(event.pos)):
                        running = False
                        break
                    continue
                if (event.type == pg.MOUSEBUTTONDOWN and event.button == 1
                        and not gameover and turn == human_color):
                    x, y = event.pos
                    r = round((y - PAD_y) / SEP_y)
                    c = round((x - PAD_x) / SEP_x)
                    if (0 <= r < NUM_OF_ROWS and 0 <= c < NUM_OF_COLS
                            and abs(x - (PAD_x + c * SEP_x)) <= SEP_x * .45
                            and abs(y - (PAD_y + r * SEP_y)) <= SEP_y * .45
                            and board[r, c] == 0):
                        place(r, c)
            if not running:
                break
            if not gameover and turn != human_color:
                pg.display.set_caption(WINDOW_CAPTION + ' - Computer thinking...')
                r, c = best_move(state, turn)
                pg.display.set_caption(WINDOW_CAPTION)
                # A close request received during search takes priority.
                if pg.event.peek(pg.QUIT):
                    running = False
                    continue
                # Discard clicks made while the computer was thinking.
                pg.event.clear(pg.MOUSEBUTTONDOWN)
                if 0 <= r < NUM_OF_ROWS and 0 <= c < NUM_OF_COLS and board[r, c] == 0:
                    place(r, c)
                else:
                    raise RuntimeError('best_move returned an illegal move')
            if gameover and not congratulated:
                if winning_line[0, 0] >= 0:
                    winner = int(board[tuple(winning_line[0])])
                    for r, c in winning_line:
                        draw_stone(surface, int(r), int(c), winner, highlight=True)
                else:
                    winner = 0
                print_result(surface, winner)
                draw_controls()
                congratulated = True
            clock.tick(60)
    finally:
        pg.quit()
    return state

if __name__ == '__main__':
    
    SEED = 5002 # used to initalize board; you can change it
    WINDOW_CAPTION += f' (seed: {SEED})'
    
    np.random.seed(SEED)
    state = main(human_color=+1)