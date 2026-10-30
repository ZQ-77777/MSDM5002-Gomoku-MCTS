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

def best_move(state, color):
    """Choose a legal move using tactical checks and multi-level Monte Carlo tree search.

    The board and connectivity arrays are not modified by this function.
    The search is time-limited to stay within the five-second requirement.
    """
    source_board, edgeH, edgeV = state
    board = source_board.copy()
    start_time = time.perf_counter()
    deadline = start_time + 1.2  # adjusted below after root tactical evaluation
    opponent = -color
    rows, cols = board.shape
    directions = ((0, 1), (1, 0), (1, 1), (1, -1))

    empty_cells = [(r, c) for r in range(rows) for c in range(cols)
                   if board[r, c] == 0]
    if not empty_cells:
        return -1, -1

    # Prefer the centre on the opening move.
    if np.all(board == 0):
        return rows // 2, cols // 2

    def in_bounds(r, c):
        return 0 <= r < rows and 0 <= c < cols

    def linked(r, c, nr, nc, dr, dc):
        # Diagonal connections always exist; horizontal/vertical edges are random.
        if dr == 0:
            return bool(edgeH[r, min(c, nc)])
        if dc == 0:
            return bool(edgeV[min(r, nr), c])
        return True

    def run_length_at(bd, r, c, player, dr, dc):
        total = 1
        for sign in (-1, 1):
            rr, cc = r, c
            while True:
                nr, nc = rr + sign * dr, cc + sign * dc
                if not in_bounds(nr, nc) or bd[nr, nc] != player:
                    break
                if not linked(rr, cc, nr, nc, sign * dr, sign * dc):
                    break
                total += 1
                rr, cc = nr, nc
        return total

    def wins_if_played(bd, r, c, player):
        if bd[r, c] != 0:
            return False
        bd[r, c] = player
        won = any(run_length_at(bd, r, c, player, dr, dc) == 5
                  for dr, dc in directions)
        bd[r, c] = 0
        return won

    # Immediate win always takes priority.
    for r, c in empty_cells:
        if wins_if_played(board, r, c, color):
            return r, c

    # Find immediate opponent threats. If there is one, block it.
    opponent_wins = []
    for r, c in empty_cells:
        if wins_if_played(board, r, c, opponent):
            opponent_wins.append((r, c))
    if len(opponent_wins) == 1:
        return opponent_wins[0]

    def candidate_cells(bd):
        # Shift Boolean masks instead of visiting 25 neighbours per stone in
        # Python. Cost is bounded by board size, even in crowded positions.
        occupied = bd != 0
        if not np.any(occupied):
            return [(rows // 2, cols // 2)]
        padded = np.pad(occupied, 2)
        nearby = np.zeros_like(occupied)
        for dr in range(5):
            for dc in range(5):
                nearby |= padded[dr:dr + rows, dc:dc + cols]
        return [tuple(map(int, point))
                for point in np.argwhere(nearby & ~occupied)]

    def directional_score(bd, r, c, player, dr, dc):
        # Count the contiguous line through a hypothetical stone at (r, c).
        total = 1
        open_ends = 0
        for sign in (-1, 1):
            rr, cc = r, c
            while True:
                nr, nc = rr + sign * dr, cc + sign * dc
                if not in_bounds(nr, nc):
                    break
                if bd[nr, nc] != player:
                    if bd[nr, nc] == 0 and linked(rr, cc, nr, nc,
                                                   sign * dr, sign * dc):
                        open_ends += 1
                    break
                if not linked(rr, cc, nr, nc, sign * dr, sign * dc):
                    break
                total += 1
                rr, cc = nr, nc
        if total == 5:
            return 200000.0
        if total > 5:
            # Runs longer than five are not wins in this variant.
            return 0.0
        if total == 4:
            return 3500.0 if open_ends == 2 else (650.0 if open_ends == 1 else 80.0)
        if total == 3:
            return 320.0 if open_ends == 2 else (65.0 if open_ends == 1 else 8.0)
        if total == 2:
            return 32.0 if open_ends == 2 else (8.0 if open_ends == 1 else 1.0)
        return 2.0 if open_ends == 2 else 0.5

    def move_score(bd, r, c, player):
        if bd[r, c] != 0:
            return -1e12
        score = 0.0
        for dr, dc in directions:
            score += directional_score(bd, r, c, player, dr, dc)
        # Slight preference for moves near the centre, without dominating tactics.
        centre_r, centre_c = (rows - 1) / 2, (cols - 1) / 2
        distance = abs(r - centre_r) + abs(c - centre_c)
        score += max(0.0, 8.0 - distance * 0.25)
        return score

    def ranked_moves(bd, player, limit=8):
        candidates = candidate_cells(bd)
        scored = []
        for r, c in candidates:
            # Do not let nested rollout evaluation overrun the global budget.
            if time.perf_counter() >= deadline - 0.05:
                break
            if bd[r, c] != 0:
                continue
            # Blend attack and defence: a move may also occupy a valuable
            # point that would otherwise help the opponent.
            own = move_score(bd, r, c, player)
            defend = move_score(bd, r, c, -player)
            scored.append((own + 0.92 * defend, r, c))
        scored.sort(reverse=True)
        return [(r, c) for _, r, c in scored[:limit]]

    # If the opponent has multiple immediate winning points, block the most
    # useful one; no single move can stop every independent threat.
    if opponent_wins:
        best_block = max(opponent_wins,
                         key=lambda p: move_score(board, p[0], p[1], color))
        return best_block

    root_moves = ranked_moves(board, color, limit=12)
    if not root_moves:
        return empty_cells[0]

    # Every node stores values from the root player's perspective. At opponent
    # nodes UCT maximises 1-Q, so selection models an adversarial opponent.
    def node(player, move=None):
        return dict(player=player, move=move, visits=0, value=0.0,
                    children=[], untried=None, terminal=None)

    root = node(color)
    root['untried'] = list(reversed(root_moves))
    next_event_check = 0.0
    # Easy openings get a short budget; tactical positions get extra time.
    root_strength = max(move_score(board, r, c, color) +
                        0.92 * move_score(board, r, c, opponent)
                        for r, c in root_moves)
    budget = 0.8 if np.count_nonzero(board) < 10 else 1.2
    if root_strength >= 650.0:
        budget = 1.6
    deadline = start_time + budget

    def expired():
        nonlocal next_event_check
        now = time.perf_counter()
        if now >= deadline - 0.03:
            return True
        # Only access events when a window exists. Do not consume QUIT here:
        # main owns the event and will close the window before drawing again.
        if now >= next_event_check:
            next_event_check = now + 0.02
            if pg.display.get_init() and pg.display.get_surface() is not None:
                pg.event.pump()
                if pg.event.peek(pg.QUIT):
                    return True
        return False

    def after_move(bd, r, c, player):
        if any(run_length_at(bd, r, c, player, dr, dc) == 5
               for dr, dc in directions):
            return float(player == color)
        if not np.any(bd == 0):
            # Competition treats a full-board draw as a White win.
            return float(color == -1)
        return None

    evaluation_cache = {}

    def evaluate(bd):
        # Cache both colours together; repeated rollout positions and leaf
        # evaluations reuse the same scan. Cache lifetime is one best_move call.
        key = bd.tobytes()
        if key in evaluation_cache:
            return evaluation_cache[key]
        result = []
        for r, c in candidate_cells(bd):
            if expired():
                return None
            result.append((r, c, move_score(bd, r, c, color),
                           move_score(bd, r, c, opponent)))
        if len(evaluation_cache) < 2048:
            evaluation_cache[key] = result
        return result

    def policy(bd, player, limit):
        scores = evaluate(bd)
        if scores is None:
            return None
        wins, blocks, ranked = [], [], []
        for r, c, root_score, opponent_score in scores:
            own, defend = ((root_score, opponent_score) if player == color
                           else (opponent_score, root_score))
            # One exact-five direction contributes 200000; all non-winning
            # directions combined contribute at most 14008. Thus these tests
            # reuse exact win detection without scanning every line twice.
            if own >= 200000.0:
                wins.append((r, c))
            if defend >= 200000.0:
                blocks.append((r, c))
            ranked.append((own + 0.92 * defend, r, c))
        if wins:
            return wins
        if blocks:
            return blocks
        ranked.sort(reverse=True)
        return [(r, c) for _, r, c in ranked[:limit]]

    def simulate(bd, player):
        for _ in range(8):
            moves = policy(bd, player, 3)
            if moves is None:
                return None  # Incomplete simulations must not bias statistics.
            if not moves:
                return float(color == -1)
            index = 0
            if len(moves) > 1 and np.random.random() < 0.25:
                index = int(np.random.randint(len(moves)))
            r, c = moves[index]
            bd[r, c] = player
            result = after_move(bd, r, c, player)
            if result is not None:
                return result
            player = -player
        # A bounded rollout uses a heuristic leaf value, not a claimed win rate.
        scores = evaluate(bd)
        if scores is None:
            return None
        own = max((item[2] for item in scores), default=0.0)
        other = max((item[3] for item in scores), default=0.0)
        diff = own - other
        return 0.5 + 0.5 * diff / (abs(diff) + 1200.0)

    while not expired():
        bd = board.copy()
        current = root
        path = [root]
        while current['terminal'] is None:
            if expired():
                break
            if current['untried'] is None:
                moves = policy(bd, current['player'], 6)
                if moves is None:
                    break
                current['untried'] = list(reversed(moves))
            if current['untried']:
                r, c = current['untried'].pop()
                player = current['player']
                bd[r, c] = player
                child = node(-player, (r, c))
                child['terminal'] = after_move(bd, r, c, player)
                current['children'].append(child)
                current = child
                path.append(current)
                break
            if not current['children']:
                current['terminal'] = float(color == -1)
                break
            root_turn = current['player'] == color
            log_n = np.log(max(2, current['visits']))

            def uct(child):
                n = child['visits']
                if n == 0:
                    return float('inf')
                q = child['value'] / n
                return (q if root_turn else 1.0 - q) + 1.1 * np.sqrt(log_n / n)

            child = max(current['children'], key=uct)
            bd[child['move']] = current['player']
            current = child
            path.append(current)
        if expired():
            break
        reward = current['terminal']
        if reward is None:
            reward = simulate(bd, current['player'])
        if reward is None:
            break
        for item in path:
            item['visits'] += 1
            item['value'] += reward

    evaluated = [child for child in root['children'] if child['visits']]
    if not evaluated:
        return root_moves[0]
    # Most visited is more robust than the largest mean from a tiny sample.
    return max(evaluated, key=lambda child:
               (child['visits'], child['value'] / child['visits']))['move']


def check_result(state):
    """Return (gameover, winning_line) for the exact-five variant."""
    board, edgeH, edgeV = state
    rows, cols = board.shape
    directions = ((0, 1), (1, 0), (1, 1), (1, -1))

    def in_bounds(r, c):
        return 0 <= r < rows and 0 <= c < cols

    def linked(r, c, nr, nc, dr, dc):
        if dr == 0:
            return bool(edgeH[r, min(c, nc)])
        if dc == 0:
            return bool(edgeV[min(r, nr), c])
        return True

    for r in range(rows):
        for c in range(cols):
            color = board[r, c]
            if color == 0:
                continue
            for dr, dc in directions:
                # Only start at the beginning of a connected run, avoiding
                # incorrectly counting five stones inside a run of six or more.
                pr, pc = r - dr, c - dc
                if (in_bounds(pr, pc) and board[pr, pc] == color and
                        linked(pr, pc, r, c, dr, dc)):
                    continue

                line = [(r, c)]
                rr, cc = r, c
                while True:
                    nr, nc = rr + dr, cc + dc
                    if not in_bounds(nr, nc) or board[nr, nc] != color:
                        break
                    if not linked(rr, cc, nr, nc, dr, dc):
                        break
                    line.append((nr, nc))
                    rr, cc = nr, nc

                if len(line) == 5:
                    return True, np.asarray(line, dtype=int)

    if np.all(board != 0):
        return True, np.full((5, 2), -1, dtype=int)
    return False, np.full((5, 2), -1, dtype=int)


def main(human_color):
    """Run the GUI game; human_color is +1 (Black) or -1 (White)."""
    pg.init()
    board = np.zeros((NUM_OF_ROWS, NUM_OF_COLS), dtype=int)
    random = np.random.random
    edgeH = random((NUM_OF_ROWS, NUM_OF_COLS - 1)) < CONNECTIVITY_HORIZONTAL
    edgeV = random((NUM_OF_ROWS - 1, NUM_OF_COLS)) < CONNECTIVITY_VERTICAL
    state = (board, edgeH, edgeV)
    surface = draw_board(state)

    if abs(human_color) != 1:
        pg.quit()
        return state

    running = True
    gameover = False
    congratulated = False
    previous_move = None
    current_color = +1  # Black always moves first.
    clock = pg.time.Clock()

    def update_result():
        nonlocal gameover, congratulated
        gameover, winning_line = check_result(state)
        if gameover and not congratulated:
            if winning_line[0, 0] >= 0:
                winner = int(board[winning_line[0, 0], winning_line[0, 1]])
                for rr, cc in winning_line:
                    draw_stone(surface, int(rr), int(cc), winner, highlight=True)
            else:
                winner = 0
            print_result(surface, winner)
            congratulated = True

    def place_move(r, c, color):
        nonlocal previous_move, current_color
        if previous_move is not None:
            old_r, old_c = previous_move
            draw_stone(surface, old_r, old_c, int(board[old_r, old_c]), highlight=False)
        board[r, c] = color
        draw_stone(surface, r, c, color, highlight=True)
        previous_move = (r, c)
        update_result()
        current_color = -color

    while running:
        for event in pg.event.get():
            if event.type == pg.QUIT:
                running = False
                break
            elif (event.type == pg.MOUSEBUTTONDOWN and event.button == 1 and not gameover and
                  current_color == human_color):
                x, y = event.pos
                r = round((y - PAD_y) / SEP_y)
                c = round((x - PAD_x) / SEP_x)
                if 0 <= r < NUM_OF_ROWS and 0 <= c < NUM_OF_COLS:
                    gx = PAD_x + c * SEP_x
                    gy = PAD_y + r * SEP_y
                    if (abs(x - gx) <= min(SEP_x, SEP_y) * 0.45 and
                            abs(y - gy) <= min(SEP_x, SEP_y) * 0.45 and
                            board[r, c] == 0):
                        place_move(r, c, current_color)

        # Let the computer play whenever it is its turn. This also allows
        # the computer to make the opening move when the human chooses White.
        if running and not gameover and current_color != human_color:
            r, c = best_move(state, current_color)
            if pg.event.get(pg.QUIT):
                running = False
                break
            # Discard clicks made while the computer was thinking.
            pg.event.clear(pg.MOUSEBUTTONDOWN)
            if not (0 <= r < NUM_OF_ROWS and 0 <= c < NUM_OF_COLS) or board[r, c] != 0:
                legal = np.argwhere(board == 0)
                if len(legal) == 0:
                    update_result()
                    continue
                r, c = map(int, legal[0])
            place_move(r, c, current_color)

        clock.tick(60)

    pg.quit()
    return state


if __name__ == '__main__':
    
    SEED = 5002 # used to initalize board; you can change it
    WINDOW_CAPTION += f' (seed: {SEED})'
    
    np.random.seed(SEED)
    
    state = main(human_color=+1)