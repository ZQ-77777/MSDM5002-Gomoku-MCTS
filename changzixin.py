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

    # Work on a private, flat board. The extra cell marks a disconnected end.
    started = time.perf_counter()
    board, edge_h, edge_v = state
    rows, cols = board.shape
    size = rows * cols
    cells = np.zeros(size + 1, dtype=np.int8)
    cells[:size] = board.ravel()
    empty = np.flatnonzero(cells[:size] == 0)
    if not empty.size:
        raise ValueError("best_move requires at least one empty point")
    if empty.size == 1:
        return divmod(int(empty[0]), cols)

    # Enumerate connected five-cell windows and both connected extensions.
    # A friendly stone on either extension invalidates that exact-five window.
    windows, ends = [], []
    for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
        step = dr * cols + dc
        for r in range(rows):
            for c in range(cols):
                if not (0 <= r + 4*dr < rows and 0 <= c + 4*dc < cols):
                    continue
                if dr == 0 and not edge_h[r, c:c+4].all():
                    continue
                if dc == 0 and not edge_v[r:r+4, c].all():
                    continue
                start = r * cols + c
                stop = start + 4 * step
                before = 0 <= r-dr < rows and 0 <= c-dc < cols
                after = 0 <= r+5*dr < rows and 0 <= c+5*dc < cols
                if dr == 0:
                    before = before and edge_h[r, c-1]
                    after = after and edge_h[r, c+4]
                elif dc == 0:
                    before = before and edge_v[r-1, c]
                    after = after and edge_v[r+4, c]
                windows.append([start + k * step for k in range(5)])
                ends.append((start-step if before else size,
                             stop+step if after else size))
    if not windows:
        return divmod(int(empty[0]), cols)

    windows = np.asarray(windows, dtype=np.intp)
    ends = np.asarray(ends, dtype=np.intp)
    square_ids = windows.ravel()
    row_ids, col_ids = np.indices(board.shape)
    center = 1 / (1 + abs(row_ids-(rows-1)/2) + abs(col_ids-(cols-1)/2))
    center = center.ravel()
    # Each eligible window votes for its empty cells. Separate orders of
    # magnitude keep forced moves distinct from positional preferences.
    weights = np.array([1., 7., 64., 4096., 0., 0.])

    def features():
        pieces = cells[windows]
        black = np.count_nonzero(pieces == 1, axis=1)
        white = np.count_nonzero(pieces == -1, axis=1)
        boundary = cells[ends]

        def side(own, enemy, stone):
            live = (enemy == 0) & (boundary[:, 0] != stone) & (boundary[:, 1] != stone)
            four = np.flatnonzero(live & (own == 4))
            wins = np.unique(windows[four][pieces[four] == 0])
            votes = np.bincount(square_ids, np.repeat(weights[own] * live, 5),
                                minlength=size)
            votes[cells[:size] != 0] = 0
            return votes, wins

        return side(black, white, 1), side(white, black, -1)

    def inspect(player):
        black, white = features()
        return (black, white) if player == 1 else (white, black)

    def ranked(info, limit):
        (attack, win), (defence, danger) = info
        if win.size:
            return win[:1]
        if danger.size:
            return danger[:1]
        legal = np.flatnonzero(cells[:size] == 0)
        score = attack[legal] + 0.94 * defence[legal] + center[legal]
        return legal[np.argsort(-score, kind="stable")[:limit]]

    info = inspect(color)
    (attack, win), (_, danger) = info
    if win.size or danger.size:
        choice = win[0] if win.size else danger[0]
        return divmod(int(choice), cols)
    if empty.size == size:
        return divmod(int(ranked(info, 1)[0]), cols)

    # Prove continuous-four attacks. Each recursive step either finds two
    # distinct winning replies or follows the defender's only possible block.
    def forcing_win(player, position, depth, deadline):
        (offence, wins), (defence, threats) = position
        if wins.size:
            return int(wins[0])
        if threats.size > 1 or depth == 0:
            return None
        options = threats if threats.size else np.flatnonzero(offence >= 4096)
        options = sorted(options, key=lambda m: offence[m] + 0.15*defence[m],
                         reverse=True)
        for move in options:
            if time.perf_counter() >= deadline:
                break
            cells[move] = player
            (_, finishes), (_, counters) = inspect(player)
            proven = finishes.size >= 2 and counters.size == 0
            if finishes.size == 1 and not counters.size and depth > 1:
                block = finishes[0]
                cells[block] = -player
                proven = forcing_win(player, inspect(player), depth-1, deadline) is not None
                cells[block] = 0
            cells[move] = 0
            if proven:
                return int(move)
        return None

    finish = started + 4.5
    forced = forcing_win(color, info, 5, min(finish, started + 0.45))
    if forced is not None:
        return divmod(forced, cols)

    # Screen the root candidates for provable counterattacks, giving each
    # candidate its own slice of the defensive search budget.
    root_moves = ranked(info, 20)
    safe = []
    defence_end = started + 1.0
    for index, move in enumerate(root_moves):
        now = time.perf_counter()
        if now >= defence_end:
            safe.extend(root_moves[index:])
            break
        cells[move] = color
        deadline = now + (defence_end - now) / (len(root_moves)-index)
        reply = forcing_win(-color, inspect(-color), 4, deadline)
        cells[move] = 0
        if reply is None:
            safe.append(move)
    root_moves = np.asarray(safe, dtype=np.intp) if safe else root_moves
    if len(root_moves) == 1:
        return divmod(int(root_moves[0]), cols)

    # MCTS with tactical move priors, alternating-player values and bounded
    # stochastic rollouts. Store edge statistics from the parent's perspective.
    class Node:
        def __init__(self, moves, position):
            self.moves = moves
            atk, dfn = position[0][0], position[1][0]
            strength = np.sqrt(4 + atk[moves] + 0.94*dfn[moves])
            self.prior = 0.85 * strength / strength.sum() + 0.15 / len(moves)
            self.visits = np.zeros(len(moves), dtype=int)
            self.total = np.zeros(len(moves))
            self.children = {}
            self.count = 0

        def select(self):
            mean = self.total / np.maximum(1, self.visits)
            bonus = 1.8 * self.prior * np.sqrt(self.count + 1) / (1+self.visits)
            return int(np.argmax(mean + bonus))

    def outcome(position, player, remaining):
        if position[0][1].size:
            return 1.0
        if position[1][1].size > 1:
            return -1.0
        if remaining == 0:
            return float(-player)  # Tournament draws go to White.
        return None

    rng = np.random.default_rng(5002)
    def rollout(player, position, remaining, played):
        sign = 1
        for depth in range(8):
            value = outcome(position, player, remaining)
            if value is not None:
                return sign * value
            if depth == 7:
                # The side to move has initiative, except under a forced block.
                atk, dfn = position[0][0].max(), position[1][0].max()
                estimate = np.log1p(atk) - np.log1p(dfn)
                return sign * 0.7 * np.tanh(estimate / 3)
            moves = ranked(position, 4)
            roll = rng.random()
            index = 0 if roll < 0.72 else (1 if roll < 0.90 else int(rng.integers(len(moves))))
            move = moves[min(index, len(moves)-1)]
            cells[move] = player
            played.append(move)
            player, sign, remaining = -player, -sign, remaining-1
            position = inspect(player)

    root = Node(root_moves, info)
    # Save match time when the visit leader stays well ahead across batches.
    previous_leader = None
    stable_batches = 0
    while time.perf_counter() < finish:
        node, player, remaining = root, color, len(empty)
        path, played = [], []
        while True:
            index = node.select()
            move = node.moves[index]
            cells[move] = player
            played.append(move)
            path.append((node, index))
            player, remaining = -player, remaining-1
            child = node.children.get(index)
            if child is None:
                position = inspect(player)
                value = outcome(position, player, remaining)
                if value is not None:
                    node.children[index] = value
                else:
                    node.children[index] = Node(ranked(position, 10), position)
                    value = rollout(player, position, remaining, played)
                break
            if isinstance(child, float):
                value = child
                break
            node = child
        for parent, index in reversed(path):
            value = -value
            parent.visits[index] += 1
            parent.total[index] += value
            parent.count += 1
        cells[played] = 0
        if root.count % 96 == 0:
            leader = int(np.argmax(root.visits))
            second = np.partition(root.visits, -2)[-2]
            dominant = root.visits[leader] >= max(4 * second, root.count * 0.65)
            stable_batches = stable_batches + 1 if dominant and leader == previous_leader else 0
            previous_leader = leader
            if stable_batches >= 3:
                break

    best = root.moves[np.argmax(root.visits)]
    r, c = divmod(int(best), cols)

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
    board, edge_h, edge_v = state
    rows, cols = board.shape

    def connected(r, c, dr, dc):
        nr, nc = r + dr, c + dc
        if not (0 <= nr < rows and 0 <= nc < cols):
            return False
        if dr == 0:
            return edge_h[r, min(c, nc)]
        if dc == 0:
            return edge_v[min(r, nr), c]
        return True

    for r, c in zip(*np.nonzero(board)):
        stone = board[r, c]
        for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
            if connected(r, c, -dr, -dc) and board[r-dr, c-dc] == stone:
                continue  # Only start at the beginning of a connected run.
            line = [(r, c)]
            y, x = r, c
            while connected(y, x, dr, dc) and board[y+dr, x+dc] == stone:
                y, x = y + dr, x + dc
                line.append((y, x))
            if len(line) == 5:
                return True, np.asarray(line, dtype=int)
    return bool(np.all(board != 0)), np.full((5, 2), -1, dtype=int)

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
    
    from pygame.threads import FuncResult, Thread

    turn = 1
    running = human_color in (-1, 1)
    worker = None
    clock = pg.time.Clock()
    player_name = "Black" if human_color == 1 else "White"

    def show_turn():
        status = "Your move" if turn == human_color else "Computer thinking..."
        pg.display.set_caption(f"{WINDOW_CAPTION} | You: {player_name} | {status}")

    def place(r, c):
        nonlocal previous_move, turn, gameover, congratulated
        if previous_move is not None:
            draw_stone(surface, *previous_move, board[previous_move])
        board[r, c] = turn
        draw_stone(surface, r, c, turn, highlight=True)
        previous_move = (r, c)
        gameover, line = check_result(state)
        if gameover and not congratulated:
            winner = 0
            if line[0, 0] >= 0:
                winner = turn
                for row, col in line:
                    draw_stone(surface, row, col, winner, highlight=True)
            print_result(surface, winner)
            pg.display.set_caption(f"{WINDOW_CAPTION} | Game over")
            congratulated = True
        else:
            turn = -turn
            show_turn()

    show_turn()
    while running:
        for event in pg.event.get():
            if event.type == pg.QUIT:
                running = False
                break
            if (event.type != pg.MOUSEBUTTONDOWN or event.button != 1
                    or gameover or turn != human_color):
                continue
            x, y = event.pos
            r, c = round((y-PAD_y)/SEP_y), round((x-PAD_x)/SEP_x)
            if 0 <= r < NUM_OF_ROWS and 0 <= c < NUM_OF_COLS and board[r, c] == 0:
                place(r, c)

        if running and not gameover and turn != human_color:
            if worker is None:
                # Only the main thread touches the display or commits moves.
                search = FuncResult(best_move)
                worker = Thread(target=search, args=(state, turn), daemon=True)
                worker.start()
            elif not worker.is_alive():
                if search.exception is not None:
                    pg.quit()
                    raise search.exception
                place(*search.result)
                worker = None
        clock.tick(60)

    pg.quit()
    return state

if __name__ == '__main__':
    
    SEED = 5002 # used to initalize board; you can change it
    WINDOW_CAPTION += f' (seed: {SEED})'
    
    np.random.seed(SEED)
    state = main(human_color=+1)
