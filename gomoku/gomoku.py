"""Gomoku (Five-in-a-Row) game environment with heuristic and minimax AI."""
import random
from copy import deepcopy

BOARD_SIZE = 9
WIN_LENGTH = 5
EMPTY = 0
BLACK = 1
WHITE = 2
ROW_LABELS = "ABCDEFGHI"


class GomokuEnv:
    def __init__(self, size=BOARD_SIZE):
        self.size = size
        self.board = [[EMPTY] * size for _ in range(size)]
        self.current_player = BLACK
        self.done = False
        self.winner = None
        self.move_history = []

    def reset(self):
        self.board = [[EMPTY] * self.size for _ in range(self.size)]
        self.current_player = BLACK
        self.done = False
        self.winner = None
        self.move_history = []

    def clone(self):
        env = GomokuEnv(self.size)
        env.board = deepcopy(self.board)
        env.current_player = self.current_player
        env.done = self.done
        env.winner = self.winner
        env.move_history = list(self.move_history)
        return env

    def pos_to_label(self, row, col):
        return ROW_LABELS[row] + str(col + 1)

    def label_to_pos(self, label):
        label = label.upper().strip()
        row = ROW_LABELS.index(label[0])
        col = int(label[1:]) - 1
        return row, col

    def is_valid_move(self, row, col):
        return 0 <= row < self.size and 0 <= col < self.size and self.board[row][col] == EMPTY

    def get_valid_moves(self):
        moves = []
        for r in range(self.size):
            for c in range(self.size):
                if self.board[r][c] == EMPTY:
                    moves.append((r, c))
        return moves

    def get_nearby_moves(self, radius=2):
        nearby = set()
        for r in range(self.size):
            for c in range(self.size):
                if self.board[r][c] != EMPTY:
                    for dr in range(-radius, radius + 1):
                        for dc in range(-radius, radius + 1):
                            nr, nc = r + dr, c + dc
                            if 0 <= nr < self.size and 0 <= nc < self.size and self.board[nr][nc] == EMPTY:
                                nearby.add((nr, nc))
        if not nearby:
            nearby.add((self.size // 2, self.size // 2))
        return list(nearby)

    def make_move(self, row, col):
        if self.done or not self.is_valid_move(row, col):
            return False
        self.board[row][col] = self.current_player
        self.move_history.append((row, col, self.current_player))
        if self._check_win(row, col):
            self.done = True
            self.winner = self.current_player
        elif all(self.board[r][c] != EMPTY for r in range(self.size) for c in range(self.size)):
            self.done = True
        else:
            self.current_player = WHITE if self.current_player == BLACK else BLACK
        return True

    def _check_win(self, row, col):
        player = self.board[row][col]
        if player == EMPTY:
            return False
        directions = [(0, 1), (1, 0), (1, 1), (1, -1)]
        for dr, dc in directions:
            count = 1
            for s in [1, -1]:
                nr, nc = row + s * dr, col + s * dc
                while 0 <= nr < self.size and 0 <= nc < self.size and self.board[nr][nc] == player:
                    count += 1
                    nr += s * dr
                    nc += s * dc
            if count >= WIN_LENGTH:
                return True
        return False

    def board_to_text(self):
        header = "  " + " ".join(str(i + 1) for i in range(self.size))
        lines = [header]
        for r in range(self.size):
            cells = []
            for c in range(self.size):
                if self.board[r][c] == BLACK:
                    cells.append("X")
                elif self.board[r][c] == WHITE:
                    cells.append("O")
                else:
                    cells.append(".")
            lines.append(ROW_LABELS[r] + " " + " ".join(cells))
        return "\n".join(lines)

    def parse_move(self, text):
        text = text.upper().strip()
        for i, ch in enumerate(text):
            if ch in ROW_LABELS:
                row_idx = ROW_LABELS.index(ch)
                rest = text[i + 1:].strip()
                for j in range(len(rest), 0, -1):
                    try:
                        col_idx = int(rest[:j]) - 1
                        if 0 <= col_idx < self.size:
                            return (row_idx, col_idx)
                    except ValueError:
                        continue
        return None


class HeuristicAI:
    def __init__(self, env):
        self.env = env

    def _count_direction(self, row, col, dr, dc, player):
        count = 0
        nr, nc = row + dr, col + dc
        while 0 <= nr < self.env.size and 0 <= nc < self.env.size and self.env.board[nr][nc] == player:
            count += 1
            nr += dr
            nc += dc
        return count

    def _pattern_score(self, count, open_ends):
        if count >= 5:
            return 100000
        if count == 4:
            if open_ends == 2:
                return 50000
            elif open_ends == 1:
                return 10000
        if count == 3:
            if open_ends == 2:
                return 5000
            elif open_ends == 1:
                return 500
        if count == 2:
            if open_ends == 2:
                return 200
            elif open_ends == 1:
                return 50
        if count == 1:
            if open_ends == 2:
                return 10
            elif open_ends == 1:
                return 1
        return 0

    def evaluate_position(self, row, col, player):
        score = 0
        opponent = WHITE if player == BLACK else BLACK
        directions = [(0, 1), (1, 0), (1, 1), (1, -1)]

        for dr, dc in directions:
            # Evaluate for player
            count1 = self._count_direction(row, col, dr, dc, player)
            count2 = self._count_direction(row, col, -dr, -dc, player)
            total = count1 + count2 + 1

            open1 = 0 <= row + (count1 + 1) * dr < self.env.size and 0 <= col + (count1 + 1) * dc < self.env.size and self.env.board[row + (count1 + 1) * dr][col + (count1 + 1) * dc] == EMPTY
            open2 = 0 <= row - (count2 + 1) * dr < self.env.size and 0 <= col - (count2 + 1) * dc < self.env.size and self.env.board[row - (count2 + 1) * dr][col - (count2 + 1) * dc] == EMPTY
            open_ends = int(open1) + int(open2)
            score += self._pattern_score(total, open_ends)

            # Evaluate for opponent (blocking)
            count1o = self._count_direction(row, col, dr, dc, opponent)
            count2o = self._count_direction(row, col, -dr, -dc, opponent)
            total_o = count1o + count2o + 1

            open1o = 0 <= row + (count1o + 1) * dr < self.env.size and 0 <= col + (count1o + 1) * dc < self.env.size and self.env.board[row + (count1o + 1) * dr][col + (count1o + 1) * dc] == EMPTY
            open2o = 0 <= row - (count2o + 1) * dr < self.env.size and 0 <= col - (count2o + 1) * dc < self.env.size and self.env.board[row - (count2o + 1) * dr][col - (count2o + 1) * dc] == EMPTY
            open_ends_o = int(open1o) + int(open2o)
            score += self._pattern_score(total_o, open_ends_o) * 0.9

        return score

    def get_best_move(self, player=None):
        if player is None:
            player = self.env.current_player
        candidates = self.env.get_nearby_moves(radius=2)
        if not candidates:
            candidates = self.env.get_valid_moves()
        if not candidates:
            return None
        best_score = -1
        best_move = candidates[0]
        for r, c in candidates:
            score = self.evaluate_position(r, c, player)
            if score > best_score:
                best_score = score
                best_move = (r, c)
        return best_move


class MinimaxAI:
    """Minimax AI with alpha-beta pruning for Gomoku."""

    def __init__(self, env, depth=2):
        self.env = env
        self.depth = depth
        self.heuristic = HeuristicAI(env)

    def evaluate_board(self, env, player):
        score = 0
        directions = [(0, 1), (1, 0), (1, 1), (1, -1)]
        opponent = WHITE if player == BLACK else BLACK

        for r in range(env.size):
            for c in range(env.size):
                if env.board[r][c] == EMPTY:
                    continue
                stone = env.board[r][c]
                sign = 1 if stone == player else -0.9
                for dr, dc in directions:
                    count = 1
                    for s in [1, -1]:
                        nr, nc = r + s * dr, c + s * dc
                        while 0 <= nr < env.size and 0 <= nc < env.size and env.board[nr][nc] == stone:
                            count += 1
                            nr += s * dr
                            nc += s * dc
                    if count >= 5:
                        return 1000000 * sign
                    elif count == 4:
                        open_ends = 0
                        for s in [1, -1]:
                            nr, nc = r + s * dr * count, c + s * dc * count
                            if 0 <= nr < env.size and 0 <= nc < env.size and env.board[nr][nc] == EMPTY:
                                open_ends += 1
                        if open_ends == 2:
                            score += 50000 * sign
                        elif open_ends == 1:
                            score += 10000 * sign
                    elif count == 3:
                        open_ends = 0
                        for s in [1, -1]:
                            nr, nc = r + s * dr * count, c + s * dc * count
                            if 0 <= nr < env.size and 0 <= nc < env.size and env.board[nr][nc] == EMPTY:
                                open_ends += 1
                        if open_ends == 2:
                            score += 5000 * sign
                        elif open_ends == 1:
                            score += 500 * sign
        return score

    def minimax(self, env, depth, alpha, beta, maximizing, player):
        if depth == 0 or env.done:
            return self.evaluate_board(env, player), None

        candidates = env.get_nearby_moves(radius=2)
        if not candidates:
            candidates = env.get_valid_moves()
        if not candidates:
            return 0, None

        scored = []
        for r, c in candidates:
            s = self.heuristic.evaluate_position(r, c, env.current_player)
            scored.append((s, r, c))
        scored.sort(reverse=True)
        candidates = [(r, c) for _, r, c in scored[:12]]

        best_move = candidates[0]

        if maximizing:
            max_eval = -float('inf')
            for r, c in candidates:
                new_env = env.clone()
                new_env.make_move(r, c)
                eval_score, _ = self.minimax(new_env, depth - 1, alpha, beta, False, player)
                if eval_score > max_eval:
                    max_eval = eval_score
                    best_move = (r, c)
                alpha = max(alpha, eval_score)
                if beta <= alpha:
                    break
            return max_eval, best_move
        else:
            min_eval = float('inf')
            for r, c in candidates:
                new_env = env.clone()
                new_env.make_move(r, c)
                eval_score, _ = self.minimax(new_env, depth - 1, alpha, beta, True, player)
                if eval_score < min_eval:
                    min_eval = eval_score
                    best_move = (r, c)
                beta = min(beta, eval_score)
                if beta <= alpha:
                    break
            return min_eval, best_move

    def get_best_move(self, player=None):
        if player is None:
            player = self.env.current_player

        candidates = self.env.get_nearby_moves(radius=2)
        if not candidates:
            candidates = self.env.get_valid_moves()
        if not candidates:
            return None

        # Check immediate win
        for r, c in candidates:
            self.env.board[r][c] = player
            if self.env._check_win(r, c):
                self.env.board[r][c] = EMPTY
                return (r, c)
            self.env.board[r][c] = EMPTY

        # Check block opponent win
        opponent = WHITE if player == BLACK else BLACK
        for r, c in candidates:
            self.env.board[r][c] = opponent
            if self.env._check_win(r, c):
                self.env.board[r][c] = EMPTY
                return (r, c)
            self.env.board[r][c] = EMPTY

        _, best_move = self.minimax(self.env, self.depth, -float('inf'), float('inf'), True, player)
        return best_move


def play_heuristic_game(size=9, noise=0.05):
    env = GomokuEnv(size)
    ai = HeuristicAI(env)
    while not env.done:
        candidates = env.get_nearby_moves(radius=2)
        if not candidates:
            candidates = env.get_valid_moves()
        if not candidates:
            break
        if random.random() < noise and len(candidates) > 1:
            move = random.choice(candidates)
        else:
            move = ai.get_best_move()
        if move is None:
            break
        env.make_move(*move)
    return env


def play_minimax_game(size=9, depth=2, noise=0.05):
    env = GomokuEnv(size)
    ai = MinimaxAI(env, depth=depth)
    while not env.done:
        candidates = env.get_nearby_moves(radius=2)
        if not candidates:
            candidates = env.get_valid_moves()
        if not candidates:
            break
        if random.random() < noise and len(candidates) > 1:
            move = random.choice(candidates)
        else:
            move = ai.get_best_move()
        if move is None:
            break
        env.make_move(*move)
    return env


if __name__ == "__main__":
    env = play_minimax_game(depth=2, noise=0.0)
    print("Winner:", env.winner)
    print("Moves:", len(env.move_history))
