"""Generate high-quality SFT v3 data using Minimax AI games."""
import os
import random
import json
from gomoku import GomokuEnv, MinimaxAI, HeuristicAI, BLACK, WHITE, ROW_LABELS

DATA_DIR = "/root/autodl-tmp/gomoku/data"
SYSTEM_PROMPT = (
    "You are a Gomoku (Five-in-a-Row) player on a 9x9 board. "
    "Given the current board state, output your next move as a position like \"E5\" "
    "where the letter is the row (A-I) and the number is the column (1-9). "
    "Only output the move position, nothing else."
)


def generate_game_data(env, use_minimax=True, depth=2, noise=0.03):
    """Generate training samples from a single game, only from winning player."""
    if use_minimax:
        ai = MinimaxAI(env, depth=depth)
    else:
        ai = HeuristicAI(env)

    states = []

    while not env.done:
        current_player = env.current_player
        candidates = env.get_nearby_moves(radius=2)
        if not candidates:
            candidates = env.get_valid_moves()
        if not candidates:
            break

        # Record state before move
        board_text = env.board_to_text()

        if random.random() < noise and len(candidates) > 1:
            move = random.choice(candidates)
        else:
            move = ai.get_best_move()

        if move is None:
            break

        move_label = env.pos_to_label(*move)
        env.make_move(*move)

        # Store state-move pair with player info
        states.append({
            "board": board_text,
            "move": move_label,
            "player": current_player,
        })

    # Only keep moves from the winning player
    if env.winner is None:
        return []

    winning_states = [s for s in states if s["player"] == env.winner]
    return winning_states


def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    random.seed(42)

    NUM_MINIMAX_GAMES = 6000
    NUM_HEURISTIC_GAMES = 4000
    MINIMAX_DEPTH = 2

    train_data = []
    val_data = []

    print(f"Generating {NUM_MINIMAX_GAMES} minimax games (depth={MINIMAX_DEPTH})...")
    for i in range(NUM_MINIMAX_GAMES):
        env = GomokuEnv(9)
        samples = generate_game_data(env, use_minimax=True, depth=MINIMAX_DEPTH, noise=0.03)
        for s in samples:
            entry = {
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": s["board"]},
                    {"role": "assistant", "content": s["move"]},
                ]
            }
            if random.random() < 0.05:
                val_data.append(entry)
            else:
                train_data.append(entry)

        if (i + 1) % 500 == 0:
            print(f"  Minimax: {i+1}/{NUM_MINIMAX_GAMES} games, {len(train_data)} train samples")

    print(f"Generating {NUM_HEURISTIC_GAMES} heuristic games...")
    for i in range(NUM_HEURISTIC_GAMES):
        env = GomokuEnv(9)
        samples = generate_game_data(env, use_minimax=False, noise=0.05)
        for s in samples:
            entry = {
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": s["board"]},
                    {"role": "assistant", "content": s["move"]},
                ]
            }
            if random.random() < 0.05:
                val_data.append(entry)
            else:
                train_data.append(entry)

        if (i + 1) % 500 == 0:
            print(f"  Heuristic: {i+1}/{NUM_HEURISTIC_GAMES} games, {len(train_data)} train samples")

    # Also generate mid-game states with minimax-evaluated best moves
    print("Generating mid-game evaluation data...")
    for i in range(2000):
        env = GomokuEnv(9)
        ai = HeuristicAI(env)
        num_moves = random.randint(0, 30)
        for _ in range(num_moves):
            if env.done:
                break
            candidates = env.get_nearby_moves(radius=2)
            if not candidates:
                break
            move = ai.get_best_move() if random.random() > 0.15 else random.choice(candidates)
            if move:
                env.make_move(*move)

        if env.done:
            continue

        # Use minimax to find the best move for this state
        minimax_ai = MinimaxAI(env, depth=MINIMAX_DEPTH)
        best_move = minimax_ai.get_best_move()
        if best_move:
            board_text = env.board_to_text()
            move_label = env.pos_to_label(*best_move)
            entry = {
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": board_text},
                    {"role": "assistant", "content": move_label},
                ]
            }
            if random.random() < 0.05:
                val_data.append(entry)
            else:
                train_data.append(entry)

        if (i + 1) % 500 == 0:
            print(f"  Mid-game: {i+1}/2000, {len(train_data)} train samples")

    # Save
    with open(os.path.join(DATA_DIR, "train_v3.jsonl"), "w") as f:
        for item in train_data:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    with open(os.path.join(DATA_DIR, "val_v3.jsonl"), "w") as f:
        for item in val_data:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(f"\nDone! Train: {len(train_data)}, Val: {len(val_data)}")


if __name__ == "__main__":
    main()
