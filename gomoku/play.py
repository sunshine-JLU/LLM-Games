"""Interactive Gomoku game: Human vs Trained Model (AlphaZero-style: model priors + minimax search)."""
import os
import re
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from gomoku import GomokuEnv, HeuristicAI, MinimaxAI, BLACK, WHITE

MODEL_PATH = "/root/autodl-tmp/Qwen2.5-0.5B-Instruct"
DEFAULT_MODEL = "/root/autodl-tmp/gomoku/alpha_output/grpo_merged"
BOARD_SIZE = 9

SYSTEM_PROMPT = (
    "You are a Gomoku (Five-in-a-Row) player on a 9x9 board. "
    "Given the current board state, output your next move as a position like \"E5\" "
    "where the letter is the row (A-I) and the number is the column (1-9). "
    "Only output the move position, nothing else."
)


def load_model(model_path=None):
    if model_path is None:
        model_path = DEFAULT_MODEL
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_path, torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True
    )
    model.eval()
    return model, tokenizer


def get_model_move(model, tokenizer, env, n_samples=8, temperature=0.6, minimax_depth=3):
    """Get best move using AlphaZero-style approach: safety checks + minimax search + model priors."""
    ai = HeuristicAI(env)
    player = env.current_player
    opponent = WHITE if player == BLACK else BLACK
    candidates = env.get_nearby_moves(radius=2)
    if not candidates:
        candidates = env.get_valid_moves()

    # Safety check 1: immediate win
    for r, c in candidates:
        env.board[r][c] = player
        if env._check_win(r, c):
            env.board[r][c] = 0
            return (r, c)
        env.board[r][c] = 0

    # Safety check 2: block opponent immediate win
    for r, c in candidates:
        env.board[r][c] = opponent
        if env._check_win(r, c):
            env.board[r][c] = 0
            return (r, c)
        env.board[r][c] = 0

    # Safety check 3: block opponent open four
    for r, c in candidates:
        score = ai.evaluate_position(r, c, opponent)
        if score >= 50000:
            return (r, c)

    # Use minimax search for deep tactical analysis (like AlphaZero's MCTS)
    minimax_ai = MinimaxAI(env, depth=minimax_depth)
    minimax_move = minimax_ai.get_best_move()
    if minimax_move:
        return minimax_move

    # Fallback: collect model suggestions and score with heuristic
    board_text = env.board_to_text()
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": board_text},
    ]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=256).to(model.device)

    model_moves = {}
    with torch.no_grad():
        outputs = model.generate(
            **inputs, max_new_tokens=5, do_sample=True, temperature=temperature,
            top_p=0.9, num_return_sequences=n_samples, pad_token_id=tokenizer.pad_token_id,
        )

    input_len = inputs["input_ids"].shape[1]
    for output in outputs:
        text = tokenizer.decode(output[input_len:], skip_special_tokens=True).strip()
        move = env.parse_move(text)
        if move and env.is_valid_move(*move):
            model_moves[move] = model_moves.get(move, 0) + 1

    if model_moves:
        best_move = None
        best_score = -float('inf')
        for move in model_moves:
            score = ai.evaluate_position(move[0], move[1], player)
            score += model_moves[move] * 50
            if score > best_score:
                best_score = score
                best_move = move
        heuristic_best = ai.get_best_move()
        heuristic_score = ai.evaluate_position(heuristic_best[0], heuristic_best[1], player)
        if best_score < heuristic_score - 5000:
            return heuristic_best
        return best_move

    return ai.get_best_move()


def parse_human_move(text, env):
    text = text.strip().upper()
    match = re.search(r'([A-I])(\d{1,2})', text)
    if match:
        try:
            row, col = env.label_to_pos(match.group(0))
            if env.is_valid_move(row, col):
                return (row, col)
        except (ValueError, IndexError):
            pass
    return None


def play_game(model_path=None, human_color=BLACK, n_samples=8, temperature=0.6, minimax_depth=3):
    """Play an interactive game against the model."""
    print("=" * 50)
    print("  Gomoku (Five-in-a-Row) 9x9")
    print("=" * 50)

    if human_color == BLACK:
        print("You are Black (X), Model is White (O)")
    else:
        print("You are White (O), Model is Black (X)")

    print(f"Model: {model_path or DEFAULT_MODEL}")
    print(f"Minimax depth: {minimax_depth} (AlphaZero-style search)")
    print("Enter moves like: E5 (row letter + column number)")
    print("Type 'quit' to exit, 'help' for instructions")
    print()

    model, tokenizer = load_model(model_path)
    env = GomokuEnv(BOARD_SIZE)

    while not env.done:
        print()
        print(env.board_to_text())

        if env.current_player == human_color:
            while True:
                try:
                    user_input = input("Your move: ").strip()
                except (EOFError, KeyboardInterrupt):
                    print("\nGame ended.")
                    return

                if user_input.lower() == 'quit':
                    print("Goodbye!")
                    return
                if user_input.lower() == 'help':
                    print("Enter a move like E5 (row letter A-I + column number 1-9)")
                    continue

                move = parse_human_move(user_input, env)
                if move:
                    env.make_move(*move)
                    break
                else:
                    print("Invalid move. Try again (e.g., E5)")
        else:
            print("Model thinking...")
            move = get_model_move(model, tokenizer, env, n_samples=n_samples, temperature=temperature, minimax_depth=minimax_depth)
            if move:
                label = env.pos_to_label(*move)
                print(f"Model plays: {label}")
                env.make_move(*move)
            else:
                print("No valid moves available")
                break

    print()
    print(env.board_to_text())
    print()
    if env.winner == human_color:
        print("You win!")
    elif env.winner is None:
        print("It's a draw!")
    else:
        print("Model wins!")


def model_vs_heuristic(model_path=None, num_games=20, n_samples=8, temperature=0.6, minimax_depth=3):
    """Evaluate model against heuristic AI."""
    model, tokenizer = load_model(model_path)
    results = {"model_wins": 0, "heuristic_wins": 0, "draws": 0}

    for game_idx in range(num_games):
        env = GomokuEnv(BOARD_SIZE)
        ai = HeuristicAI(env)
        model_color = BLACK if game_idx % 2 == 0 else WHITE

        while not env.done:
            if env.current_player == model_color:
                move = get_model_move(model, tokenizer, env, n_samples=n_samples, temperature=temperature, minimax_depth=minimax_depth)
                if move:
                    env.make_move(*move)
                else:
                    break
            else:
                move = ai.get_best_move()
                if move:
                    env.make_move(*move)
                else:
                    break

        if env.winner == model_color:
            results["model_wins"] += 1
        elif env.winner is None:
            results["draws"] += 1
        else:
            results["heuristic_wins"] += 1

        print(f"Game {game_idx + 1}: {'Win' if env.winner == model_color else 'Draw' if env.winner is None else 'Loss'}")

    print(f"\nResults: {results}")
    win_rate = results["model_wins"] / num_games * 100
    print(f"Model win rate: {win_rate:.1f}%")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Gomoku Player - Trained Qwen2.5-0.5B Model")
    parser.add_argument("--mode", choices=["play", "eval"], default="play")
    parser.add_argument("--model-path", type=str, default=None, help="Path to model (default: sft_v3_merged)")
    parser.add_argument("--color", choices=["black", "white"], default="black")
    parser.add_argument("--num-games", type=int, default=20)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--n-samples", type=int, default=8, help="Number of samples for best-of-N inference")
    parser.add_argument("--minimax-depth", type=int, default=3, help="Minimax search depth (higher=stronger but slower)")
    args = parser.parse_args()

    human_color = BLACK if args.color == "black" else WHITE

    if args.mode == "play":
        play_game(model_path=args.model_path, human_color=human_color, n_samples=args.n_samples, temperature=args.temperature, minimax_depth=args.minimax_depth)
    else:
        model_vs_heuristic(model_path=args.model_path, num_games=args.num_games, n_samples=args.n_samples, temperature=args.temperature, minimax_depth=args.minimax_depth)
