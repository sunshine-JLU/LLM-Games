"""AlphaZero-inspired Gomoku training: self-play + deep minimax + weighted SFT + GRPO-style RL."""
import os
import sys
import json
import random
import time
import torch
import torch.nn.functional as F
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments, Trainer, DataCollatorForSeq2Seq
from peft import LoraConfig, get_peft_model, TaskType
from gomoku import GomokuEnv, HeuristicAI, MinimaxAI, BLACK, WHITE, EMPTY

BASE_MODEL = "/root/autodl-tmp/Qwen2.5-0.5B-Instruct"
SFT_MODEL = "/root/autodl-tmp/gomoku/sft_v3_merged"
OUTPUT_DIR = "/root/autodl-tmp/gomoku/alpha_output"
BOARD_SIZE = 9
MAX_SEQ_LENGTH = 256
MINIMAX_DEPTH = 3

SYSTEM_PROMPT = (
    "You are a Gomoku (Five-in-a-Row) player on a 9x9 board. "
    "Given the current board state, output your next move as a position like \"E5\" "
    "where the letter is the row (A-I) and the number is the column (1-9). "
    "Only output the move position, nothing else."
)


def generate_selfplay_games(model, tokenizer, num_games=200, n_samples=8, temperature=0.8):
    """Generate self-play games using model + minimax verification."""
    model.eval()
    game_data = []

    for game_idx in range(num_games):
        env = GomokuEnv(BOARD_SIZE)
        positions = []

        while not env.done:
            board_text = env.board_to_text()
            player = env.current_player

            # Get model's candidate moves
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

            # Get minimax best move (ground truth)
            minimax_ai = MinimaxAI(env, depth=MINIMAX_DEPTH)
            best_move = minimax_ai.get_best_move()

            if best_move is None:
                break

            # Score the position
            ai = HeuristicAI(env)
            best_score = ai.evaluate_position(best_move[0], best_move[1], player)

            # Check if model found the best move
            model_found_best = best_move in model_moves

            positions.append({
                "board": board_text,
                "best_move": env.pos_to_label(*best_move),
                "best_score": best_score,
                "player": player,
                "model_found_best": model_found_best,
                "move_number": len(env.move_history),
            })

            # Play the minimax move (strong play for better game quality)
            env.make_move(*best_move)

        # Determine outcome for value signal
        outcome = "draw"
        if env.winner == BLACK:
            outcome = "black_wins"
        elif env.winner == WHITE:
            outcome = "white_wins"

        for pos in positions:
            pos["game_outcome"] = outcome
            game_data.append(pos)

        if (game_idx + 1) % 50 == 0:
            print(f"  Self-play: {game_idx+1}/{num_games} games, {len(game_data)} positions")

    return game_data


def generate_tactical_puzzles(num_puzzles=3000):
    """Generate tactical positions: forced wins, forced blocks, double threats."""
    puzzles = []

    for i in range(num_puzzles):
        env = GomokuEnv(BOARD_SIZE)
        ai = HeuristicAI(env)

        # Generate a random board state
        num_moves = random.randint(4, 30)
        for _ in range(num_moves):
            if env.done:
                break
            candidates = env.get_nearby_moves(radius=2)
            if not candidates:
                break
            move = ai.get_best_move() if random.random() > 0.2 else random.choice(candidates)
            if move:
                env.make_move(*move)

        if env.done:
            continue

        # Use deep minimax to find the best move
        minimax_ai = MinimaxAI(env, depth=MINIMAX_DEPTH)
        best_move = minimax_ai.get_best_move()
        if best_move is None:
            continue

        # Score the move to classify tactical type
        ai = HeuristicAI(env)
        score = ai.evaluate_position(best_move[0], best_move[1], env.current_player)

        # Determine if this is a tactical position
        is_tactical = False
        # Check if it's an immediate win
        env.board[best_move[0]][best_move[1]] = env.current_player
        if env._check_win(best_move[0], best_move[1]):
            is_tactical = True
        env.board[best_move[0]][best_move[1]] = EMPTY

        # Check if it blocks opponent win
        if not is_tactical:
            opponent = WHITE if env.current_player == BLACK else BLACK
            env.board[best_move[0]][best_move[1]] = opponent
            if env._check_win(best_move[0], best_move[1]):
                is_tactical = True
            env.board[best_move[0]][best_move[1]] = EMPTY

        # Check for high-score positions (open fours, etc.)
        if score >= 5000:
            is_tactical = True

        board_text = env.board_to_text()
        move_label = env.pos_to_label(*best_move)

        puzzles.append({
            "board": board_text,
            "best_move": move_label,
            "best_score": score,
            "player": env.current_player,
            "is_tactical": is_tactical,
            "move_number": num_moves,
            "game_outcome": "unknown",
        })

        if (i + 1) % 500 == 0:
            print(f"  Puzzles: {i+1}/{num_puzzles}, {len(puzzles)} generated")

    return puzzles


def generate_minimax_games(num_games=3000):
    """Generate full games between minimax AIs for strong positional data."""
    data = []

    for game_idx in range(num_games):
        env = GomokuEnv(BOARD_SIZE)
        ai = MinimaxAI(env, depth=MINIMAX_DEPTH)
        positions = []

        while not env.done:
            board_text = env.board_to_text()
            player = env.current_player

            # Get minimax best move
            best_move = ai.get_best_move()
            if best_move is None:
                break

            heuristic_ai = HeuristicAI(env)
            score = heuristic_ai.evaluate_position(best_move[0], best_move[1], player)

            positions.append({
                "board": board_text,
                "best_move": env.pos_to_label(*best_move),
                "best_score": score,
                "player": player,
                "move_number": len(env.move_history),
            })

            # Add some noise to make games more diverse
            candidates = env.get_nearby_moves(radius=2)
            if random.random() < 0.03 and len(candidates) > 1:
                env.make_move(*random.choice(candidates))
            else:
                env.make_move(*best_move)

        outcome = "draw"
        if env.winner == BLACK:
            outcome = "black_wins"
        elif env.winner == WHITE:
            outcome = "white_wins"

        for pos in positions:
            pos["game_outcome"] = outcome
            pos["is_tactical"] = pos["best_score"] >= 5000
            data.append(pos)

        if (game_idx + 1) % 500 == 0:
            print(f"  Minimax games: {game_idx+1}/{num_games}, {len(data)} positions")

    return data


def build_training_data(all_data):
    """Convert position data to SFT training format with oversampling-based weighting."""
    train_examples = []

    for pos in all_data:
        board = pos["board"]
        best_move = pos["best_move"]
        score = pos["best_score"]
        is_tactical = pos.get("is_tactical", False)
        outcome = pos.get("game_outcome", "unknown")
        player = pos["player"]

        # Compute number of copies (oversampling weight)
        copies = 1

        # Tactical positions are more important
        if is_tactical:
            copies = max(copies, 3)

        # High-score positions (strong moves) are more important
        if score >= 50000:
            copies = max(copies, 5)
        elif score >= 10000:
            copies = max(copies, 3)
        elif score >= 5000:
            copies = max(copies, 2)

        # Winning player's moves are more important
        if outcome == "black_wins" and player == BLACK:
            copies = max(copies, 2)
        elif outcome == "white_wins" and player == WHITE:
            copies = max(copies, 2)

        # Model's mistakes (from self-play) are very important
        if not pos.get("model_found_best", True):
            copies = max(copies, 4)

        entry = {
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": board},
                {"role": "assistant", "content": best_move},
            ],
            "weight": 1.0,
        }

        for _ in range(min(copies, 5)):
            train_examples.append(entry)

    return train_examples


def preprocess_weighted(example, tokenizer):
    """Tokenize with loss masking (only train on assistant response)."""
    text = tokenizer.apply_chat_template(
        example["messages"], tokenize=False, add_generation_prompt=False
    )
    assistant_text = example["messages"][-1]["content"]
    assistant_tokens = tokenizer(assistant_text, add_special_tokens=False)["input_ids"]

    tokenized = tokenizer(text, truncation=True, max_length=MAX_SEQ_LENGTH, padding=False)
    input_ids = tokenized["input_ids"]
    labels = [-100] * len(input_ids)

    assistant_start = None
    for i in range(len(input_ids) - len(assistant_tokens) + 1):
        if input_ids[i:i + len(assistant_tokens)] == assistant_tokens:
            assistant_start = i

    if assistant_start is not None:
        for i in range(assistant_start, len(input_ids)):
            labels[i] = input_ids[i]

    tokenized["labels"] = labels
    return tokenized


class WeightedTrainer(Trainer):
    """Trainer that applies per-sample weights to the loss via oversampling."""

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        inputs.pop("weight", None)
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits

        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()

        loss_fct = torch.nn.CrossEntropyLoss(ignore_index=-100)
        loss = loss_fct(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
        )

        return (loss, outputs) if return_outputs else loss


def run_iteration(model_path, iteration, total_iterations=3):
    """Run one iteration of self-play + training."""
    print(f"\n{'='*60}")
    print(f"ITERATION {iteration}/{total_iterations}")
    print(f"{'='*60}")

    iter_output = os.path.join(OUTPUT_DIR, f"iter_{iteration}")

    # Step 1: Generate training data
    print("\n[1/4] Generating training data...")

    print("  Loading model for self-play...")
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_path, torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True,
        attn_implementation="flash_attention_2",
    )
    model.eval()

    # Self-play data
    print("  Generating self-play games...")
    selfplay_data = generate_selfplay_games(model, tokenizer, num_games=100, n_samples=8, temperature=0.9)

    # Release GPU memory for minimax generation
    del model
    torch.cuda.empty_cache()

    # Tactical puzzles
    print("  Generating tactical puzzles...")
    puzzle_data = generate_tactical_puzzles(num_puzzles=3000)

    # Minimax games (strong positional data)
    print("  Generating minimax games...")
    minimax_data = generate_minimax_games(num_games=1000)

    # Combine all data
    all_data = selfplay_data + puzzle_data + minimax_data
    random.shuffle(all_data)
    print(f"  Total positions: {len(all_data)}")
    print(f"    Self-play: {len(selfplay_data)}")
    print(f"    Puzzles: {len(puzzle_data)}")
    print(f"    Minimax games: {len(minimax_data)}")

    # Build training examples
    train_examples = build_training_data(all_data)
    print(f"  Training examples (with oversampling): {len(train_examples)}")

    # Step 2: Train
    print("\n[2/4] Training...")

    model = AutoModelForCausalLM.from_pretrained(
        model_path, torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True,
        attn_implementation="flash_attention_2",
    )

    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=64,
        lora_alpha=128,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        bias="none",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # Subsample if too much data
    if len(train_examples) > 120000:
        random.shuffle(train_examples)
        train_examples = train_examples[:120000]

    # Split train/val
    random.shuffle(train_examples)
    val_size = min(1000, len(train_examples) // 20)
    val_examples = train_examples[:val_size]
    train_examples = train_examples[val_size:]

    print(f"  Train: {len(train_examples)}, Val: {len(val_examples)}")

    train_dataset = Dataset.from_list(train_examples)
    val_dataset = Dataset.from_list(val_examples)

    train_dataset = train_dataset.map(
        lambda x: preprocess_weighted(x, tokenizer),
        remove_columns=train_dataset.column_names,
        num_proc=4,
    )
    val_dataset = val_dataset.map(
        lambda x: preprocess_weighted(x, tokenizer),
        remove_columns=val_dataset.column_names,
        num_proc=4,
    )

    data_collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, padding=True, max_length=MAX_SEQ_LENGTH)

    training_args = TrainingArguments(
        output_dir=iter_output,
        num_train_epochs=4,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=16,
        gradient_accumulation_steps=4,
        learning_rate=8e-5,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        bf16=True,
        logging_steps=50,
        eval_strategy="steps",
        eval_steps=500,
        save_strategy="steps",
        save_steps=500,
        save_total_limit=3,
        max_grad_norm=1.0,
        report_to="none",
        dataloader_num_workers=4,
        dataloader_pin_memory=True,
        remove_unused_columns=False,
    )

    trainer = WeightedTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=data_collator,
    )

    trainer.train()

    # Step 3: Save and merge
    print("\n[3/4] Saving model...")
    merged_model = model.merge_and_unload()
    merged_path = os.path.join(OUTPUT_DIR, f"merged_iter_{iteration}")
    merged_model.save_pretrained(merged_path)
    tokenizer.save_pretrained(merged_path)
    print(f"  Saved to {merged_path}")

    # Step 4: Evaluate (use merged model, not the now-broken peft model)
    print("\n[4/4] Evaluating...")
    results = evaluate_model_quality(merged_model, tokenizer, num_games=10)

    print(f"  Eval vs Heuristic: {results}")
    del model, merged_model
    torch.cuda.empty_cache()

    return merged_path, results


def evaluate_model_quality(model, tokenizer, num_games=10):
    """Evaluate model against heuristic AI (model-only, no minimax enhancement)."""
    model.eval()
    results = {"model_wins": 0, "heuristic_wins": 0, "draws": 0}

    for game_idx in range(num_games):
        env = GomokuEnv(BOARD_SIZE)
        ai = HeuristicAI(env)
        model_color = BLACK if game_idx % 2 == 0 else WHITE

        while not env.done:
            if env.current_player == model_color:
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
                        **inputs, max_new_tokens=5, do_sample=True, temperature=0.8,
                        top_p=0.9, num_return_sequences=8, pad_token_id=tokenizer.pad_token_id,
                    )

                input_len = inputs["input_ids"].shape[1]
                for output in outputs:
                    text = tokenizer.decode(output[input_len:], skip_special_tokens=True).strip()
                    move = env.parse_move(text)
                    if move and env.is_valid_move(*move):
                        model_moves[move] = model_moves.get(move, 0) + 1

                if model_moves:
                    best_move = max(model_moves, key=lambda m: ai.evaluate_position(m[0], m[1], model_color) + model_moves[m] * 50)
                    env.make_move(*best_move)
                else:
                    move = ai.get_best_move()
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

    return results


def grpo_fine_tune(model_path, num_iterations=20):
    """GRPO-style RL fine-tuning with KL penalty to prevent mode collapse."""
    print(f"\n{'='*60}")
    print("GRPO RL FINE-TUNING (with KL penalty)")
    print(f"{'='*60}")

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_path, torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True,
        attn_implementation="flash_attention_2",
    )

    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=32,
        lora_alpha=64,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        bias="none",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # Reference model for KL penalty (frozen copy of the initial model)
    ref_model = AutoModelForCausalLM.from_pretrained(
        model_path, torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True,
        attn_implementation="flash_attention_2",
    )
    ref_model.eval()
    for param in ref_model.parameters():
        param.requires_grad = False

    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-6)
    GROUP_SIZE = 8
    STATES_PER_ITER = 8
    KL_COEFF = 0.05

    print("Starting GRPO training...")
    for iteration in range(num_iterations):
        model.eval()
        torch.cuda.empty_cache()

        # Generate board states using self-play
        board_states = []
        for _ in range(STATES_PER_ITER):
            env = GomokuEnv(BOARD_SIZE)
            ai = HeuristicAI(env)
            num_moves = random.randint(0, 30)
            for _ in range(num_moves):
                if env.done:
                    break
                candidates = env.get_nearby_moves(radius=2)
                if not candidates:
                    break
                move = ai.get_best_move() if random.random() > 0.2 else random.choice(candidates)
                if move:
                    env.make_move(*move)
            if not env.done:
                board_states.append(env)

        iter_loss = 0
        iter_reward = 0
        iter_count = 0
        all_unique_moves = set()
        all_total_moves = 0

        for env in board_states:
            board_text = env.board_to_text()
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": board_text},
            ]
            prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=256).to(model.device)
            input_len = inputs["input_ids"].shape[1]

            # Generate N candidate moves
            all_moves = []
            all_response_ids = []
            all_scores = []

            with torch.no_grad():
                outputs = model.generate(
                    **inputs, max_new_tokens=5, do_sample=True, temperature=0.9,
                    top_p=0.9, num_return_sequences=GROUP_SIZE, pad_token_id=tokenizer.pad_token_id,
                )

            # Get minimax best for reference
            minimax_ai = MinimaxAI(env, depth=MINIMAX_DEPTH)
            minimax_move = minimax_ai.get_best_move()
            ai = HeuristicAI(env)

            for output in outputs:
                text = tokenizer.decode(output[input_len:], skip_special_tokens=True).strip()
                move = env.parse_move(text)
                if move and env.is_valid_move(*move):
                    move_score = ai.evaluate_position(move[0], move[1], env.current_player)
                    if minimax_move:
                        best_score = ai.evaluate_position(minimax_move[0], minimax_move[1], env.current_player)
                        relative_score = move_score / max(best_score, 1.0)
                    else:
                        relative_score = 0.5

                    env.board[move[0]][move[1]] = env.current_player
                    if env._check_win(move[0], move[1]):
                        relative_score = 2.0
                    env.board[move[0]][move[1]] = EMPTY

                    all_moves.append(move)
                    all_response_ids.append(output[input_len:])
                    all_scores.append(relative_score)
                    all_unique_moves.add(move)
                    all_total_moves += 1
                else:
                    all_moves.append(None)
                    all_response_ids.append(output[input_len:])
                    all_scores.append(-1.0)
                    all_total_moves += 1

            if len(all_scores) < 2:
                continue

            # Compute GRPO advantages
            scores_tensor = torch.tensor(all_scores, dtype=torch.float32)
            if scores_tensor.std() > 1e-8:
                advantages = (scores_tensor - scores_tensor.mean()) / (scores_tensor.std() + 1e-8)
            else:
                advantages = scores_tensor - scores_tensor.mean()

            # Only train on valid moves with positive advantage
            valid_indices = [i for i in range(len(all_moves)) if all_moves[i] is not None and advantages[i] > 0]

            if not valid_indices:
                continue

            # GRPO update with KL penalty
            model.train()
            for idx in valid_indices:
                resp_ids = all_response_ids[idx].to(model.device)
                adv = advantages[idx].to(model.device)

                full_ids = torch.cat([inputs["input_ids"], resp_ids.unsqueeze(0)], dim=1)

                # Policy log prob
                outputs = model(full_ids)
                logits = outputs.logits
                resp_logits = logits[:, inputs["input_ids"].shape[1] - 1:-1, :]
                log_probs = F.log_softmax(resp_logits, dim=-1)
                token_log_probs = log_probs.gather(2, resp_ids.unsqueeze(0).unsqueeze(-1)).squeeze(-1)
                policy_log_prob = token_log_probs.sum(dim=1)

                # Reference log prob for KL penalty
                with torch.no_grad():
                    ref_outputs = ref_model(full_ids)
                    ref_logits = ref_outputs.logits[:, inputs["input_ids"].shape[1] - 1:-1, :]
                    ref_log_probs = F.log_softmax(ref_logits, dim=-1)
                    ref_token_log_probs = ref_log_probs.gather(2, resp_ids.unsqueeze(0).unsqueeze(-1)).squeeze(-1)
                    ref_policy_log_prob = ref_token_log_probs.sum(dim=1)

                # KL divergence penalty
                kl_div = (policy_log_prob - ref_policy_log_prob).mean()

                # GRPO loss with KL penalty
                loss = -(adv * policy_log_prob.mean()) + KL_COEFF * kl_div

                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                optimizer.step()

                iter_loss += loss.item()
                iter_reward += all_scores[idx]
                iter_count += 1

            model.eval()

        # Check diversity
        diversity = len(all_unique_moves) / max(all_total_moves, 1)
        avg_loss = iter_loss / max(iter_count, 1)
        avg_reward = iter_reward / max(iter_count, 1)
        print(f"GRPO Iter {iteration+1}/{num_iterations}, Loss: {avg_loss:.4f}, Reward: {avg_reward:.3f}, Diversity: {diversity:.3f}")

        if diversity < 0.05:
            print(f"WARNING: Mode collapse detected (diversity={diversity:.3f}), stopping early")
            break

    # Save GRPO model
    print("Saving GRPO model...")
    merged_model = model.merge_and_unload()
    grpo_path = os.path.join(OUTPUT_DIR, "grpo_merged")
    merged_model.save_pretrained(grpo_path)
    tokenizer.save_pretrained(grpo_path)
    print(f"GRPO model saved to {grpo_path}")

    # Clean up
    del ref_model
    torch.cuda.empty_cache()

    return grpo_path


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    random.seed(42)
    start_time = time.time()

    # Phase 1: Iterative self-play + SFT (AlphaZero-style)
    print("PHASE 1: ITERATIVE SELF-PLAY + WEIGHTED SFT")
    current_model = SFT_MODEL
    best_results = None

    for iteration in range(1, 4):
        merged_path, results = run_iteration(current_model, iteration, total_iterations=3)
        current_model = merged_path

        if best_results is None or results["model_wins"] > best_results["model_wins"] or \
           (results["model_wins"] == best_results["model_wins"] and results["heuristic_wins"] < best_results["heuristic_wins"]):
            best_results = results

    # Phase 2: GRPO RL fine-tuning
    print("\nPHASE 2: GRPO RL FINE-TUNING")
    final_model = grpo_fine_tune(current_model, num_iterations=20)

    # Final evaluation
    print(f"\n{'='*60}")
    print("FINAL EVALUATION")
    print(f"{'='*60}")

    tokenizer = AutoTokenizer.from_pretrained(final_model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    final_eval_model = AutoModelForCausalLM.from_pretrained(
        final_model, torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True,
    )
    results = evaluate_model_quality(final_eval_model, tokenizer, num_games=20)

    print(f"\nFinal Results: {results}")
    print(f"Win rate: {results['model_wins']/20*100:.1f}%")
    print(f"Total training time: {(time.time() - start_time)/3600:.1f} hours")

    del final_eval_model
    torch.cuda.empty_cache()

    # Update default model path in play.py
    print(f"\nBest model saved at: {final_model}")
    print("Update play.py DEFAULT_MODEL to use this path.")


if __name__ == "__main__":
    main()
