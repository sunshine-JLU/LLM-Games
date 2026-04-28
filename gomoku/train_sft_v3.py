"""SFT v3 training: minimax-quality data, improved training."""
import os
import random
import json
import torch
from datasets import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForSeq2Seq,
)
from peft import LoraConfig, get_peft_model, TaskType

MODEL_PATH = "/root/autodl-tmp/Qwen2.5-0.5B-Instruct"
DATA_DIR = "/root/autodl-tmp/gomoku/data"
OUTPUT_DIR = "/root/autodl-tmp/gomoku/sft_v3_output"
MAX_SEQ_LENGTH = 256


def load_data():
    train_data = []
    with open(os.path.join(DATA_DIR, "train_v3.jsonl")) as f:
        for line in f:
            train_data.append(json.loads(line.strip()))
    val_data = []
    with open(os.path.join(DATA_DIR, "val_v3.jsonl")) as f:
        for line in f:
            val_data.append(json.loads(line.strip()))
    return train_data, val_data


def preprocess(example, tokenizer):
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


def main():
    print("Loading tokenizer and model...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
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

    print("Loading data...")
    train_data, val_data = load_data()
    print(f"Train: {len(train_data)}, Val: {len(val_data)}")

    random.seed(42)
    if len(train_data) > 80000:
        train_data = random.sample(train_data, 80000)
        print(f"Subsampled to {len(train_data)} train examples")

    train_dataset = Dataset.from_list(train_data)
    val_dataset = Dataset.from_list(val_data[:2000])

    train_dataset = train_dataset.map(
        lambda x: preprocess(x, tokenizer),
        remove_columns=train_dataset.column_names,
        num_proc=4,
    )
    val_dataset = val_dataset.map(
        lambda x: preprocess(x, tokenizer),
        remove_columns=val_dataset.column_names,
        num_proc=4,
    )

    data_collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, padding=True, max_length=MAX_SEQ_LENGTH)

    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        num_train_epochs=4,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        gradient_accumulation_steps=4,
        learning_rate=1e-4,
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

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=data_collator,
    )

    print("Starting SFT v3 training...")
    trainer.train()

    print("Saving model...")
    final_path = os.path.join(OUTPUT_DIR, "final")
    trainer.save_model(final_path)
    tokenizer.save_pretrained(final_path)

    print("Merging and saving standalone model...")
    merged_model = model.merge_and_unload()
    merged_path = "/root/autodl-tmp/gomoku/sft_v3_merged"
    merged_model.save_pretrained(merged_path)
    tokenizer.save_pretrained(merged_path)
    print(f"Merged model saved to {merged_path}")


if __name__ == "__main__":
    main()
