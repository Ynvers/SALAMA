"""
Fine-tune Jacaranda/UlizaLlama3 on an Alpaca-style Swahili dataset using LoRA.
"""

import argparse
from pathlib import Path
from typing import Any, Dict, List

import torch
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

from utils import ensure_dir, load_config, set_seed, setup_logging


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", type=str, default="configs/uliza_config.yaml", help="Path to YAML config."
    )
    return parser.parse_args()


def load_splits(cfg: Dict[str, Any], logger):
    logger.info("Loading dataset: %s", cfg["dataset_repo"])
    ds = load_dataset(cfg["dataset_repo"])

    train_split = cfg["train_split"]
    eval_split = cfg.get("eval_split")
    eval_ratio = cfg.get("eval_ratio", 0.05)

    if eval_split and eval_split in ds:
        train_ds = ds[train_split]
        eval_ds = ds[eval_split]
    else:
        logger.info("Eval split not found; creating %.2f%% holdout from %s", eval_ratio * 100, train_split)
        split = ds[train_split].train_test_split(test_size=eval_ratio, seed=cfg["seed"])
        train_ds = split["train"]
        eval_ds = split["test"]

    return train_ds, eval_ds


def prepare_tokenizer(cfg: Dict[str, Any], logger):
    logger.info("Loading tokenizer: %s", cfg["tokenizer_name"])
    tokenizer = AutoTokenizer.from_pretrained(cfg["tokenizer_name"], use_fast=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    return tokenizer


def prepare_model(cfg: Dict[str, Any], tokenizer, logger):
    logger.info("Loading model: %s", cfg["model_name"])
    bnb_config = None
    if cfg.get("use_4bit", False):
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16 if cfg.get("bf16", True) else torch.float16,
        )

    model = AutoModelForCausalLM.from_pretrained(
        cfg["model_name"],
        torch_dtype=torch.bfloat16 if cfg.get("bf16", True) else torch.float16,
        device_map="auto",
        quantization_config=bnb_config,
    )

    if cfg.get("use_4bit", False):
        model = prepare_model_for_kbit_training(model)

    if cfg.get("gradient_checkpointing", False):
        model.gradient_checkpointing_enable()
        model.config.use_cache = False
    else:
        model.config.use_cache = True

    lora_cfg = cfg.get("lora", {})
    lora = LoraConfig(
        r=lora_cfg.get("r", 16),
        lora_alpha=lora_cfg.get("alpha", 32),
        lora_dropout=lora_cfg.get("dropout", 0.05),
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=lora_cfg.get("target_modules"),
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()
    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.eos_token_id = tokenizer.eos_token_id
    return model


def format_examples(train_ds, eval_ds, tokenizer, cfg: Dict[str, Any], logger):
    fields = cfg["text_fields"]
    sys_prompt = cfg.get("system_prompt", "")
    max_length = cfg["max_length"]

    def build_text(example):
        instr = example.get(fields["instruction"], "") or ""
        inp = example.get(fields["input"], "") or ""
        output = example.get(fields["output"], "") or ""

        user_content = instr if not inp else f"{instr}\n{inp}"

        messages = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": output},
        ]

        text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False
        )
        return {"text": text}

    logger.info("Formatting examples with chat template")
    train_ds = train_ds.map(build_text, num_proc=cfg["num_proc"] if "num_proc" in cfg else None)
    eval_ds = eval_ds.map(build_text, num_proc=cfg["num_proc"] if "num_proc" in cfg else None)

    def tokenize(batch):
        tokenized = tokenizer(
            batch["text"],
            truncation=True,
            max_length=max_length,
            padding=False,
        )
        tokenized["labels"] = tokenized["input_ids"].copy()
        return tokenized

    remove_cols = list(set(train_ds.column_names) - {"text"})

    train_ds = train_ds.map(
        tokenize,
        batched=True,
        remove_columns=remove_cols,
    )
    eval_ds = eval_ds.map(
        tokenize,
        batched=True,
        remove_columns=remove_cols,
    )

    return train_ds, eval_ds


def main():
    args = parse_args()
    cfg = load_config(args.config)
    logger = setup_logging()
    set_seed(cfg["seed"])

    train_ds, eval_ds = load_splits(cfg, logger)
    tokenizer = prepare_tokenizer(cfg, logger)
    model = prepare_model(cfg, tokenizer, logger)

    train_ds, eval_ds = format_examples(train_ds, eval_ds, tokenizer, cfg, logger)

    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    output_dir = ensure_dir(cfg["output_dir"])

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        per_device_train_batch_size=cfg["train_batch_size"],
        per_device_eval_batch_size=cfg["eval_batch_size"],
        gradient_accumulation_steps=cfg["gradient_accumulation_steps"],
        learning_rate=cfg["learning_rate"],
        weight_decay=cfg["weight_decay"],
        num_train_epochs=cfg["num_train_epochs"],
        max_steps=cfg["max_steps"],
        warmup_steps=cfg["warmup_steps"],
        logging_steps=cfg["logging_steps"],
        evaluation_strategy="steps",
        eval_steps=cfg["eval_steps"],
        save_steps=cfg["save_steps"],
        save_total_limit=cfg["save_total_limit"],
        fp16=cfg["fp16"],
        bf16=cfg["bf16"],
        gradient_checkpointing=cfg["gradient_checkpointing"],
        push_to_hub=cfg["push_to_hub"],
        hub_model_id=cfg["hub_model_id"],
        report_to=["none"],
        lr_scheduler_type="cosine",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        tokenizer=tokenizer,
        data_collator=data_collator,
    )

    logger.info("Starting training")
    trainer.train()
    logger.info("Evaluating best checkpoint")
    metrics = trainer.evaluate()
    trainer.log_metrics("eval", metrics)
    trainer.save_metrics("eval", metrics)
    trainer.save_state()

    if cfg["push_to_hub"]:
        logger.info("Pushing model to Hub: %s", cfg["hub_model_id"])
        trainer.push_to_hub()


if __name__ == "__main__":
    main()

