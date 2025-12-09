"""
Fine-tune Facebook MMS TTS (Swahili) on Common Voice 17.
"""

import argparse
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from datasets import DatasetDict, load_from_disk
from torch.utils.data import DataLoader
from transformers import (
    AutoProcessor,
    MmsTtsForConditionalGeneration,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    default_data_collator,
)

from utils import ensure_dir, load_config, set_seed, setup_logging


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", type=str, default="configs/config.yaml", help="Path to YAML config."
    )
    return parser.parse_args()


def load_processed_dataset(cfg: Dict[str, Any], logger) -> DatasetDict:
    data_dir = Path(cfg["output_dir"]) / "data"
    if not data_dir.exists():
        raise FileNotFoundError(
            f"Processed dataset not found at {data_dir}. Run data_prep.py first."
        )
    logger.info("Loading processed dataset from %s", data_dir)
    return load_from_disk(data_dir)


def prepare_processor(cfg: Dict[str, Any], logger):
    logger.info("Loading processor from %s", cfg["model_name"])
    processor = AutoProcessor.from_pretrained(cfg["model_name"])
    return processor


def prepare_model(cfg: Dict[str, Any], processor, logger):
    logger.info("Loading model %s", cfg["model_name"])
    model = MmsTtsForConditionalGeneration.from_pretrained(cfg["model_name"])
    if cfg.get("gradient_checkpointing", False):
        model.gradient_checkpointing_enable()
    model.config.use_cache = False
    return model


def preprocess_datasets(
    ds: DatasetDict, processor, cfg: Dict[str, Any], logger
) -> DatasetDict:
    text_col = cfg["text_column"]
    sr = cfg["target_sample_rate"]
    first_split = next(iter(ds.keys()))
    remove_cols = [c for c in ds[first_split].column_names if c not in {text_col, "audio"}]

    def prepare(batch):
        proc = processor(
            text=batch[text_col],
            audio=batch["audio"]["array"],
            sampling_rate=sr,
        )
        batch["input_ids"] = proc["input_ids"][0]
        batch["attention_mask"] = proc["attention_mask"][0]
        batch["labels"] = proc["labels"][0]
        return batch

    logger.info("Tokenizing text and quantizing audio targets for TTS")
    return ds.map(
        prepare,
        remove_columns=remove_cols,
        num_proc=cfg["num_proc"],
    )


def main():
    args = parse_args()
    cfg = load_config(args.config)
    logger = setup_logging()
    set_seed(cfg["seed"])

    raw_ds = load_processed_dataset(cfg, logger)
    processor = prepare_processor(cfg, logger)
    model = prepare_model(cfg, processor, logger)

    processed_ds = preprocess_datasets(raw_ds, processor, cfg, logger)

    def data_collator(features: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        # Pad input_ids/labels using processor pad (labels use -100 padding automatically)
        return processor.pad(features, return_tensors="pt")

    output_dir = ensure_dir(cfg["output_dir"])

    training_args = Seq2SeqTrainingArguments(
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
        gradient_checkpointing=cfg["gradient_checkpointing"],
        push_to_hub=cfg["push_to_hub"],
        hub_model_id=cfg["hub_model_id"],
        report_to=["none"],
        predict_with_generate=False,
    )

    trainer = Seq2SeqTrainer(
        args=training_args,
        model=model,
        train_dataset=processed_ds[cfg["train_split"]],
        eval_dataset=processed_ds[cfg["eval_split"]],
        tokenizer=processor,  # for saving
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

