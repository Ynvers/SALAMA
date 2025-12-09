"""
Fine-tune Whisper-small for Swahili ASR on Common Voice 17.
"""

import argparse
from pathlib import Path
from typing import Any, Dict

import evaluate
import numpy as np
import torch
from datasets import DatasetDict, load_from_disk
from transformers import (
    DataCollatorSpeechSeq2SeqWithPadding,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    WhisperFeatureExtractor,
    WhisperForConditionalGeneration,
    WhisperProcessor,
    WhisperTokenizer,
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
    logger.info("Loading processor and tokenizer from %s", cfg["model_name"])
    tokenizer = WhisperTokenizer.from_pretrained(
        cfg["model_name"], language=cfg["language"], task=cfg["task"]
    )
    feature_extractor = WhisperFeatureExtractor.from_pretrained(cfg["model_name"])
    processor = WhisperProcessor(feature_extractor=feature_extractor, tokenizer=tokenizer)
    return processor


def prepare_model(cfg: Dict[str, Any], processor: WhisperProcessor, logger):
    logger.info("Loading model %s", cfg["model_name"])
    model = WhisperForConditionalGeneration.from_pretrained(cfg["model_name"])
    model.config.forced_decoder_ids = processor.get_decoder_prompt_ids(
        language=cfg["language"], task=cfg["task"]
    )
    model.config.suppress_tokens = []
    model.generation_config.language = cfg["language"]
    model.generation_config.task = cfg["task"]

    if cfg.get("gradient_checkpointing", False):
        model.gradient_checkpointing_enable()
    model.config.use_cache = False  # required for gradient checkpointing
    return model


def preprocess_datasets(
    ds: DatasetDict, processor: WhisperProcessor, cfg: Dict[str, Any], logger
) -> DatasetDict:
    text_col = cfg["text_column"]
    sr = cfg["target_sample_rate"]
    first_split = next(iter(ds.keys()))
    remove_cols = ds[first_split].column_names

    def prepare(batch):
        audio = batch["audio"]
        batch["input_features"] = processor.feature_extractor(
            audio["array"], sampling_rate=sr
        ).input_features[0]
        batch["labels"] = processor.tokenizer(batch[text_col]).input_ids
        return batch

    logger.info("Tokenizing text column '%s' and extracting log-mel features", text_col)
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

    data_collator = DataCollatorSpeechSeq2SeqWithPadding(
        processor=processor, decoder_start_token_id=model.config.decoder_start_token_id
    )

    wer_metric = evaluate.load("wer")

    def compute_metrics(pred):
        pred_ids = pred.predictions
        label_ids = pred.label_ids

        if isinstance(pred_ids, tuple):
            pred_ids = pred_ids[0]
        pred_str = processor.tokenizer.batch_decode(
            pred_ids, skip_special_tokens=True
        )

        label_ids = np.where(label_ids != -100, label_ids, processor.tokenizer.pad_token_id)
        label_str = processor.tokenizer.batch_decode(
            label_ids, skip_special_tokens=True
        )

        wer = wer_metric.compute(predictions=pred_str, references=label_str)
        return {"wer": wer}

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
        predict_with_generate=cfg["predict_with_generate"],
        generation_max_length=cfg["generation_max_length"],
        fp16=cfg["fp16"],
        gradient_checkpointing=cfg["gradient_checkpointing"],
        push_to_hub=cfg["push_to_hub"],
        hub_model_id=cfg["hub_model_id"],
        report_to=["none"],
    )

    trainer = Seq2SeqTrainer(
        args=training_args,
        model=model,
        train_dataset=processed_ds[cfg["train_split"]],
        eval_dataset=processed_ds[cfg["eval_split"]],
        tokenizer=processor.tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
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

