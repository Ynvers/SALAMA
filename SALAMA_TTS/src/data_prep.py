"""
Download and clean Common Voice 17 Swahili for MMS TTS fine-tuning.
"""

import argparse
from pathlib import Path
from typing import Any, Dict

import datasets
from datasets import Audio, DatasetDict

from utils import ensure_dir, load_config, setup_logging, set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", type=str, default="configs/config.yaml", help="Path to YAML config."
    )
    return parser.parse_args()


def load_common_voice(cfg: Dict[str, Any], logger) -> DatasetDict:
    logger.info(
        "Loading Common Voice 17: dataset=%s, language=%s",
        cfg["dataset_repo"],
        cfg["dataset_lang"],
    )
    ds = datasets.load_dataset(cfg["dataset_repo"], cfg["dataset_lang"])

    keep_splits = {cfg["train_split"], cfg["eval_split"]}
    to_drop = [name for name in ds.keys() if name not in keep_splits]
    for split in to_drop:
        logger.info("Dropping unused split: %s", split)
        ds.pop(split)

    return ds


def filter_and_cast(ds: DatasetDict, cfg: Dict[str, Any], logger) -> DatasetDict:
    target_sr = cfg["target_sample_rate"]
    ds = ds.cast_column("audio", Audio(sampling_rate=target_sr))

    text_col = cfg["text_column"]
    min_dur, max_dur = cfg["min_duration"], cfg["max_duration"]

    def has_text(batch):
        text = batch.get(text_col, "")
        return text is not None and text.strip() != ""

    def with_duration(batch):
        dur = len(batch["audio"]["array"]) / batch["audio"]["sampling_rate"]
        batch["duration"] = dur
        return batch

    logger.info("Filtering rows missing text in column '%s'", text_col)
    ds = ds.filter(has_text, num_proc=cfg["num_proc"])

    logger.info(
        "Annotating durations and filtering to %.1f - %.1f seconds",
        min_dur,
        max_dur,
    )
    ds = ds.map(with_duration, num_proc=cfg["num_proc"])
    ds = ds.filter(
        lambda b: min_dur <= b["duration"] <= max_dur,
        num_proc=cfg["num_proc"],
    )
    return ds


def truncate_text(ds: DatasetDict, cfg: Dict[str, Any], logger) -> DatasetDict:
    max_len = cfg["max_input_length"]
    col = cfg["text_column"]
    logger.info("Truncating text to max %d characters", max_len)

    def _trim(batch):
        txt = batch[col]
        batch[col] = txt[:max_len]
        return batch

    return ds.map(_trim, num_proc=cfg["num_proc"])


def main():
    args = parse_args()
    cfg = load_config(args.config)
    logger = setup_logging()
    set_seed(cfg["seed"])

    raw_ds = load_common_voice(cfg, logger)
    processed = filter_and_cast(raw_ds, cfg, logger)
    processed = truncate_text(processed, cfg, logger)

    out_dir = ensure_dir(Path(cfg["output_dir"]) / "data")
    logger.info("Saving processed dataset to %s", out_dir)
    processed.save_to_disk(out_dir)
    logger.info("Done. Splits saved: %s", list(processed.keys()))


if __name__ == "__main__":
    main()

