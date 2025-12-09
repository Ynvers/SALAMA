# UlizaLlama3 Swahili Fine-tuning (Alpaca-style)

Minimal, reproducible repo to fine-tune `Jacaranda/UlizaLlama3` on an Alpaca-format Swahili dataset using LoRA + (optional) 4-bit loading.

## Quick start
1) Create venv & install
- `python -m venv .venv && source .venv/bin/activate` (or `.\.venv\Scripts\activate` on Windows)
- `pip install -r requirements.txt`

2) (Optional) Login to Hugging Face if pushing to Hub
- `huggingface-cli login`

3) Edit config if needed
- `configs/uliza_config.yaml` (dataset repo, splits, LoRA, batch size, 4-bit)

4) Train
- `python src/train_uliza.py --config configs/uliza_config.yaml`

## Repo layout
- `configs/uliza_config.yaml` – dataset/model hyperparams, LoRA, quantization.
- `src/train_uliza.py` – loads Alpaca-style data, formats with chat template, applies LoRA, trains with `Trainer`.
- `src/utils.py` – config loading, logging, seeding, path helpers.

## Important settings
- Dataset defaults to `kadehi/alpaca-swahili` (fields: instruction/input/output). Set another HF dataset if needed; if no eval split, a small holdout is created.
- Model: `Jacaranda/UlizaLlama3`. 4-bit quantization on by default (`use_4bit: true`); disable if you want full-precision fine-tuning.
- LoRA targets default transformer projections; tune `r/alpha/dropout/target_modules` in config.
- `max_length` defaults to 1024; lower if you hit OOM.

## Pushing to the Hub
- Set `push_to_hub: true` and `hub_model_id` in `configs/uliza_config.yaml`.

