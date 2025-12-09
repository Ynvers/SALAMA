# Whisper-small Swahili Fine-tuning (Common Voice 17)

Minimal, reproducible setup to fine-tune OpenAI Whisper-small for Swahili ASR using Mozilla Common Voice 17.

## Quick start
- `python -m venv .venv && source .venv/bin/activate` (or `.\.venv\Scripts\activate` on Windows)
- `pip install -r requirements.txt`
- Login to Hugging Face if you want to push artifacts: `huggingface-cli login`
- Edit `configs/config.yaml` if you need different batch sizes/paths.
- Prepare dataset (downloads Common Voice 17 automatically): `python src/data_prep.py --config configs/config.yaml`
- Train: `python src/train.py --config configs/config.yaml`

## Repo layout
- `configs/config.yaml` – default hyperparameters/paths.
- `src/data_prep.py` – downloads and cleans Common Voice 17 Swahili, saves a processed dataset to disk.
- `src/train.py` – fine-tunes Whisper-small with Seq2SeqTrainer and computes WER.
- `src/utils.py` – config loader, logging helper, deterministic seeding.

## Notes
- Defaults target the `sw` locale from `mozilla-foundation/common_voice_17_0`.
- Training uses language and task prompts (`language="swahili"`, `task="transcribe"`).
- Uses gradient checkpointing, mixed precision, and optional gradient accumulation to fit on a single GPU.
- Checkpoints and logs write under `outputs/` by default; adjust in the config.

