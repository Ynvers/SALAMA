# MMS TTS Swahili Fine-tuning (Common Voice 17)

Minimal, reproducible setup to fine-tune Facebook MMS TTS (Swahili) on Mozilla Common Voice 17.

## Quick start
1) Create venv and install deps
- `python -m venv .venv && source .venv/bin/activate` (or `.\.venv\Scripts\activate` on Windows)
- `pip install -r requirements.txt`

2) (Optional) Login to Hugging Face if you plan to push checkpoints
- `huggingface-cli login`

3) Prepare dataset (downloads CV17 automatically)
- `python src/data_prep.py --config configs/config.yaml`

4) Train MMS TTS (Swahili)
- `python src/train.py --config configs/config.yaml`

## Repo layout
- `configs/config.yaml` – hyperparameters, dataset settings, paths.
- `src/data_prep.py` – downloads CV17 Swahili, filters duration, truncates text, saves processed dataset to disk.
- `src/train.py` – fine-tunes `facebook/mms-tts-swa` using Seq2SeqTrainer with AutoProcessor.
- `src/utils.py` – config loading, logging, seeding, path helpers.

## Notes and tips
- Default model: `facebook/mms-tts-swa` (Swahili). If you prefer another MMS checkpoint, change `model_name` and `language` in the config.
- Text is truncated to `max_input_length` characters to avoid overly long inputs.
- Duration filter keeps clips between 1–12s; adjust in the config if needed.
- Mixed precision and gradient checkpointing are enabled to lower memory use; adjust batch size/accumulation to fit your GPU.
- Outputs (checkpoints, metrics, processed dataset) go to `outputs/mms-tts-sw-cv17/` by default.

## Pushing to the Hub
- Set `push_to_hub: true` and `hub_model_id: your-username/mms-tts-swahili-cv17` in `configs/config.yaml`.

