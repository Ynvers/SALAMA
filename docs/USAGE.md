# SALAMA — Usage Guide

A complete guide to running, training, and customizing the SALAMA Speech-to-Speech AI framework for African languages (Swahili PoC).

---

## Table of Contents

1. [Prerequisites](#prerequisites)
2. [Quick Start](#quick-start)
3. [Running the Pipeline](#running-the-pipeline)
4. [Training Models](#training-models)
5. [Using Custom Models](#using-custom-models)
6. [Troubleshooting](#troubleshooting)
7. [Environment Variables](#environment-variables)

---

## Prerequisites

### System Requirements

| Requirement | Details |
|---|---|
| **Python** | 3.9 or higher |
| **GPU** | NVIDIA CUDA-capable GPU recommended (CPU works but is slower) |
| **OS** | Linux (tested), macOS/Windows may require adjustments |
| **RAM** | 8 GB minimum, 16 GB+ recommended for training |
| **Disk** | ~10 GB for models and datasets |

### Software Dependencies

1. **espeak-ng** — Required by the TTS phonemizer for text-to-phoneme conversion:

   ```bash
   # Ubuntu / Debian
   sudo apt install espeak-ng

   # Fedora
   sudo dnf install espeak-ng

   # macOS
   brew install espeak-ng
   ```

2. **Ollama** — Serves the LLM locally:

   ```bash
   curl -fsSL https://ollama.com/install.sh | sh
   ```

   After installation, pull the default model:

   ```bash
   ollama pull ulizallama:latest
   ```

3. **Python packages** — Install all dependencies:

   ```bash
   python -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
   ```

4. **Audio hardware** — A working microphone (for speech input modes) and speakers/headphones (for audio output modes).

### Required Model Files

Before running the pipeline, ensure you have:

- **STT model** — A Whisper-compatible model directory at `models/SALAMA_B3/` (relative to project root)
- **TTS model** — An ONNX model file at `swahili_tts.onnx` (relative to project root)
- **Voice embeddings** — `voices.json` in the `SALAMA/` directory
- **LLM model** — `ulizallama:latest` pulled into Ollama

---

## Quick Start

The fastest path from clone to running conversation:

```bash
# 1. Clone and enter the project
git clone https://github.com/Ai4Innov/SALAMA.git
cd SALAMA

# 2. Create a virtual environment
python -m venv venv
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Install system dependency
sudo apt install espeak-ng

# 5. Start Ollama (in a separate terminal)
ollama serve

# 6. Pull the LLM model
ollama pull ulizallama:latest

# 7. Copy .env.example to .env and adjust if needed
cp .env.example .env

# 8. Run the interactive pipeline
python SALAMA/main.py
```

You will see the mode selection menu. Choose **option 2** (Text-to-Text) for the simplest first test — it requires no microphone or speakers.

---

## Running the Pipeline

Launch the interactive CLI:

```bash
python SALAMA/main.py
```

The `Weebo` class initializes all three models (STT, LLM, TTS) and presents a mode selection menu:

```
=============== CHAGUA HALI (CHOOSE A MODE) ===============

--- Mazungumzo Kamili (Full Conversation) ---
1. Sauti -> LLM -> Sauti (Speech-to-Speech)
2. Maandishi -> LLM -> Maandishi (Text-to-Text)

--- Mseto (Hybrid) ---
3. Sauti -> LLM -> Maandishi (Speech-to-LLM-to-Text)
4. Maandishi -> LLM -> Sauti (Text-to-LLM-to-Speech)

--- Zana za Moja kwa Moja (Direct Tools) ---
5. Sauti -> Maandishi (Transcription Only)
6. Maandishi -> Sauti (Synthesis Only)

7. Ondoka (Exit)
```

### Mode 1 — Speech-to-Speech

**Flow:** 🎙️ Record voice → STT transcribes → LLM generates response → TTS synthesizes → 🔊 Plays audio

**What it does:** Full voice conversation in Swahili. You speak, the system listens until it detects silence, transcribes your speech, generates an intelligent response, and speaks it back to you.

**Step-by-step:**

1. Select option `1` from the menu.
2. Speak into your microphone in Swahili.
3. Stop speaking — after 2 seconds of silence, recording stops automatically.
4. The system transcribes your speech and displays the text.
5. The LLM generates a response (streamed in real-time).
6. As the response streams, TTS converts each text chunk to audio and plays it.
7. You are returned to the menu to continue or exit.

**Expected output:**

```
Unazungumza... (sema kitu, kimya kitasimamisha)
[Recording stops after silence]
Umesema: Habari yako leo?
Jibu: Habari! Mimi ni msaidizi wako. Ninawezaje kukusaidia leo?
[Audio plays the response]
```

**Tips:**
- Speak clearly and at a normal pace.
- The silence threshold is 0.003 — very quiet environments work best.
- Audio is processed in chunks of up to 300 characters for smooth playback.
- Press `Ctrl+C` at any time for graceful shutdown.

---

### Mode 2 — Text-to-Text

**Flow:** ⌨️ Type text → LLM generates response → 📄 Prints text

**What it does:** Pure text chat with the LLM. No audio hardware required — ideal for testing LLM responses or environments without microphone/speakers.

**Step-by-step:**

1. Select option `2` from the menu.
2. Type your message in Swahili at the prompt and press Enter.
3. The LLM streams its response to the terminal.
4. You are returned to the menu.

**Expected output:**

```
Andika ujumbe wako: Eleza nini maana ya "uhuru"
Jibu: Uhuru ni hali ya kuwa huru, bila kufungwa au kudhibitiwa na mtu mwingine...
```

**Tips:**
- This is the best mode for testing the LLM connection.
- The system prompt instructs the LLM to respond in Swahili, concisely.
- Conversation history is maintained within the session.

---

### Mode 3 — Speech → LLM → Text

**Flow:** 🎙️ Record voice → STT transcribes → LLM generates response → 📄 Prints text

**What it does:** Speak your question and get a text response. Useful when you want voice input but don't need audio output (e.g., noisy environment, reading responses).

**Step-by-step:**

1. Select option `3` from the menu.
2. Speak into your microphone.
3. After silence detection, your speech is transcribed.
4. The LLM generates a text response displayed on screen.

**Expected output:**

```
Unazungumza...
Umesema: Je, hali ya hewa ikoje?
Jibu: Hali ya hewa leo ni nzuri, jua linawaka na joto ni wastani...
```

**Tips:**
- Requires a microphone but no speakers.
- Good for noisy output environments where you can't hear audio responses.

---

### Mode 4 — Text → LLM → Speech

**Flow:** ⌨️ Type text → LLM generates response → TTS synthesizes → 🔊 Plays audio

**What it does:** Type your question and hear the response spoken aloud. Useful for accessibility or when you prefer listening over reading.

**Step-by-step:**

1. Select option `4` from the menu.
2. Type your message and press Enter.
3. The LLM generates a response.
4. TTS synthesizes the response and plays it through your speakers.

**Expected output:**

```
Andika ujumbe wako: Niambie hadithi fupi
Jibu: Hapo zamani za kale, kulikuwa na simba mkubwa...
[Audio plays the response]
```

**Tips:**
- Requires speakers/headphones but no microphone.
- Text response is also printed to the terminal while audio plays.

---

### Mode 5 — Direct STT (Transcription Only)

**Flow:** 🎙️ Record voice → STT transcribes → 📄 Prints text

**What it does:** Pure speech-to-text transcription with no LLM processing. Records your voice, runs the Whisper STT model, and prints the transcribed text.

**Step-by-step:**

1. Select option `5` from the menu.
2. Speak into your microphone.
3. After silence detection, the transcription is displayed.

**Expected output:**

```
Unazungumza...
Maandishi: Habari za asubuhi, leo ni siku nzuri sana
```

**Tips:**
- Useful for testing your STT model accuracy.
- No Ollama or TTS model needed for this mode.
- Transcriptions shorter than 2 characters are discarded as noise.

---

### Mode 6 — Direct TTS (Synthesis Only)

**Flow:** ⌨️ Type text → TTS synthesizes → 🔊 Plays audio

**What it does:** Pure text-to-speech synthesis with no LLM. Type Swahili text and hear it spoken aloud.

**Step-by-step:**

1. Select option `6` from the menu.
2. Type the text you want spoken and press Enter.
3. The TTS model synthesizes audio and plays it.

**Expected output:**

```
Andika maandishi: Karibu sana Tanzania
[Audio plays "Karibu sana Tanzania"]
```

**Tips:**
- Useful for testing your TTS model quality.
- No Ollama or STT model needed for this mode.
- Long text is automatically split into chunks at word boundaries (max 300 characters per chunk).

---

## Training Models

SALAMA includes training pipelines for all three modules. Each follows a similar pattern: prepare data, then train.

### STT Training (Fine-tune Whisper for Swahili)

Fine-tunes the `openai/whisper-small` model on Mozilla Common Voice 17.0 (Swahili).

#### Step 1 — Data Preparation

```bash
cd SALAMA_STT
python src/data_prep.py --config configs/config.yaml
```

This will:
- Download the Common Voice 17.0 Swahili dataset from HuggingFace
- Resample audio to 16,000 Hz
- Filter out samples shorter than 1s or longer than 15s
- Remove entries with missing text
- Save processed data to `outputs/whisper-small-sw-cv17/data/`

#### Step 2 — Training

```bash
python src/train.py --config configs/config.yaml
```

This will:
- Load the processed dataset from disk
- Initialize the Whisper processor (tokenizer + feature extractor)
- Fine-tune with mixed precision (fp16) and gradient checkpointing
- Evaluate using Word Error Rate (WER) metric
- Save checkpoints to `outputs/whisper-small-sw-cv17/`

#### Step 3 — Evaluation

The training script automatically evaluates on the validation split after training. WER scores are logged at each `eval_steps` interval (default: 500 steps).

#### Key Config Options (`SALAMA_STT/configs/config.yaml`)

| Key | Default | Description |
|---|---|---|
| `model_name` | `openai/whisper-small` | Base model to fine-tune |
| `dataset_repo` | `mozilla-foundation/common_voice_17_0` | HuggingFace dataset |
| `dataset_lang` | `sw` | Language subset |
| `train_batch_size` | `8` | Batch size per GPU |
| `learning_rate` | `1.5e-5` | Learning rate |
| `num_train_epochs` | `5` | Number of training epochs |
| `fp16` | `true` | Enable mixed precision |
| `min_duration` / `max_duration` | `1.0` / `15.0` | Audio length filter (seconds) |
| `push_to_hub` | `false` | Upload to HuggingFace Hub |

---

### LLM Fine-tuning (LoRA on UlizaLlama3)

Fine-tunes `Jacaranda/UlizaLlama3` with LoRA (Low-Rank Adaptation) and 4-bit quantization on the Swahili Alpaca dataset.

#### Step 1 — Training

```bash
cd SALAMA_LLM
python src/train_uliza.py --config configs/uliza_config.yaml
```

This will:
- Download the `kadehi/alpaca-swahili` dataset
- Auto-create a 5% evaluation split (since `eval_split: null`)
- Load UlizaLlama3 with 4-bit quantization (`BitsAndBytesConfig`)
- Apply LoRA adapters to attention and MLP layers
- Format examples using chat templates (instruction → input → output)
- Train with causal language modeling (next-token prediction)
- Save LoRA adapters to `outputs/uliza-llama3-alpaca-swahili/`

#### Deploying the Fine-tuned LLM to Ollama

After training, you need to convert and register the model with Ollama:

1. Merge the LoRA adapters with the base model.
2. Convert to GGUF format using `llama.cpp`.
3. Create an Ollama Modelfile and register:

   ```bash
   ollama create my-uliza-model -f Modelfile
   ```

#### Key Config Options (`SALAMA_LLM/configs/uliza_config.yaml`)

| Key | Default | Description |
|---|---|---|
| `model_name` | `Jacaranda/UlizaLlama3` | Base LLM to fine-tune |
| `dataset_repo` | `kadehi/alpaca-swahili` | Training dataset |
| `use_4bit` | `true` | Enable 4-bit quantization |
| `bf16` | `true` | Use bfloat16 precision |
| `lora.r` | `16` | LoRA rank (higher = more capacity) |
| `lora.alpha` | `32` | LoRA scaling factor |
| `lora.dropout` | `0.05` | LoRA dropout |
| `train_batch_size` | `2` | Batch size per GPU |
| `learning_rate` | `2e-4` | Learning rate |
| `max_length` | `1024` | Max sequence length |
| `eval_ratio` | `0.05` | Auto eval split ratio |

---

### TTS Training (Fine-tune Facebook MMS TTS)

Fine-tunes the `facebook/mms-tts-swa` model on Mozilla Common Voice 17.0 (Swahili).

#### Step 1 — Data Preparation

```bash
cd SALAMA_TTS
python src/data_prep.py --config configs/config.yaml
```

This will:
- Download the Common Voice 17.0 Swahili dataset
- Resample audio to 16,000 Hz
- Filter samples to 1–12 seconds duration
- Truncate text to 200 characters maximum
- Save processed data to `outputs/mms-tts-sw-cv17/data/`

#### Step 2 — Training

```bash
python src/train.py --config configs/config.yaml
```

This will:
- Load the processed dataset
- Initialize the MMS TTS processor
- Fine-tune with mixed precision and gradient checkpointing
- Save checkpoints to `outputs/mms-tts-sw-cv17/`

#### Key Config Options (`SALAMA_TTS/configs/config.yaml`)

| Key | Default | Description |
|---|---|---|
| `model_name` | `facebook/mms-tts-swa` | Base TTS model |
| `dataset_repo` | `mozilla-foundation/common_voice_17_0` | HuggingFace dataset |
| `language` | `swa` | ISO 639-3 language code |
| `max_input_length` | `200` | Max text characters |
| `train_batch_size` | `2` | Batch size per GPU |
| `learning_rate` | `2e-4` | Learning rate |
| `max_duration` | `12.0` | Max audio duration (seconds) |
| `push_to_hub` | `false` | Upload to HuggingFace Hub |

---

### General Training Tips

- **HuggingFace token:** Set `HF_TOKEN` in your `.env` file if you need to access gated datasets or push models to the Hub.
- **Weights & Biases:** Set `WANDB_API_KEY` to enable experiment tracking. The default project name is `salama`.
- **Checkpoints:** All training scripts save checkpoints periodically. The `save_total_limit` config limits how many are kept to save disk space.
- **Resume training:** HuggingFace Trainer supports resuming from a checkpoint directory automatically if one exists in `output_dir`.

---

## Using Custom Models

You can replace any of the three models with your own. Here's how:

### Custom STT Model

The pipeline loads the STT model from a local directory using HuggingFace `AutoProcessor` and `AutoModelForSpeechSeq2Seq`.

**To use your own STT model:**

1. Place your fine-tuned Whisper-compatible model in a directory (e.g., `models/my-stt-model/`).
2. Edit `SALAMA/main.py` and change the model path in the `_init_models()` method:

   ```python
   # Change this:
   stt_model_path = "models/SALAMA_B3"
   # To this:
   stt_model_path = "models/my-stt-model"
   ```

3. Ensure the directory contains the standard HuggingFace model files (`config.json`, `model.safetensors` or `pytorch_model.bin`, `preprocessor_config.json`, etc.).

### Custom LLM (Ollama Model)

The pipeline calls Ollama with a model name string. Any model served by Ollama can be used.

**To use your own LLM:**

1. Register your model with Ollama:

   ```bash
   # From a GGUF file
   ollama create my-model -f Modelfile

   # Or pull a pre-built model
   ollama pull llama3:8b
   ```

2. Edit `SALAMA/main.py` and change the model name in the `_get_llm_response_stream()` method:

   ```python
   # Change this:
   chat(model='ulizallama:latest', messages=self.messages, stream=True)
   # To this:
   chat(model='my-model:latest', messages=self.messages, stream=True)
   ```

3. Alternatively, set the `OLLAMA_MODEL` environment variable in your `.env` file (if the code reads from it).

### Custom TTS Model (ONNX)

The pipeline loads a TTS model from an ONNX file and uses the `facebook/mms-tts-swh` tokenizer.

**To use your own TTS model:**

1. Export your TTS model to ONNX format.
2. Place the `.onnx` file in the project root (or any accessible path).
3. Edit `SALAMA/main.py` and change the ONNX path in the `_init_models()` method:

   ```python
   # Change this:
   self.tts_session = onnxruntime.InferenceSession("swahili_tts.onnx", ...)
   # To this:
   self.tts_session = onnxruntime.InferenceSession("my-tts-model.onnx", ...)
   ```

4. If your model uses a different tokenizer, also update:

   ```python
   self.tts_tokenizer = AutoTokenizer.from_pretrained("your-tokenizer-name")
   ```

5. Ensure the sample rate matches (default: 16,000 Hz). If different, update `TTS_SAMPLE_RATE` in the `Weebo` class.

---

## Troubleshooting

### CUDA / GPU Not Detected

**Symptom:** The system falls back to CPU, training is very slow.

**Solutions:**

```bash
# Check if PyTorch sees your GPU
python -c "import torch; print(torch.cuda.is_available())"

# Check CUDA version
nvidia-smi

# Ensure you installed the CUDA-enabled PyTorch
pip install torch==2.5.1+cu121 -f https://download.pytorch.org/whl/cu121
```

- Make sure your NVIDIA drivers are up to date.
- Set `CUDA_VISIBLE_DEVICES=0` in your `.env` file to select a specific GPU.
- The pipeline will work on CPU but will be significantly slower.

### Ollama Not Running / Connection Refused

**Symptom:** Error connecting to `http://localhost:11434`, or LLM modes hang.

**Solutions:**

```bash
# Start the Ollama server
ollama serve

# Check if it's running
curl http://localhost:11434/api/tags

# If using a non-default host, set in .env:
# OLLAMA_HOST=http://localhost:11434
```

- Ollama must be running in a separate terminal or as a system service.
- Verify the model is pulled: `ollama list` should show `ulizallama:latest`.

### Missing Model Files

**Symptom:** `FileNotFoundError` or model loading failure on startup.

**Solutions:**

- **STT model:** Ensure `models/SALAMA_B3/` exists and contains HuggingFace model files. The model loads with `local_files_only=True`, so it will not auto-download.
- **TTS model:** Ensure `swahili_tts.onnx` exists in the project root directory.
- **Voice embeddings:** Ensure `voices.json` exists in the `SALAMA/` directory.
- **LLM model:** Run `ollama pull ulizallama:latest` to download the model.

### espeak-ng Not Found

**Symptom:** `FileNotFoundError: espeak-ng` or phonemizer errors during TTS.

**Solutions:**

```bash
# Install espeak-ng
sudo apt install espeak-ng      # Debian/Ubuntu
sudo dnf install espeak-ng      # Fedora
brew install espeak-ng           # macOS

# Verify installation
espeak-ng --version
```

### Audio Device Issues

**Symptom:** `sounddevice.PortAudioError`, no sound, or no microphone input.

**No microphone detected:**

```bash
# List audio devices
python -c "import sounddevice as sd; print(sd.query_devices())"

# Check if a recording device is available
arecord -l
```

- Ensure your microphone is connected and not muted.
- On Linux, check PulseAudio/PipeWire settings.
- Modes 1, 3, and 5 require a microphone.

**No audio output:**

```bash
# Test speakers
python -c "import sounddevice as sd; import numpy as np; sd.play(np.sin(np.linspace(0, 440*2*np.pi, 16000)), 16000); sd.wait()"
```

- Ensure speakers/headphones are connected and volume is up.
- Modes 1, 4, and 6 require audio output.

### Out of Memory During Training

**Symptom:** `CUDA out of memory` or system OOM killer terminates the process.

**Solutions:**

- **Reduce batch size:** Lower `train_batch_size` in the config YAML (try `1` or `2`).
- **Increase gradient accumulation:** Raise `gradient_accumulation_steps` to maintain effective batch size.
- **Enable gradient checkpointing:** Set `gradient_checkpointing: true` (trades compute for memory).
- **Use 4-bit quantization:** For LLM training, ensure `use_4bit: true`.
- **Reduce sequence length:** Lower `max_length` for LLM or `max_duration` for audio models.
- **Free GPU memory:** Close other GPU-consuming applications.

```bash
# Monitor GPU memory usage
watch nvidia-smi
```

---

## Environment Variables

SALAMA uses environment variables for configuration. Copy the example file to get started:

```bash
cp .env.example .env
```

### Reference

| Variable | Default | Description |
|---|---|---|
| **Ollama / LLM** | | |
| `OLLAMA_MODEL` | `ulizallama:latest` | Ollama model name/tag |
| `OLLAMA_HOST` | `http://localhost:11434` | Ollama server endpoint |
| **Model Paths** | | |
| `STT_MODEL_PATH` | `models/SALAMA_B3` | Path to the STT model directory |
| `TTS_ONNX_MODEL_PATH` | `swahili_tts.onnx` | Path to the TTS ONNX model file |
| `TTS_VOICE_EMBEDDINGS_PATH` | `voices.json` | Path to voice embeddings JSON |
| **Audio Settings** | | |
| `AUDIO_SAMPLE_RATE` | `16000` | Recording/playback sample rate in Hz |
| `SILENCE_THRESHOLD` | `0.01` | Volume threshold for silence detection (lower = more sensitive) |
| `SILENCE_DURATION` | `2` | Seconds of silence before recording stops |
| **Training** | | |
| `HF_TOKEN` | _(empty)_ | HuggingFace access token for gated datasets/Hub uploads |
| `WANDB_API_KEY` | _(empty)_ | Weights & Biases API key for experiment tracking |
| `WANDB_PROJECT` | `salama` | W&B project name |
| **Hardware** | | |
| `CUDA_VISIBLE_DEVICES` | `0` | GPU device index (`0` = first GPU) |

### Example `.env` File

```bash
# LLM
OLLAMA_MODEL=ulizallama:latest
OLLAMA_HOST=http://localhost:11434

# Models
STT_MODEL_PATH=models/SALAMA_B3
TTS_ONNX_MODEL_PATH=swahili_tts.onnx

# Audio
SILENCE_THRESHOLD=0.01
SILENCE_DURATION=2

# Training (optional)
HF_TOKEN=hf_xxxxxxxxxxxxxxxxxxxx
WANDB_API_KEY=xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx

# GPU
CUDA_VISIBLE_DEVICES=0
```

---

_For more details, see the module-specific READMEs in `SALAMA_STT/`, `SALAMA_LLM/`, and `SALAMA_TTS/`._
