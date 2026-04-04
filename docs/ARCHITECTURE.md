# SALAMA Architecture

> **S**peech **A**nd **L**anguage **A**I for **M**ultilingual **A**ccess — A Speech-to-Speech AI Framework for Swahili

## 1. Overview

SALAMA is a modular Speech-to-Speech AI framework that chains three core AI components — **Speech-to-Text (STT)**, **Large Language Model (LLM)**, and **Text-to-Speech (TTS)** — into an end-to-end conversational pipeline for Swahili. The system captures audio from the microphone, transcribes it, generates an intelligent response, synthesizes speech, and plays it back — all with sentence-level streaming for low-latency interaction.

The framework is organized into four top-level modules:

| Module | Role | Model |
|---|---|---|
| `SALAMA/` | Main pipeline orchestrator | — |
| `SALAMA_STT/` | Fine-tuning Whisper for Swahili STT | OpenAI Whisper Small |
| `SALAMA_LLM/` | LoRA fine-tuning UlizaLlama for Swahili | Jacaranda/UlizaLlama3 (7B) |
| `SALAMA_TTS/` | Fine-tuning MMS-TTS for Swahili synthesis | Facebook MMS-TTS-SWA (VITS) |

Each training module (STT, LLM, TTS) can be used independently to produce fine-tuned models. The main `SALAMA/` module loads the trained artifacts and serves them through an interactive multi-mode interface.

---

## 2. System Architecture

### High-Level Pipeline

```mermaid
flowchart LR
    A[🎤 Microphone] --> B[Audio Recording<br/>16kHz mono float32]
    B --> C[STT<br/>Whisper Small]
    C --> D[Text<br/>Swahili transcript]
    D --> E[LLM<br/>UlizaLlama via Ollama]
    E --> F[Response Text<br/>streamed sentence-by-sentence]
    F --> G[TTS<br/>VITS ONNX]
    G --> H[Audio Waveform<br/>16kHz int16]
    H --> I[🔊 Speaker]
```

### Data Transformations

```
┌─────────────────────────────────────────────────────────────────────────┐
│                        Speech-to-Speech Pipeline                        │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                         │
│  Microphone ──► Raw Audio (float32, 16kHz, mono)                       │
│       │                                                                 │
│       ▼                                                                 │
│  Silence Detection ──► Segments by SILENCE_THRESHOLD (0.003)           │
│       │                        and SILENCE_DURATION (2s)               │
│       ▼                                                                 │
│  WhisperProcessor ──► Log-Mel Spectrogram Features                     │
│       │                                                                 │
│       ▼                                                                 │
│  WhisperForConditionalGeneration ──► Token IDs                         │
│       │                                                                 │
│       ▼                                                                 │
│  Processor.batch_decode ──► Swahili Text                               │
│       │                                                                 │
│       ▼                                                                 │
│  Llama Chat Template ──► System prompt + user message                  │
│       │                     (SYSTEM_PROMPT in Swahili)                 │
│       ▼                                                                 │
│  Ollama Streaming API ──► Response tokens (streamed)                   │
│       │                                                                 │
│       ▼                                                                 │
│  Sentence Chunking ──► Text chunks (≤300 chars, split at sentences)    │
│       │                                                                 │
│       ▼                                                                 │
│  MMS-TTS Tokenizer ──► Phoneme token IDs                               │
│       │                                                                 │
│       ▼                                                                 │
│  ONNX Runtime (VITS) ──► Audio waveform (float32 → int16, 16kHz)      │
│       │                                                                 │
│       ▼                                                                 │
│  sounddevice ──► Speaker output (threaded playback)                    │
│                                                                         │
└─────────────────────────────────────────────────────────────────────────┘
```

### Component Interaction

```mermaid
flowchart TB
    subgraph SALAMA_Main["SALAMA/ — Runtime Pipeline"]
        W[Weebo Class]
        W --> REC[Audio Recording<br/>sounddevice]
        W --> STT_INF[STT Inference<br/>Whisper from models/SALAMA_B3]
        W --> LLM_INF[LLM Inference<br/>Ollama ulizallama:latest]
        W --> TTS_INF[TTS Inference<br/>ONNX swahili_tts.onnx]
        W --> PLAY[Audio Playback<br/>sounddevice threaded]
    end

    subgraph Training["Training Modules"]
        STT_T[SALAMA_STT/<br/>Whisper Fine-tuning]
        LLM_T[SALAMA_LLM/<br/>UlizaLlama LoRA]
        TTS_T[SALAMA_TTS/<br/>MMS-TTS Fine-tuning]
    end

    subgraph External["External Services"]
        OL[Ollama Server]
        HF[HuggingFace Hub]
        CV[Mozilla Common Voice 17]
        ALP[kadehi/alpaca-swahili]
    end

    STT_T -->|trained model| STT_INF
    LLM_T -->|LoRA adapter → Ollama| LLM_INF
    TTS_T -->|ONNX export| TTS_INF
    OL ---|chat API| LLM_INF
    HF ---|base models| Training
    CV ---|audio data| STT_T
    CV ---|audio data| TTS_T
    ALP ---|instruction data| LLM_T
```

---

## 3. Module Details

### 3.1 Main Pipeline — `SALAMA/main.py`

**Purpose:** Orchestrates the full inference pipeline — recording, transcription, LLM interaction, synthesis, and playback.

**Key Class: `Weebo`**

| Method | Description |
|---|---|
| `__init__()` | Loads STT model, TTS ONNX session, TTS tokenizer, voice embeddings, detects CUDA |
| `_record_single_utterance()` | Records from mic with silence detection (threshold `0.003`, timeout `2s`) |
| `_transcribe_audio_segment(audio)` | Runs Whisper inference with `torch.autocast` for fp16 on CUDA |
| `_get_llm_response_stream(play_audio)` | Streams Ollama response sentence-by-sentence; calls TTS on each chunk |
| `generate_audio(text)` | ONNX TTS inference — tokenizes text, runs VITS model, returns int16 waveform |
| `play_audio(audio_data)` | Threaded `sounddevice` playback at 16kHz |
| `_split_long_chunk(text)` | Splits text at word boundaries when exceeding `CHUNK_SIZE` (300 chars) |

**Six Operating Modes:**

| Mode | Method | Path |
|---|---|---|
| Speech → Speech | `run_speech_to_speech()` | Mic → STT → LLM → TTS → Speaker |
| Text → Text | `run_text_to_text()` | Keyboard → LLM → Console |
| Speech → LLM → Text | `run_speech_to_llm_to_text()` | Mic → STT → LLM → Console |
| Text → LLM → Speech | `run_text_to_llm_to_speech()` | Keyboard → LLM → TTS → Speaker |
| Direct STT | `run_speech_to_text_direct()` | Mic → STT → Console |
| Direct TTS | `run_text_to_speech_direct()` | Keyboard → TTS → Speaker |

**Constants:**

```python
STT_SAMPLE_RATE = 16000
TTS_SAMPLE_RATE = 16000
SILENCE_THRESHOLD = 0.003
SILENCE_DURATION = 2        # seconds
CHUNK_SIZE = 300            # max chars per TTS chunk
SYSTEM_PROMPT = "Wewe ni msaidizi mwenye akili, jibu swali lililoulizwa kwa UFUPI na kwa usahihi. Hakuna jibu refu."
```

**Model Loading:**
- **STT:** `AutoModelForSpeechSeq2Seq` + `AutoProcessor` from local `models/SALAMA_B3`
- **TTS:** `onnxruntime.InferenceSession("swahili_tts.onnx")` + `AutoTokenizer("facebook/mms-tts-swh")`
- **TTS voices:** `voices.json` (speaker embeddings, ~51 MB)
- **LLM:** Ollama HTTP API → model `ulizallama:latest`

**Input/Output:**
- Input: Raw microphone audio (16kHz, mono, float32) or keyboard text
- Output: Speaker audio (16kHz, int16) or console text

---

### 3.2 STT Module — `SALAMA_STT/`

**Purpose:** Fine-tune OpenAI Whisper Small on Swahili speech data from Mozilla Common Voice 17.

**Files:**

| File | Description |
|---|---|
| `src/data_prep.py` | Downloads and filters Common Voice 17 (Swahili) |
| `src/train.py` | Fine-tunes Whisper with HuggingFace `Seq2SeqTrainer` |
| `src/utils.py` | Config loading, logging, seed, directory helpers |
| `configs/config.yaml` | Training hyperparameters and dataset settings |

**Key Functions:**

`data_prep.py`:
- `load_common_voice()` — Loads `mozilla-foundation/common_voice_17_0` with `language="sw"`
- `filter_and_cast()` — Filters audio to 1.0–15.0s duration, casts to 16kHz, removes empty text
- `main()` — Full pipeline: load → filter → save to disk

`train.py`:
- `prepare_processor()` — Initializes `WhisperProcessor` with `language="swahili"`, `task="transcribe"`
- `prepare_model()` — Loads `WhisperForConditionalGeneration`, enables gradient checkpointing
- `preprocess_datasets()` — Extracts log-mel spectrogram features, tokenizes labels
- `compute_metrics()` — Computes WER (Word Error Rate) via `evaluate` + `jiwer`
- `main()` — Trains with `Seq2SeqTrainer`

**Model Specs:**
- Base model: `openai/whisper-small` (244M params)
- Task: `transcribe`
- Language: `swahili`
- Dataset: `mozilla-foundation/common_voice_17_0` (sw)
- Evaluation metric: WER

**Configuration (`configs/config.yaml`):**

```yaml
model_name: openai/whisper-small
dataset: mozilla-foundation/common_voice_17_0
language: sw
min_duration: 1.0
max_duration: 15.0
sample_rate: 16000
learning_rate: 1.5e-5
train_batch_size: 8
eval_batch_size: 8
gradient_accumulation_steps: 2
num_train_epochs: 5
warmup_steps: 500
generation_max_length: 128
fp16: true
gradient_checkpointing: true
```

---

### 3.3 LLM Module — `SALAMA_LLM/`

**Purpose:** LoRA fine-tune UlizaLlama3 (7B) on Swahili instruction data using 4-bit quantization.

**Files:**

| File | Description |
|---|---|
| `src/train_uliza.py` | Dataset loading, LoRA setup, quantization, training |
| `src/utils.py` | Config loading, logging, seed, directory helpers |
| `configs/uliza_config.yaml` | Training hyperparameters, LoRA config, quantization settings |

**Key Functions:**

`train_uliza.py`:
- `load_splits()` — Loads `kadehi/alpaca-swahili` (Alpaca instruction format); 5% eval holdout
- `prepare_tokenizer()` — Loads tokenizer from `Jacaranda/UlizaLlama3` (`use_fast=False`)
- `prepare_model()` — Loads model with 4-bit quantization (bitsandbytes) and applies LoRA via PEFT
- `format_examples()` — Applies Llama chat template with system/user/assistant roles
- `main()` — Trains with HuggingFace `Trainer` and cosine LR scheduler

**Model Specs:**
- Base model: `Jacaranda/UlizaLlama3` (7B params)
- Dataset: `kadehi/alpaca-swahili` (Alpaca format: instruction, input, output)
- Fine-tuning: LoRA (PEFT)
- Quantization: 4-bit NF4 with double quantization (bitsandbytes)

**LoRA Configuration:**

```yaml
lora:
  r: 16
  alpha: 32
  dropout: 0.05
  target_modules:
    - q_proj
    - k_proj
    - v_proj
    - o_proj
    - gate_proj
    - up_proj
    - down_proj
```

**Quantization Configuration:**

```yaml
use_4bit: true
bnb_4bit_use_double_quant: true
bnb_4bit_quant_type: nf4
dtype: bfloat16
```

**Training Configuration (`configs/uliza_config.yaml`):**

```yaml
model_name: Jacaranda/UlizaLlama3
dataset_repo: kadehi/alpaca-swahili
learning_rate: 2e-4
train_batch_size: 2
eval_batch_size: 2
gradient_accumulation_steps: 8
num_train_epochs: 3
max_length: 1024
warmup_steps: 100
bf16: true
lr_scheduler_type: cosine
eval_ratio: 0.05
```

---

### 3.4 TTS Module — `SALAMA_TTS/`

**Purpose:** Fine-tune Facebook MMS-TTS (VITS-based) for Swahili speech synthesis.

**Files:**

| File | Description |
|---|---|
| `src/data_prep.py` | Downloads and filters Common Voice 17 (Swahili) for TTS |
| `src/train.py` | Fine-tunes MMS-TTS with HuggingFace `Seq2SeqTrainer` |
| `src/utils.py` | Config loading, logging, seed, directory helpers |
| `configs/config.yaml` | Training hyperparameters and dataset settings |

**Key Functions:**

`data_prep.py`:
- `load_common_voice()` — Loads `mozilla-foundation/common_voice_17_0` with `language="sw"`
- `filter_and_cast()` — Filters audio to 1.0–12.0s duration (stricter than STT)
- `truncate_text()` — Truncates transcriptions to 200 characters max
- `main()` — Full pipeline: load → filter → truncate → save

`train.py`:
- `prepare_processor()` — Initializes processor from `facebook/mms-tts-swa`
- `prepare_model()` — Loads `MmsTtsForConditionalGeneration`
- `preprocess_datasets()` — Tokenizes text inputs, quantizes audio targets
- `data_collator()` — Custom collator using `processor.pad()`
- `main()` — Trains with `Seq2SeqTrainer`

**Model Specs:**
- Base model: `facebook/mms-tts-swa` (VITS architecture)
- Language: Swahili (ISO 639-3: `swa`)
- Dataset: `mozilla-foundation/common_voice_17_0` (sw)
- Inference format: ONNX (`swahili_tts.onnx`)

**Configuration (`configs/config.yaml`):**

```yaml
model_name: facebook/mms-tts-swa
language: swa
max_input_length: 200
min_duration: 1.0
max_duration: 12.0
learning_rate: 2e-4
train_batch_size: 2
eval_batch_size: 2
gradient_accumulation_steps: 4
num_train_epochs: 5
warmup_steps: 500
fp16: true
```

---

## 4. Data Flow

### Speech-to-Speech Interaction (Step by Step)

```mermaid
sequenceDiagram
    participant User
    participant Mic as Microphone
    participant STT as Whisper STT
    participant LLM as Ollama (UlizaLlama)
    participant TTS as VITS TTS (ONNX)
    participant Speaker

    User->>Mic: Speaks in Swahili
    Mic->>STT: float32 audio (16kHz mono)
    Note over Mic: Silence detection:<br/>threshold=0.003, timeout=2s

    STT->>STT: Log-mel spectrogram extraction
    STT->>STT: Autoregressive decoding
    STT->>LLM: Swahili text transcript

    LLM->>LLM: Apply chat template<br/>(system + user message)
    LLM-->>TTS: Stream response<br/>sentence by sentence

    loop For each sentence chunk
        TTS->>TTS: Tokenize → phoneme IDs
        TTS->>TTS: ONNX VITS inference
        TTS->>Speaker: int16 audio (16kHz)
        Note over Speaker: Threaded playback<br/>(non-blocking)
    end

    Speaker->>User: Hears Swahili response
```

### Detailed Steps

1. **Audio Capture** — `sounddevice` records at 16kHz, mono, float32. A background callback accumulates frames into a buffer. Silence detection monitors amplitude against `SILENCE_THRESHOLD` (0.003); recording stops after `SILENCE_DURATION` (2s) of silence.

2. **STT Transcription** — The raw audio numpy array is passed to `WhisperProcessor` which extracts log-mel spectrogram features. The `WhisperForConditionalGeneration` model runs autoregressive decoding (with `torch.autocast` for fp16 on CUDA). The processor decodes token IDs back to Swahili text, skipping special tokens.

3. **LLM Prompt Construction** — The transcript is wrapped in a Llama chat template with a Swahili system prompt instructing concise, accurate responses. The conversation history is maintained for context.

4. **LLM Streaming** — The prompt is sent to the local Ollama server via the streaming chat API. Tokens arrive incrementally. The `_get_llm_response_stream` method accumulates tokens and flushes to TTS at sentence boundaries (`.`, `!`, `?`, `\n`) or when the buffer exceeds `CHUNK_SIZE` (300 chars).

5. **TTS Synthesis** — Each text chunk is tokenized by the MMS-TTS tokenizer into phoneme IDs. These are fed into the ONNX VITS model along with speaker embeddings from `voices.json`. The model outputs a float32 waveform, which is converted to int16.

6. **Audio Playback** — Each synthesized chunk is played immediately via `sounddevice` in a separate thread, allowing TTS to continue synthesizing the next chunk concurrently.

---

## 5. Configuration System

Each training module uses a YAML configuration file loaded by a shared `load_config()` utility. Configs control dataset selection, model choice, training hyperparameters, and data filtering.

### Configuration Files

| Module | Config Path | Key Settings |
|---|---|---|
| STT | `SALAMA_STT/configs/config.yaml` | Model, dataset, duration filter, LR, batch size, epochs |
| LLM | `SALAMA_LLM/configs/uliza_config.yaml` | Model, dataset, LoRA params, quantization, max length |
| TTS | `SALAMA_TTS/configs/config.yaml` | Model, dataset, duration filter, text length, LR |

### Shared Utilities (`src/utils.py` in each module)

Each module contains a `utils.py` with identical structure:

```python
load_config(path)    # Loads YAML config into a dict
setup_logging()      # Configures module-specific logger
set_seed(seed)       # Sets random seed (default: 42) for reproducibility
ensure_dir(path)     # Creates output directories
```

Logger names per module: `"whisper-sw"` (STT), `"uliza"` (LLM), `"mms-tts"` (TTS).

### Config Hierarchy

The main pipeline (`SALAMA/main.py`) does **not** use a YAML config — model paths and constants are defined directly in the source code. Only the training modules use YAML configs.

---

## 6. Model Requirements

| Component | Model | Source | Parameters | Format | Storage Location |
|---|---|---|---|---|---|
| STT (base) | `openai/whisper-small` | HuggingFace | 244M | PyTorch | Downloaded at training time |
| STT (fine-tuned) | SALAMA_B3 | Local | 244M | HF Transformers | `models/SALAMA_B3/` |
| LLM (base) | `Jacaranda/UlizaLlama3` | HuggingFace | 7B | PyTorch + LoRA | Downloaded at training time |
| LLM (inference) | `ulizallama:latest` | Ollama | 7B | GGUF (Ollama) | Ollama model store |
| TTS (base) | `facebook/mms-tts-swa` | HuggingFace | VITS | PyTorch | Downloaded at training time |
| TTS (inference) | `swahili_tts.onnx` | Local | VITS | ONNX | `SALAMA/swahili_tts.onnx` |
| TTS (voices) | `voices.json` | Local | — | JSON (~51 MB) | `SALAMA/voices.json` |

### External Service Requirements

| Service | Purpose | Configuration |
|---|---|---|
| **Ollama** | LLM inference server | Must be running locally with `ulizallama:latest` model pulled |
| **CUDA** (optional) | GPU acceleration for STT | Auto-detected; falls back to CPU |

---

## 7. Concurrency & Streaming

SALAMA uses a **streaming sentence-chunking** architecture to minimize perceived latency in Speech-to-Speech mode:

```mermaid
gantt
    title Streaming Pipeline Timeline
    dateFormat X
    axisFormat %s

    section LLM
    Token generation (streamed) : 0, 12

    section Sentence Detection
    Accumulate tokens : 0, 4
    Flush sentence 1 : milestone, 4, 0
    Accumulate tokens : 4, 8
    Flush sentence 2 : milestone, 8, 0
    Accumulate tokens : 8, 12
    Flush sentence 3 : milestone, 12, 0

    section TTS
    Synthesize sentence 1 : 4, 6
    Synthesize sentence 2 : 8, 10
    Synthesize sentence 3 : 12, 14

    section Playback
    Play sentence 1 : 6, 8
    Play sentence 2 : 10, 12
    Play sentence 3 : 14, 16
```

### How It Works

1. **LLM Streaming** — Ollama streams response tokens one at a time via its chat API. The `_get_llm_response_stream()` method buffers these tokens.

2. **Sentence Detection** — As tokens arrive, the method checks for sentence-ending punctuation (`.`, `!`, `?`, newline). When a sentence boundary is found, the accumulated text is flushed as a chunk.

3. **Chunk Size Limiting** — If the buffer exceeds `CHUNK_SIZE` (300 characters) without a sentence boundary, `_split_long_chunk()` splits at the nearest word boundary.

4. **Concurrent TTS** — Each chunk is immediately passed to `generate_audio()`, which runs ONNX inference synchronously. The resulting audio is then played back.

5. **Threaded Playback** — `play_audio()` uses `sounddevice` in a separate thread, so TTS synthesis for the next chunk can begin while the previous chunk is still playing.

This means the user hears the first sentence of the response **before** the LLM has finished generating the full response.

---

## 8. Directory Structure

```
SALAMA/
├── README.md                          # Project overview and usage
├── requirements.txt                   # Consolidated Python dependencies
├── docs/
│   ├── ARCHITECTURE.md                # This document
│   └── USAGE.md                       # Usage guide
│
├── SALAMA/                            # Main runtime pipeline
│   ├── main.py                        # Weebo class — 6-mode orchestrator
│   ├── requirements.txt               # Runtime-specific dependencies
│   ├── swahili_tts.onnx               # Pre-exported TTS model (ONNX)
│   └── voices.json                    # Speaker embeddings (~51 MB)
│
├── SALAMA_STT/                        # Speech-to-Text training module
│   ├── configs/
│   │   └── config.yaml                # STT hyperparameters
│   └── src/
│       ├── data_prep.py               # Common Voice 17 download & filtering
│       ├── train.py                   # Whisper fine-tuning script
│       └── utils.py                   # Config loader, logging, seed
│
├── SALAMA_LLM/                        # LLM training module
│   ├── configs/
│   │   └── uliza_config.yaml          # LLM + LoRA hyperparameters
│   └── src/
│       ├── train_uliza.py             # LoRA fine-tuning with 4-bit quant
│       └── utils.py                   # Config loader, logging, seed
│
└── SALAMA_TTS/                        # Text-to-Speech training module
    ├── configs/
    │   └── config.yaml                # TTS hyperparameters
    └── src/
        ├── data_prep.py               # Common Voice 17 download & filtering
        ├── train.py                   # MMS-TTS fine-tuning script
        └── utils.py                   # Config loader, logging, seed
```

---

## 9. Extending SALAMA

### Adding a New Language

1. **STT** — Update `configs/config.yaml`: change `language` to the target language code, point `dataset` to a Common Voice split with that language (or another speech corpus). Retrain Whisper.

2. **LLM** — Find or create an instruction-tuning dataset in the target language (Alpaca format). Update `uliza_config.yaml` with the new `dataset_repo`. Choose an appropriate base LLM that supports the language. Retrain with LoRA.

3. **TTS** — Change the `model_name` in `configs/config.yaml` to the appropriate MMS-TTS variant for the target language (e.g., `facebook/mms-tts-fra` for French). Retrain and re-export to ONNX.

4. **Main Pipeline** — Update `SYSTEM_PROMPT` in `main.py` to the target language. Update the STT model path and TTS ONNX file. If using a different LLM, update the Ollama model name.

### Swapping Models

| Component | How to Swap |
|---|---|
| STT | Change `model_name` in STT config; retrain. Update `models/SALAMA_B3` path in `main.py`. |
| LLM | Fine-tune a different base model; export to Ollama. Update model name in `main.py`. |
| TTS | Change `model_name` in TTS config; retrain and export to ONNX. Replace `swahili_tts.onnx`. |

### Adding New Modes

The `Weebo` class methods follow a composable pattern. Each mode combines a subset of: `_record_single_utterance()`, `_transcribe_audio_segment()`, `_get_llm_response_stream()`, `generate_audio()`, `play_audio()`. New modes can be created by composing these primitives differently — for example, a batch file processing mode or a WebSocket-based API mode.

### Adding New Modalities

- **Vision** — Add an image encoder module. Pipe encoded image features into the LLM prompt alongside or instead of STT output.
- **Translation** — Add a post-LLM translation step before TTS, or use a multilingual LLM to respond in a different language than the input.
- **Web API** — Wrap the `Weebo` class in a FastAPI/Flask server. Replace `sounddevice` I/O with WebSocket audio streaming.
