
![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-orange)
![HuggingFace](https://img.shields.io/badge/HuggingFace-Transformers-yellow)
![License](https://img.shields.io/badge/License-MIT-green)

# **SALAMA: Scalable African LAnguage Multimodal (Voice & Text) AI Framework**

## **Overview**
**SALAMA** is a scalable, modular, and open-source **Speech-to-Speech (STS) AI framework** built to empower African languages in voice-driven applications. Starting with a Swahili proof-of-concept, SALAMA enables seamless end-to-end voice interaction by converting speech → text → intelligent response → speech.

The goal is simple: **bridge the African linguistic digital divide** by providing high-quality, culturally aligned speech and language intelligence systems.

### **Core Pipeline**
1. **Speech-to-Text (STT)** – Robust transcription for African languages, optimized for noisy and low-resource environments.  
2. **Language Understanding (LLM)** – Context-aware reasoning, response generation, and natural language understanding.  
3. **Text-to-Speech (TTS)** – Natural, expressive, and culturally relevant voice synthesis.

Built with extensibility in mind, SALAMA allows easy addition of new African languages and future multimodal capabilities.

---

## **Key Features**
- **🔧 Modular Architecture** – STT, LLM, and TTS can be swapped, upgraded, or fine-tuned independently.  
- **🌍 Built for Low-Resource Languages** – Swahili models fine-tuned for African speech patterns and dialectal variations.  
- **🖼️ Multimodal-Ready** – Framework designed to support additional modalities such as vision in future iterations.  
- **⚡ End-to-End Real-Time Pipeline** – Optimized for low-latency voice interaction.  
- **🧩 Extensible & Community-Friendly** – Simple configuration flow for integrating new languages or tasks.

---

## **System Architecture**
```
Speech Input → STT Module → LLM Module → TTS Module → Speech Output
```

- **STT:** Whisper Small, fine-tuned for Swahili speech.  
- **LLM:** UlizaLlama 7B, Gemma, or LLaMA 3.2 with Swahili instruction tuning.  
- **TTS:** Facebook MMS Swahili TTS (VITS-based) for natural voice synthesis.

---

## **Evaluation Summary**
- **STT:** Significant WER improvements over baseline Whisper on real-world Swahili speech.  
- **LLM:** Strong performance in Swahili NER, Q&A, translation, and sentiment tasks.  
- **TTS:** Mean Opinion Score (MOS) competitive with human-like speech in low-resource settings.  
- **End-to-End:** Low latency and stable throughput suitable for conversational agents.

---

## **Prerequisites**
- **Python 3.9+**
- **Ollama** – must be installed and running for LLM inference (`ollama serve`)
- **CUDA-capable GPU** – recommended for STT and TTS model inference
- **espeak-ng** – required for TTS phonemization (`sudo apt install espeak-ng`)

---

## **Installation**

### **1. Clone the repository**
```bash
git clone https://github.com/Ai4Innov/SALAMA.git
cd SALAMA
```

### **2. Create a virtual environment**
```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
```

### **3. Install dependencies**
```bash
pip install -r requirements.txt
```

---

## **Usage**

### **Run the Interactive CLI**
```bash
python SALAMA/main.py
```

SALAMA starts an interactive CLI (the **Weebo** assistant) that prompts you to select a processing mode:

### **Available Modes**
| Mode | Name | Description |
|------|------|-------------|
| 1 | Speech-to-Speech | Voice → LLM → Voice |
| 2 | Text-to-Text | Text → LLM → Text |
| 3 | Speech → LLM → Text | Voice input, text response |
| 4 | Text → LLM → Speech | Text input, voice response |
| 5 | Direct Speech-to-Text | Transcription only (no LLM) |
| 6 | Direct Text-to-Speech | Synthesis only (no LLM) |

---

## **Project Structure**
```
SALAMA/
├── README.md            # Project documentation
├── requirements.txt     # Consolidated dependencies
├── SALAMA/              # Main pipeline & integration
│   ├── main.py          # Interactive CLI (Weebo class)
│   ├── requirements.txt
│   ├── voices.json      # Pre-computed voice embeddings
│   └── configs/
├── SALAMA_STT/          # Speech-to-Text module
│   ├── src/             # data_prep.py, train.py, utils.py
│   ├── configs/         # config.yaml
│   └── requirements.txt
├── SALAMA_LLM/          # Language Model module
│   ├── src/             # train_uliza.py, utils.py
│   ├── configs/         # uliza_config.yaml
│   └── requirements.txt
└── SALAMA_TTS/          # Text-to-Speech module
    ├── src/             # data_prep.py, train.py, utils.py
    ├── configs/         # config.yaml
    └── requirements.txt
```

---

## **Models**

SALAMA uses three AI models. Base models are available on HuggingFace; fine-tuned versions are produced by the training pipelines.

### **Base Models (HuggingFace)**

| Module | Model | HuggingFace URL | Access |
|--------|-------|-----------------|--------|
| **STT** | Whisper Small | [openai/whisper-small](https://huggingface.co/openai/whisper-small) | Public |
| **LLM** | UlizaLlama 3 (7B) | [Jacaranda/UlizaLlama3](https://huggingface.co/Jacaranda/UlizaLlama3) | Public |
| **TTS** | MMS TTS Swahili | [facebook/mms-tts-swa](https://huggingface.co/facebook/mms-tts-swa) | Public |

### **Training Dataset**

| Dataset | HuggingFace URL | Used By |
|---------|-----------------|---------|
| Common Voice 17.0 (Swahili) | [mozilla-foundation/common_voice_17_0](https://huggingface.co/datasets/mozilla-foundation/common_voice_17_0) | STT, TTS |
| Alpaca Swahili | [kadehi/alpaca-swahili](https://huggingface.co/datasets/kadehi/alpaca-swahili) | LLM |

### **How to Download Models**

**Option 1 — Automated (recommended):**
```bash
python scripts/download_models.py --all
```

**Option 2 — Manual download via HuggingFace CLI:**
```bash
# Install the CLI
pip install huggingface-hub

# Login (required for gated models/datasets like Common Voice)
huggingface-cli login

# Download STT base model
huggingface-cli download openai/whisper-small --local-dir SALAMA/models/SALAMA_B3

# Download TTS base model
huggingface-cli download facebook/mms-tts-swa --local-dir SALAMA/models/mms-tts-swa

# Pull LLM via Ollama (must have Ollama installed)
ollama pull ulizallama:latest
```

**Option 3 — In Python:**
```python
from transformers import WhisperForConditionalGeneration, WhisperProcessor

# STT
processor = WhisperProcessor.from_pretrained("openai/whisper-small")
model = WhisperForConditionalGeneration.from_pretrained("openai/whisper-small")

# TTS
from transformers import VitsModel, AutoTokenizer
tts_model = VitsModel.from_pretrained("facebook/mms-tts-swa")
tts_tokenizer = AutoTokenizer.from_pretrained("facebook/mms-tts-swa")
```

> **Note:** Some HuggingFace datasets (e.g., Common Voice) require accepting license terms on the dataset page and setting a `HF_TOKEN`. See `.env.example` for configuration.

---

## **Adding a New African Language**
To extend SALAMA with a new language:

1. **Collect & preprocess** aligned audio-text datasets.  
2. **Fine-tune** the STT, LLM, and TTS modules or provide pretrained alternatives.  
3. **Register the language** by updating configuration files in the framework.  
4. **Test end-to-end** to ensure smooth STS performance.

---

## **License**
This project is released under the **MIT License**.  
See the LICENSE file for full terms.

---

## **Contributing**
Contributions are welcome!  
You can help by:

- Adding new languages  
- Improving model performance  
- Enhancing documentation  
- Building new multimodal extensions  

Please fork the repository, create a feature branch, and open a pull request.

---

## **Contact**
For questions, collaborations, or partnerships:

- **Email:** contact@ai4innov.com 
- **GitHub:** https://github.com/Ai4Innov

