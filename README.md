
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

## **Installation**

### **1. Clone the repository**
```bash
git clone https://github.com/yourusername/salama.git
cd salama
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

### **Run the Speech-to-Speech Pipeline**
```bash
python run_salama.py --input_audio path/to/audio.wav
```

### **Available Options**
| Argument | Description |
|----------|-------------|
| `--language` | Target processing language (default: Swahili) |
| `--realtime` | Enable real-time microphone streaming |
| `--save_output` | Save final synthesized speech |

---

## **Project Structure**
```
SALAMA/
├── stt/             # Speech-to-Text module
├── llm/             # Language Understanding module
├── tts/             # Text-to-Speech module
├── data/            # Datasets + preprocessing
├── utils/           # Shared utility scripts
├── run_salama.py    # Main pipeline entrypoint
└── README.md
```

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

- **Email:** gilles.hacheme@ai4innov.com 
- **GitHub:** https://github.com/Ai4Innov

