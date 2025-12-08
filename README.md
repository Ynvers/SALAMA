# SALAMA: Scalable African LAnguage Multimodal (Voice and Text) AI Framework

## Overview
SALAMA is a modular, scalable, and open-source Speech-to-Speech (STS) AI framework designed for African languages, starting with a proof-of-concept in Swahili. It bridges the linguistic digital divide by enabling end-to-end voice interaction — transforming speech input into speech output through:

1. **Speech-to-Text (STT)** – Accurate transcription of African languages under varied acoustic conditions.
2. **Language Understanding (LLM)** – Context-aware language comprehension and response generation.
3. **Text-to-Speech (TTS)** – Natural, culturally authentic voice synthesis.

The framework is designed to be extensible, allowing for easy integration of new African languages and multimodal capabilities.

## Features
- **Modular Architecture** – Swap or upgrade STT, LLM, or TTS independently.
- **Optimized for Low-Resource Languages** – Fine-tuned models for Swahili, adaptable to other languages.
- **Multimodal Ready** – Future expansion to incorporate visual and other modalities.
- **End-to-End Pipeline** – Seamless speech input → processing → speech output.
- **Open and Extensible** – Supports community-driven language additions.

## System Architecture
```
Speech Input → STT Module → LLM Module → TTS Module → Speech Output
```
- **STT:** OpenAI Whisper Small fine-tuned for Swahili.
- **LLM:** UlizaLlama 7B, Google Gemma, or LLaMA 3.2 with Swahili fine-tuning.
- **TTS:** Facebook MMS Swahili TTS using VITS architecture.

## Evaluation Summary
- **STT:** Achieved significant WER reduction compared to baseline Whisper.
- **LLM:** High accuracy in Swahili NER, Q&A, translation, and sentiment analysis.
- **TTS:** MOS score comparable to human speech for low-resource contexts.
- **End-to-End:** Optimized for low-latency, real-time voice interaction.

## Installation
### 1. Clone the repository
```bash
git clone https://github.com/yourusername/salama.git
cd salama
```
### 2. Create a virtual environment
```bash
python -m venv venv
source venv/bin/activate   # On Windows: venv\Scripts\activate
```
### 3. Install dependencies
```bash
pip install -r requirements.txt
```

## Usage
### Run the STS Pipeline
```bash
python run_salama.py --input_audio path/to/audio.wav
```
### Options
- `--language` – Target language (default: Swahili)
- `--realtime` – Enable real-time microphone streaming
- `--save_output` – Save synthesized speech to file

## Project Structure
```
SALAMA/
├── stt/          # Speech-to-Text module
├── llm/          # Language Understanding module
├── tts/          # Text-to-Speech module
├── data/         # Datasets and preprocessing scripts
├── utils/        # Utility functions
├── run_salama.py # Main pipeline script
└── README.md
```

## Language Expansion
To add a new African language:
1. Collect and preprocess audio–text datasets.
2. Fine-tune STT, LLM, and TTS models.
3. Integrate into the SALAMA pipeline by updating the module configurations.

## License
This project is licensed under the MIT License – see the [LICENSE](LICENSE) file for details.

## Contributing
We welcome contributions to extend SALAMA to more African languages and modalities. Please fork the repo, make your changes, and submit a pull request.

## Contact
For collaborations or inquiries:
- **Email:** email@example.com
- **GitHub:** [yourusername](https://github.com/username)
