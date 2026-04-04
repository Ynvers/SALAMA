# Contributing to SALAMA

Thank you for your interest in contributing to **SALAMA** — a Speech-to-Speech AI framework for African languages! Whether you're fixing a bug, adding support for a new language, improving model performance, or enhancing documentation, your contributions are welcome and valued.

Please start by reading the [README](README.md) to understand the project's goals and architecture.

---

## Table of Contents

1. [Getting Started](#getting-started)
2. [Development Workflow](#development-workflow)
3. [Code Style](#code-style)
4. [Project Structure](#project-structure)
5. [How to Contribute](#how-to-contribute)
6. [Testing](#testing)
7. [Code of Conduct](#code-of-conduct)
8. [Contact](#contact)

---

## Getting Started

### 1. Fork & Clone

```bash
# Fork the repository on GitHub, then clone your fork
git clone https://github.com/<your-username>/SALAMA.git
cd SALAMA
```

### 2. Set Up the Development Environment

```bash
# Create and activate a virtual environment
python3 -m venv venv
source venv/bin/activate

# Install Python dependencies
pip install -r requirements.txt
```

### 3. Install System Dependencies

- **Ollama** — Required for running the LLM locally. Follow the installation instructions at [ollama.com](https://ollama.com).
- **espeak-ng** — Required for TTS phonemization.

  ```bash
  # Debian / Ubuntu
  sudo apt-get install espeak-ng

  # macOS
  brew install espeak-ng
  ```

### 4. Verify Your Setup

```bash
# Ensure Ollama is running
ollama serve

# Run the main pipeline to confirm everything works
python SALAMA/main.py
```

---

## Development Workflow

### Branch Naming

Create a branch from `main` using one of these prefixes:

| Prefix      | Purpose                          |
|-------------|----------------------------------|
| `feature/`  | New features or language support |
| `fix/`      | Bug fixes                        |
| `docs/`     | Documentation changes            |
| `refactor/` | Code refactoring                 |
| `test/`     | Adding or updating tests         |

Example: `feature/add-yoruba-stt`, `fix/tts-audio-clipping`, `docs/update-architecture`

### Commit Messages

Write clear, concise commit messages:

```
<type>: <short summary>

<optional body with more detail>
```

**Types:** `feat`, `fix`, `docs`, `refactor`, `test`, `chore`

Examples:
- `feat: add Swahili TTS fine-tuning pipeline`
- `fix: correct audio sample rate in STT preprocessing`
- `docs: update ARCHITECTURE.md with TTS module details`

### Creating a Pull Request

1. Push your branch to your fork.
2. Open a Pull Request against the `main` branch of [Ai4Innov/SALAMA](https://github.com/Ai4Innov/SALAMA).
3. Provide a clear description of **what** you changed and **why**.
4. Reference any related issues (e.g., `Closes #42`).
5. Ensure your code follows the style guidelines below.

---

## Code Style

- Follow **[PEP 8](https://peps.python.org/pep-0008/)** conventions.
- **Type hints** are encouraged for function signatures.
- Add **docstrings** to all public functions and classes.
- Keep functions focused — prefer small, single-purpose functions.
- Use meaningful variable and function names.

```python
def transcribe_audio(audio_path: str, language: str = "sw") -> str:
    """Transcribe an audio file using the fine-tuned STT model.

    Args:
        audio_path: Path to the input audio file.
        language: ISO 639-1 language code. Defaults to Swahili ("sw").

    Returns:
        The transcribed text.
    """
    ...
```

---

## Project Structure

```
SALAMA/
├── SALAMA/          # Main pipeline — Weebo class, 6 interaction modes
├── SALAMA_STT/      # Speech-to-Text (Whisper fine-tuning for Swahili)
├── SALAMA_LLM/      # Language Model (UlizaLlama3 LoRA fine-tuning)
├── SALAMA_TTS/      # Text-to-Speech (Facebook MMS TTS fine-tuning)
├── docs/            # Documentation
├── requirements.txt
└── README.md
```

For a detailed breakdown of the architecture, see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

---

## How to Contribute

### Adding a New African Language

Expanding SALAMA to support more African languages is one of the most impactful ways to contribute. Here is the general process:

1. **Data Collection** — Gather or curate a speech dataset for the target language. Ensure the data is properly licensed and representative of the language's diversity.
2. **STT Fine-Tuning** — Fine-tune a Whisper model on the collected speech data. Follow the patterns in `SALAMA_STT/` for preprocessing, training, and evaluation.
3. **LLM Fine-Tuning** — Fine-tune or adapt a language model (e.g., via LoRA) for the target language. See `SALAMA_LLM/` for reference.
4. **TTS Fine-Tuning** — Fine-tune the Facebook MMS TTS model for the target language. See `SALAMA_TTS/` for reference.
5. **Configuration & Registration** — Register the new language in the pipeline configuration so the `Weebo` class in `SALAMA/main.py` can route to the correct models.
6. **Testing & Validation** — Test the full speech-to-speech loop end-to-end for the new language.

Open an issue to discuss your language addition before starting, so we can coordinate efforts and avoid duplication.

### Improving Model Performance

- **Datasets** — Contribute new or improved datasets for any supported language.
- **Hyperparameters** — Experiment with training hyperparameters and share your findings.
- **Architectures** — Propose or implement alternative model architectures that improve quality, speed, or resource efficiency.

Please include benchmarks or evaluation metrics when submitting performance improvements.

### Fixing Bugs

1. **Check existing issues** — Look at the [issue tracker](https://github.com/Ai4Innov/SALAMA/issues) to see if the bug has already been reported.
2. **Report new bugs** — Open a new issue with a clear title, steps to reproduce, expected vs. actual behavior, and your environment details (OS, Python version, etc.).
3. **Submit a fix** — Reference the issue in your PR and explain how your change addresses the problem.

### Enhancing Documentation

Good documentation helps the entire community. You can contribute by:

- Improving or expanding the README, ARCHITECTURE.md, or inline docstrings.
- Adding tutorials, usage examples, or guides.
- Fixing typos, broken links, or outdated information.

### Building Multimodal Extensions

SALAMA's architecture supports multimodal interaction modes. If you have ideas for new modalities (e.g., vision, gesture, sign language), feel free to open an issue to discuss your proposal before implementing.

---

## Testing

The test suite for SALAMA is currently under development. We encourage contributors to:

- Add unit tests alongside new features or bug fixes.
- Place tests in a `tests/` directory within the relevant module (e.g., `SALAMA_STT/tests/`).
- Use **pytest** as the test framework.

```bash
# Run tests (when available)
pytest
```

If you're adding a significant feature, please include at least basic test coverage to help maintain code quality going forward.

---

## Code of Conduct

We are committed to providing a welcoming, inclusive, and harassment-free experience for everyone. All contributors are expected to:

- Be respectful and considerate in all communications.
- Provide constructive feedback and accept it graciously.
- Focus on what is best for the community and the project.
- Refrain from any form of harassment, discrimination, or inappropriate behavior.

Violations may result in removal from the project. If you experience or witness unacceptable behavior, please contact us at the email below.

---

## Contact

For questions, suggestions, or to discuss larger contributions, reach out to:

📧 **gilles.hacheme@ai4innov.com**

---

Thank you for helping make AI accessible for African languages! 🌍
