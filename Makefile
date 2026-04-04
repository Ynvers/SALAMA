# ============================================================================
# SALAMA Project Makefile
# ---------------------------------------------------------------------------
# Developer convenience commands for building, training, testing, and
# maintaining the SALAMA (Speech-Augmented LLM Assistant for Malagasy)
# project.  Run `make help` (or just `make`) to list available targets.
# ============================================================================

PYTHON  ?= python
VENV    ?= venv
BIN     := $(VENV)/bin

# Colors for help output
CYAN  := \033[36m
GREEN := \033[32m
RESET := \033[0m

.DEFAULT_GOAL := help

# ── Phony targets ───────────────────────────────────────────────────────────
.PHONY: help install install-dev install-gpu setup-models run \
        train-stt-data train-stt train-llm train-tts-data train-tts train-all \
        lint format test clean clean-models clean-all

# ── Help ────────────────────────────────────────────────────────────────────
help: ## Print all available targets with descriptions
	@echo ""
	@echo "$(GREEN)SALAMA — Available make targets$(RESET)"
	@echo ""
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "  $(CYAN)%-18s$(RESET) %s\n", $$1, $$2}'
	@echo ""

# ── Installation ────────────────────────────────────────────────────────────
install: ## Create venv and install from requirements.txt
	$(PYTHON) -m venv $(VENV)
	$(BIN)/pip install --upgrade pip
	$(BIN)/pip install -r requirements.txt

install-dev: ## Install with dev extras (pip install -e ".[dev]")
	$(PYTHON) -m venv $(VENV)
	$(BIN)/pip install --upgrade pip
	$(BIN)/pip install -e ".[dev]"

install-gpu: ## Install with GPU extras
	$(PYTHON) -m venv $(VENV)
	$(BIN)/pip install --upgrade pip
	$(BIN)/pip install -e ".[gpu]"

# ── Model setup ─────────────────────────────────────────────────────────────
setup-models: ## Download pre-trained models
	$(BIN)/python scripts/download_models.py

# ── Run ─────────────────────────────────────────────────────────────────────
run: ## Run the main SALAMA pipeline
	$(BIN)/python SALAMA/main.py

# ── Training — STT ──────────────────────────────────────────────────────────
train-stt-data: ## Run STT data preparation
	$(BIN)/python SALAMA_STT/src/data_prep.py --config configs/config.yaml

train-stt: ## Run STT training
	$(BIN)/python SALAMA_STT/src/train.py --config configs/config.yaml

# ── Training — LLM ──────────────────────────────────────────────────────────
train-llm: ## Run LLM fine-tuning
	$(BIN)/python SALAMA_LLM/src/train_uliza.py --config configs/uliza_config.yaml

# ── Training — TTS ──────────────────────────────────────────────────────────
train-tts-data: ## Run TTS data preparation
	$(BIN)/python SALAMA_TTS/src/data_prep.py --config configs/config.yaml

train-tts: ## Run TTS training
	$(BIN)/python SALAMA_TTS/src/train.py --config configs/config.yaml

# ── Training — All ──────────────────────────────────────────────────────────
train-all: ## Run all training pipelines sequentially
	$(MAKE) train-stt-data
	$(MAKE) train-stt
	$(MAKE) train-llm
	$(MAKE) train-tts-data
	$(MAKE) train-tts

# ── Quality ─────────────────────────────────────────────────────────────────
lint: ## Run ruff linter
	$(BIN)/ruff check .

format: ## Run ruff formatter
	$(BIN)/ruff format .

test: ## Run pytest
	$(BIN)/pytest

# ── Cleanup ─────────────────────────────────────────────────────────────────
clean: ## Remove __pycache__, .pyc, build artifacts, egg-info
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete 2>/dev/null || true
	rm -rf build/ dist/ *.egg-info .eggs/
	rm -rf .pytest_cache .ruff_cache

clean-models: ## Remove downloaded model files
	rm -rf models/

clean-all: clean clean-models ## Remove everything (clean + clean-models)
