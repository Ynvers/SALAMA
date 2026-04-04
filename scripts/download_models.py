#!/usr/bin/env python3
"""
SALAMA Model Downloader
=======================
Downloads and sets up all required models for the SALAMA pipeline:
  - STT: Fine-tuned Whisper Small for Swahili (openai/whisper-small base)
  - LLM: UlizaLlama via Ollama (ulizallama:latest)
  - TTS: Facebook MMS-TTS Swahili in ONNX format (facebook/mms-tts-swh)

Usage:
    python scripts/download_models.py --all        # Download everything
    python scripts/download_models.py --stt         # STT model only
    python scripts/download_models.py --llm         # Pull LLM via Ollama
    python scripts/download_models.py --tts         # TTS model only
    python scripts/download_models.py --force       # Re-download existing models
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
SALAMA_DIR = PROJECT_ROOT / "SALAMA"

STT_HF_MODEL = "openai/whisper-small"
STT_LOCAL_DIR_NAME = "models/SALAMA_B3"

LLM_OLLAMA_MODEL = "ulizallama:latest"

TTS_HF_MODEL = "facebook/mms-tts-swh"
TTS_ONNX_FILENAME = "swahili_tts.onnx"
TTS_VOICES_FILENAME = "voices.json"

MIN_DISK_SPACE_GB = 5.0

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _status(icon: str, msg: str) -> None:
    print(f"  {icon} {msg}", flush=True)


def _header(title: str) -> None:
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")


def _dir_size_mb(path: Path) -> float:
    total = sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
    return total / (1024 * 1024)


def _file_size_mb(path: Path) -> float:
    return path.stat().st_size / (1024 * 1024) if path.exists() else 0.0


def _check_disk_space(target: Path) -> bool:
    """Warn if available disk space is below threshold."""
    try:
        usage = shutil.disk_usage(target if target.exists() else target.parent)
        free_gb = usage.free / (1024**3)
        if free_gb < MIN_DISK_SPACE_GB:
            _status("⚠️", f"Low disk space: {free_gb:.1f} GB free (need ~{MIN_DISK_SPACE_GB} GB)")
            return False
        return True
    except OSError:
        return True


def _model_dir_exists(path: Path) -> bool:
    """Check if a model directory exists and contains files."""
    if not path.is_dir():
        return False
    files = list(path.iterdir())
    return len(files) > 0


# ---------------------------------------------------------------------------
# STT — Whisper Small (Swahili fine-tune base)
# ---------------------------------------------------------------------------


def download_stt(models_dir: Path, force: bool = False) -> bool:
    """Download the Whisper Small base model for STT."""
    _header("STT Model — Whisper Small (Swahili)")

    save_dir = models_dir / STT_LOCAL_DIR_NAME
    if _model_dir_exists(save_dir) and not force:
        size = _dir_size_mb(save_dir)
        _status("✓", f"STT model already exists at {save_dir} ({size:.1f} MB)")
        _status("ℹ", "Use --force to re-download")
        return True

    _check_disk_space(models_dir)

    try:
        from transformers import WhisperForConditionalGeneration, WhisperProcessor
    except ImportError:
        _status("✗", "Package 'transformers' is not installed.")
        _status("ℹ", "Run: pip install transformers")
        return False

    _status("⏳", f"Downloading processor from {STT_HF_MODEL} …")
    try:
        processor = WhisperProcessor.from_pretrained(STT_HF_MODEL)
    except Exception as exc:
        _status("✗", f"Failed to download processor: {exc}")
        return False

    _status("⏳", f"Downloading model from {STT_HF_MODEL} …")
    try:
        model = WhisperForConditionalGeneration.from_pretrained(STT_HF_MODEL)
    except Exception as exc:
        _status("✗", f"Failed to download model: {exc}")
        return False

    save_dir.mkdir(parents=True, exist_ok=True)

    _status("⏳", f"Saving model to {save_dir} …")
    try:
        processor.save_pretrained(str(save_dir))
        model.save_pretrained(str(save_dir))
    except Exception as exc:
        _status("✗", f"Failed to save model: {exc}")
        return False

    # Validate key files
    expected_files = ["config.json", "preprocessor_config.json"]
    missing = [f for f in expected_files if not (save_dir / f).exists()]
    if missing:
        _status("⚠️", f"Missing expected files: {', '.join(missing)}")

    size = _dir_size_mb(save_dir)
    _status("✓", f"STT model saved ({size:.1f} MB)")
    return True


# ---------------------------------------------------------------------------
# LLM — UlizaLlama via Ollama
# ---------------------------------------------------------------------------


def _is_ollama_running() -> bool:
    """Check if the Ollama service is reachable."""
    try:
        result = subprocess.run(
            ["ollama", "list"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        return result.returncode == 0
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return False


def _ollama_model_exists(model_name: str) -> bool:
    """Check if a specific model is already pulled in Ollama."""
    try:
        result = subprocess.run(
            ["ollama", "list"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if result.returncode != 0:
            return False
        # Each line after the header: NAME  ID  SIZE  MODIFIED
        for line in result.stdout.strip().splitlines()[1:]:
            if line.strip().startswith(model_name.replace(":latest", "")):
                return True
        return False
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return False


def download_llm(force: bool = False) -> bool:
    """Pull UlizaLlama model via Ollama."""
    _header("LLM Model — UlizaLlama (Ollama)")

    # Check Ollama installation
    if not shutil.which("ollama"):
        _status("✗", "Ollama is not installed.")
        _status("ℹ", "Install from https://ollama.com and start the service.")
        return False

    if not _is_ollama_running():
        _status("✗", "Ollama service is not running.")
        _status("ℹ", "Start it with: ollama serve  (or systemctl start ollama)")
        return False

    _status("✓", "Ollama is installed and running")

    if _ollama_model_exists(LLM_OLLAMA_MODEL) and not force:
        _status("✓", f"Model '{LLM_OLLAMA_MODEL}' is already pulled")
        _status("ℹ", "Use --force to re-pull")
        return True

    _status("⏳", f"Pulling model '{LLM_OLLAMA_MODEL}' (this may take a while) …")
    try:
        result = subprocess.run(
            ["ollama", "pull", LLM_OLLAMA_MODEL],
            text=True,
            timeout=3600,
        )
        if result.returncode != 0:
            _status("✗", f"ollama pull exited with code {result.returncode}")
            return False
    except subprocess.TimeoutExpired:
        _status("✗", "Timed out after 1 hour. Try running manually: "
                f"ollama pull {LLM_OLLAMA_MODEL}")
        return False
    except Exception as exc:
        _status("✗", f"Failed to pull model: {exc}")
        return False

    if _ollama_model_exists(LLM_OLLAMA_MODEL):
        _status("✓", f"Model '{LLM_OLLAMA_MODEL}' pulled successfully")
        return True
    else:
        _status("✗", "Model pull appeared to succeed but model not found in list")
        return False


# ---------------------------------------------------------------------------
# TTS — Facebook MMS-TTS Swahili → ONNX
# ---------------------------------------------------------------------------


def download_tts(models_dir: Path, force: bool = False) -> bool:
    """Download the MMS-TTS Swahili model and export to ONNX."""
    _header("TTS Model — MMS-TTS Swahili (ONNX)")

    onnx_path = models_dir / TTS_ONNX_FILENAME
    voices_path = models_dir / TTS_VOICES_FILENAME

    # Check voices.json
    if voices_path.exists():
        size = _file_size_mb(voices_path)
        _status("✓", f"voices.json exists ({size:.1f} MB)")
    else:
        _status("⚠️", f"voices.json not found at {voices_path}")
        _status("ℹ", "This file should be included in the repository")

    # Check existing ONNX model
    if onnx_path.exists() and not force:
        size = _file_size_mb(onnx_path)
        _status("✓", f"TTS ONNX model already exists ({size:.1f} MB)")
        _status("ℹ", "Use --force to re-download and re-export")
        return True

    _check_disk_space(models_dir)

    # Step 1: Download the HuggingFace model
    try:
        from transformers import AutoTokenizer, VitsModel
    except ImportError:
        _status("✗", "Package 'transformers' is not installed.")
        _status("ℹ", "Run: pip install transformers")
        return False

    _status("⏳", f"Downloading TTS model from {TTS_HF_MODEL} …")
    try:
        tokenizer = AutoTokenizer.from_pretrained(TTS_HF_MODEL)
        model = VitsModel.from_pretrained(TTS_HF_MODEL)
    except Exception as exc:
        _status("✗", f"Failed to download TTS model: {exc}")
        return False

    _status("✓", "TTS model downloaded from HuggingFace")

    # Step 2: Export to ONNX
    _status("⏳", "Exporting model to ONNX format …")
    try:
        import torch

        model.eval()
        # MMS-TTS / VITS takes input_ids as input
        dummy_text = "habari"
        inputs = tokenizer(dummy_text, return_tensors="pt")
        input_ids = inputs["input_ids"]

        # VITS models need special handling for ONNX export
        # We use a wrapper to get only the waveform output
        class VitsOnnxWrapper(torch.nn.Module):
            def __init__(self, vits_model):
                super().__init__()
                self.model = vits_model

            def forward(self, input_ids):
                output = self.model(input_ids)
                return output.waveform

        wrapper = VitsOnnxWrapper(model)
        wrapper.eval()

        onnx_path.parent.mkdir(parents=True, exist_ok=True)

        torch.onnx.export(
            wrapper,
            (input_ids,),
            str(onnx_path),
            input_names=["input_ids"],
            output_names=["waveform"],
            dynamic_axes={
                "input_ids": {0: "batch", 1: "sequence"},
                "waveform": {0: "batch", 1: "channels", 2: "samples"},
            },
            opset_version=14,
            do_constant_folding=True,
        )

        if onnx_path.exists():
            size = _file_size_mb(onnx_path)
            _status("✓", f"ONNX model exported ({size:.1f} MB)")
        else:
            _status("✗", "ONNX export completed but file not found")
            return False

    except Exception as exc:
        _status("⚠️", f"ONNX export failed: {exc}")
        _status("ℹ", "Saving HuggingFace model instead (manual ONNX export needed)")

        # Fallback: save the HF model for manual conversion
        hf_save_dir = models_dir / "mms-tts-swh-hf"
        hf_save_dir.mkdir(parents=True, exist_ok=True)
        try:
            tokenizer.save_pretrained(str(hf_save_dir))
            model.save_pretrained(str(hf_save_dir))
            size = _dir_size_mb(hf_save_dir)
            _status("✓", f"HuggingFace TTS model saved to {hf_save_dir} ({size:.1f} MB)")
            _status("ℹ", "Convert to ONNX manually with: optimum-cli export onnx")
        except Exception as save_exc:
            _status("✗", f"Failed to save HF model: {save_exc}")
            return False

    return True


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------


def print_summary(results: dict[str, bool | None]) -> None:
    """Print a final summary of all model statuses."""
    _header("Download Summary")
    all_ok = True
    for name, status in results.items():
        if status is True:
            _status("✓", f"{name}: Ready")
        elif status is False:
            _status("✗", f"{name}: FAILED")
            all_ok = False
        else:
            _status("—", f"{name}: Skipped")

    print()
    if all_ok:
        print("  All requested models are ready! 🚀")
    else:
        print("  Some models failed to download. Check the errors above.")
    print()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download and set up all required models for SALAMA.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    group = parser.add_argument_group("Model selection (default: --all)")
    group.add_argument("--all", action="store_true", help="Download all models (default)")
    group.add_argument("--stt", action="store_true", help="Download STT model only")
    group.add_argument("--llm", action="store_true", help="Download/pull LLM model only")
    group.add_argument("--tts", action="store_true", help="Download TTS model only")

    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download even if models already exist",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=None,
        help=f"Override models directory (default: {SALAMA_DIR})",
    )

    args = parser.parse_args()

    # If no specific model selected, download all
    if not (args.stt or args.llm or args.tts):
        args.all = True

    return args


def main() -> int:
    args = parse_args()

    models_dir = args.models_dir if args.models_dir else SALAMA_DIR
    models_dir = Path(models_dir).resolve()

    print(f"\n🔧 SALAMA Model Downloader")
    print(f"   Project root : {PROJECT_ROOT}")
    print(f"   Models dir   : {models_dir}")
    print(f"   Force        : {args.force}")
    print(f"   Python        : {sys.version.split()[0]}")

    if not models_dir.exists():
        _status("⏳", f"Creating models directory: {models_dir}")
        models_dir.mkdir(parents=True, exist_ok=True)

    _check_disk_space(models_dir)

    results: dict[str, bool | None] = {
        "STT (Whisper Small)": None,
        "LLM (UlizaLlama)": None,
        "TTS (MMS-TTS ONNX)": None,
    }

    if args.all or args.stt:
        results["STT (Whisper Small)"] = download_stt(models_dir, force=args.force)

    if args.all or args.llm:
        results["LLM (UlizaLlama)"] = download_llm(force=args.force)

    if args.all or args.tts:
        results["TTS (MMS-TTS ONNX)"] = download_tts(models_dir, force=args.force)

    print_summary(results)

    # Exit code: 0 if all requested downloads succeeded, 1 otherwise
    requested = {k: v for k, v in results.items() if v is not None}
    return 0 if all(requested.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
