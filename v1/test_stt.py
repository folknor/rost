#!/usr/bin/env python3
"""Test different STT models with audio files."""

import json
import os
import subprocess
import sys
import time
import wave
from pathlib import Path

import numpy as np

# Use our symlinked models directory for caching
MODELS_DIR = Path(__file__).parent / "models"
os.environ["HF_HOME"] = str(MODELS_DIR / "huggingface")
os.environ["HUGGINGFACE_HUB_CACHE"] = str(MODELS_DIR / "huggingface")

SAMPLE_RATE = 16000
RECORDINGS_DIR = Path(__file__).parent / "recordings"

# Vosk models to test (will be downloaded on first use)
VOSK_MODELS = {
    "small": {
        "url": "https://alphacephei.com/vosk/models/vosk-model-small-en-us-0.15.zip",
        "dir": "vosk-model-small-en-us-0.15",
        "size": "40MB",
    },
    "large": {
        "url": "https://alphacephei.com/vosk/models/vosk-model-en-us-0.22.zip",
        "dir": "vosk-model-en-us-0.22",
        "size": "1.8GB",
    },
}


def load_audio(path: Path) -> np.ndarray:
    """Load audio from file. Supports WAV, handles sample rate conversion."""
    # Use ffmpeg to convert any format to 16kHz mono WAV
    result = subprocess.run(
        [
            "ffmpeg", "-i", str(path),
            "-ar", str(SAMPLE_RATE),
            "-ac", "1",
            "-f", "s16le",
            "-loglevel", "error",
            "-"
        ],
        capture_output=True,
    )
    if result.returncode != 0:
        print(f"ffmpeg error: {result.stderr.decode()}")
        sys.exit(1)

    audio_int16 = np.frombuffer(result.stdout, dtype=np.int16)
    return audio_int16.astype(np.float32) / 32767


def download_vosk_model(model_key: str) -> Path:
    """Download and extract a Vosk model if not present."""
    model_info = VOSK_MODELS[model_key]
    vosk_dir = MODELS_DIR / "vosk"
    model_path = vosk_dir / model_info["dir"]

    if model_path.exists():
        return model_path

    vosk_dir.mkdir(parents=True, exist_ok=True)
    zip_path = vosk_dir / f"{model_info['dir']}.zip"

    print(f"  Downloading Vosk {model_key} model ({model_info['size']})...")
    subprocess.run(
        ["wget", "-q", "--show-progress", "-O", str(zip_path), model_info["url"]],
        check=True,
    )

    print(f"  Extracting...")
    subprocess.run(
        ["unzip", "-q", str(zip_path), "-d", str(vosk_dir)],
        check=True,
    )
    zip_path.unlink()

    return model_path


def transcribe_vosk(audio: np.ndarray, model_key: str = "small") -> tuple[str, float, float]:
    """Transcribe using Vosk. Returns (text, load_time, transcribe_time)."""
    from vosk import Model, KaldiRecognizer

    print(f"  Loading model...", end=" ", flush=True)
    start = time.time()
    model_path = download_vosk_model(model_key)
    model = Model(str(model_path))
    recognizer = KaldiRecognizer(model, SAMPLE_RATE)
    load_time = time.time() - start
    print(f"({load_time:.1f}s)")

    # Convert float32 audio to int16 bytes
    audio_int16 = (audio * 32767).astype(np.int16)
    audio_bytes = audio_int16.tobytes()

    print("  Transcribing...", end=" ", flush=True)
    start = time.time()

    # Process in chunks
    chunk_size = 4000
    for i in range(0, len(audio_bytes), chunk_size):
        chunk = audio_bytes[i:i + chunk_size]
        recognizer.AcceptWaveform(chunk)

    result = json.loads(recognizer.FinalResult())
    text = result.get("text", "")
    transcribe_time = time.time() - start
    print(f"({transcribe_time:.1f}s)")

    return text, load_time, transcribe_time


def transcribe_faster_whisper(audio: np.ndarray, model_size: str = "small") -> tuple[str, float, float]:
    """Transcribe using faster-whisper. Returns (text, load_time, transcribe_time)."""
    from faster_whisper import WhisperModel

    cache_dir = MODELS_DIR / "faster-whisper"
    cache_dir.mkdir(parents=True, exist_ok=True)

    print(f"  Loading model...", end=" ", flush=True)
    start = time.time()
    model = WhisperModel(
        model_size,
        device="cuda",
        compute_type="float16",
        download_root=str(cache_dir),
    )
    load_time = time.time() - start
    print(f"({load_time:.1f}s)")

    print("  Transcribing...", end=" ", flush=True)
    start = time.time()
    segments, _ = model.transcribe(audio, beam_size=5)
    text = " ".join(seg.text for seg in segments).strip()
    transcribe_time = time.time() - start
    print(f"({transcribe_time:.1f}s)")

    return text, load_time, transcribe_time


def test_file(audio_path: Path, models: list[tuple[str, str]]):
    """Test a single audio file with multiple models."""
    print(f"\n{'#'*60}")
    print(f"# File: {audio_path.name}")
    print(f"{'#'*60}")

    audio = load_audio(audio_path)
    audio_duration = len(audio) / SAMPLE_RATE
    print(f"Duration: {audio_duration:.1f}s")

    results = []

    for model_name, model_size in models:
        print(f"\n{'-'*60}")
        print(f"Model: {model_name} ({model_size})")
        print("-" * 60)

        try:
            if model_name == "faster-whisper":
                text, load_time, transcribe_time = transcribe_faster_whisper(audio, model_size)
            elif model_name == "vosk":
                text, load_time, transcribe_time = transcribe_vosk(audio, model_size)
            else:
                print(f"  Unknown model: {model_name}")
                continue

            speed = audio_duration / transcribe_time if transcribe_time > 0 else 0
            results.append({
                "model": f"{model_name}/{model_size}",
                "text": text,
                "time": transcribe_time,
                "speed": speed,
            })

            print(f"\n  Text: {text}")
            print(f"  Time: {transcribe_time:.2f}s ({speed:.1f}x realtime)")

        except Exception as e:
            print(f"  Error: {e}")
            results.append({
                "model": f"{model_name}/{model_size}",
                "text": f"ERROR: {e}",
                "time": 0,
                "speed": 0,
            })

    return results


def main():
    # All models to test
    models = [
        # Vosk (CPU-only)
        ("vosk", "small"),       # 40MB, fast
        ("vosk", "large"),       # 1.8GB, accurate
        # faster-whisper (GPU)
        ("faster-whisper", "small"),    # ~500MB
        ("faster-whisper", "medium"),   # ~1.5GB
        ("faster-whisper", "large-v3"), # ~3GB
    ]

    # Parse args for model filtering
    files = []
    selected_models = None

    for arg in sys.argv[1:]:
        if arg.startswith("--models="):
            # e.g., --models=vosk,faster-whisper
            selected = arg.split("=")[1].split(",")
            selected_models = [m for m in models if m[0] in selected]
        elif arg == "--vosk":
            selected_models = [m for m in models if m[0] == "vosk"]
        elif arg == "--whisper":
            selected_models = [m for m in models if m[0] == "faster-whisper"]
        elif arg == "--help":
            print("Usage: uv run python test_stt.py [options] [audio_files...]")
            print()
            print("Options:")
            print("  --vosk       Only test Vosk models (CPU)")
            print("  --whisper    Only test faster-whisper models (GPU)")
            print("  --models=x,y Test specific model families")
            print()
            print("If no files specified, looks in ./recordings/")
            print()
            print("Models tested:")
            for name, size in models:
                print(f"  {name}/{size}")
            sys.exit(0)
        else:
            files.append(Path(arg))

    if selected_models:
        models = selected_models

    # Get files to test
    if not files:
        # Look in recordings directory
        RECORDINGS_DIR.mkdir(parents=True, exist_ok=True)
        files = sorted(RECORDINGS_DIR.glob("*"))
        files = [f for f in files if f.suffix.lower() in (".wav", ".mp3", ".m4a", ".ogg", ".webm", ".flac")]

        if not files:
            print(f"No audio files found.")
            print(f"\nUsage:")
            print(f"  uv run python test_stt.py <audio_file> [audio_file2 ...]")
            print(f"\nOr place audio files in: {RECORDINGS_DIR}/")
            print(f"\nSupported formats: wav, mp3, m4a, ogg, webm, flac")
            print(f"\nRun with --help for more options")
            sys.exit(0)

        print(f"Found {len(files)} file(s) in {RECORDINGS_DIR}/")

    print(f"\nModels to test: {', '.join(f'{n}/{s}' for n, s in models)}")

    # Test each file
    all_results = {}
    for audio_path in files:
        if not audio_path.exists():
            print(f"File not found: {audio_path}")
            continue
        all_results[audio_path.name] = test_file(audio_path, models)

    # Summary
    if len(all_results) >= 1:
        print(f"\n{'='*60}")
        print("SUMMARY")
        print("=" * 60)
        for filename, results in all_results.items():
            print(f"\n{filename}:")
            for r in results:
                text_preview = r['text'][:50] + "..." if len(r['text']) > 50 else r['text']
                if r['speed'] > 0:
                    print(f"  {r['model']:30} {r['speed']:5.1f}x  {text_preview}")
                else:
                    print(f"  {r['model']:30}  ERR   {text_preview}")


if __name__ == "__main__":
    main()
