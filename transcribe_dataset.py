"""Transcribe 11s dataset chunks using local Whisper and write F5-TTS metadata.csv."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import soundfile as sf
import torch
import yaml
from tqdm import tqdm
from transformers import pipeline

DEFAULT_WHISPER_MODEL = "openai/whisper-small"


def build_whisper_pipe(model_id: str):
    """Initialize local Hugging Face Whisper ASR pipeline on CUDA if available."""
    use_cuda = torch.cuda.is_available()
    device = "cuda:0" if use_cuda else "cpu"
    dtype = torch.float16 if use_cuda else torch.float32
    print(f"Loading local Whisper ({model_id}) on {device}...")
    return pipeline(
        "automatic-speech-recognition",
        model=model_id,
        device=device,
        torch_dtype=dtype,
    )


def transcribe_pundit_chunks(
    pundit: str,
    datasets_root: Path = Path("datasets"),
    whisper_model: str = DEFAULT_WHISPER_MODEL,
    language: str = "english",
) -> Path:
    """Transcribe all WAV chunks for a pundit and write F5-TTS metadata.csv."""
    pundit_dir = datasets_root / pundit.lower()
    chunks_dir = pundit_dir / "chunks"
    if not chunks_dir.exists():
        raise FileNotFoundError(
            f"Chunks directory not found: {chunks_dir}. Run prepare_dataset.py first."
        )

    chunk_files = sorted(chunks_dir.glob("*.wav"))
    if not chunk_files:
        raise ValueError(f"No .wav chunks found in {chunks_dir}")

    asr = build_whisper_pipe(whisper_model)
    metadata_path = pundit_dir / "metadata.csv"
    rows = ["audio_file|text"]

    for wav_path in tqdm(chunk_files, desc=f"[{pundit}] Whisper", unit="chunk"):
        audio, sr = sf.read(wav_path, dtype="float32")
        result = asr(
            {"raw": audio, "sampling_rate": sr},
            generate_kwargs={"language": language, "task": "transcribe"},
        )
        text = " ".join(str(result.get("text", "")).replace("|", ",").split())
        if not text:
            continue
        rows.append(f"{wav_path.resolve()}|{text}")

    if len(rows) == 1:
        raise RuntimeError(f"No non-empty transcripts produced for {pundit}.")

    metadata_path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    print(f"[{pundit}] Saved {len(rows) - 1} transcripts -> {metadata_path}")
    return metadata_path


def _resolve_pundits(pundit: str | None, config_path: Path) -> list[str]:
    """Return requested pundit or all pundit keys defined in clips_sources.yaml."""
    if pundit:
        return [pundit]
    with config_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    entries = data.get("pundits") or data.get("clips") or {}
    if not entries:
        raise ValueError(f"No 'pundits' or 'clips' entries found in {config_path}.")
    return list(entries.keys())


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Transcribe dataset chunks with local Whisper into F5-TTS metadata.csv."
    )
    parser.add_argument(
        "--pundit",
        type=str,
        default=None,
        help="Optional pundit name (default: all pundits in clips_sources.yaml).",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("clips_sources.yaml"),
        help="Path to clips_sources.yaml (default: clips_sources.yaml)",
    )
    parser.add_argument(
        "--datasets-dir",
        type=Path,
        default=Path("datasets"),
        help="Root datasets directory (default: datasets)",
    )
    parser.add_argument(
        "--whisper-model",
        type=str,
        default=DEFAULT_WHISPER_MODEL,
        help=f"Local Whisper model ID (default: {DEFAULT_WHISPER_MODEL})",
    )
    parser.add_argument(
        "--language",
        type=str,
        default="english",
        help="Spoken language for Whisper (default: english)",
    )
    args = parser.parse_args()

    try:
        targets = _resolve_pundits(args.pundit, args.config)
        for name in targets:
            transcribe_pundit_chunks(
                pundit=name,
                datasets_root=args.datasets_dir,
                whisper_model=args.whisper_model,
                language=args.language,
            )
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
