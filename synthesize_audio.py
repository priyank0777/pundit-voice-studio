"""Synthesize pundit voice lines with F5-TTS (CUDA) and stitch the final debate."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import yaml
import numpy as np
import soundfile as sf
from pydub import AudioSegment

INTERRUPT_OVERLAP_MS = 350
PLACEHOLDER_PREFIX = "REPLACE_WITH_"

# Fused English-orthography respellings (no hyphens, which cause syllable breaks in F5-TTS).
PRONUNCIATION_MAP: tuple[tuple[str, str], ...] = (
    (r"\bThierry\s+Henry\b", "Tieree Onree"),
    (r"\bThierry\b", "Tieree"),
    (r"\bZlatan\s+Ibrahimovi[cć]\b", "Zlatan Eebrahimovitch"),
    (r"\bIbrahimovi[cć]\b", "Eebrahimovitch"),
    (r"\bRoy\s+Keane\b", "Roy Keen"),
    (r"\bMike\s+Maignan\b", "Mike Menyon"),
    (r"\bMaignan\b", "Menyon"),
    (r"\bManuel\s+Neuer\b", "Manuel Noyer"),
    (r"\bNeuer\b", "Noyer"),
    (r"\bPetr\s+[CČ]ech\b", "Petter Check"),
    (r"\bBusquets\b", "Boosketts"),
    (r"\bPirlo\b", "Peerlo"),
    (r"\bGattuso\b", "Gatooso"),
)


def preprocess_tts_text(text: str) -> str:
    """Normalize dashes and apply fused phonetic respellings for F5-TTS."""
    cleaned = text.strip().replace("—", ", ").replace("–", ", ")
    for pattern, replacement in PRONUNCIATION_MAP:
        cleaned = re.sub(pattern, replacement, cleaned, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", cleaned).strip()
DEFAULT_TARGET_DBFS = -17.0
PEAK_LIMIT_THRESHOLD_DBFS = -1.0
PEAK_LIMIT_CEILING_DBFS = -0.3


def load_pundits(pundits_path: Path) -> dict[str, dict]:
    """Load panelist definitions from pundits.yaml."""
    if not pundits_path.exists():
        raise FileNotFoundError(f"Pundits config not found: {pundits_path}")
    with pundits_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    pundits = data.get("pundits", {})
    if not pundits:
        raise ValueError(f"No panelists found under 'pundits' in {pundits_path}")
    return pundits


def load_script(script_path: Path) -> list[dict]:
    """Load turns from output/script.json (supports a JSON list or {'turns': [...]})"""
    if not script_path.exists():
        raise FileNotFoundError(f"Script file not found: {script_path}")
    with script_path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict) and "turns" in data:
        data = data["turns"]
    if not isinstance(data, list) or not data:
        raise ValueError(f"Script {script_path} must contain a non-empty list of turns.")
    return data


def validate_speakers(speakers: set[str], pundits: dict[str, dict]) -> None:
    """Validate all speakers exist, have .wav samples, and have non-empty ref_text."""
    errors: list[str] = []

    for speaker in sorted(speakers):
        if speaker not in pundits:
            errors.append(
                f"Unknown speaker {speaker!r} (not defined in pundits.yaml)."
            )
            continue

        cfg = pundits[speaker]
        sample_path = Path(cfg.get("voice_sample", f"samples/{speaker.lower()}.wav"))
        if not sample_path.exists():
            errors.append(
                f"[{speaker}] Missing reference audio file: {sample_path}"
            )

        ref_text = str(cfg.get("ref_text", "")).strip()
        if not ref_text or PLACEHOLDER_PREFIX in ref_text:
            errors.append(
                f"[{speaker}] Missing or placeholder `ref_text` in pundits.yaml. "
                "Provide the exact transcript so F5-TTS skips loading Whisper into VRAM."
            )

    if errors:
        joined = "\n  - ".join(errors)
        raise ValueError(
            "Pre-flight validation failed before loading F5-TTS:\n  - " + joined
        )


def _patch_torchaudio_soundfile() -> None:
    """Fallback to soundfile when torchaudio 2.11+ cannot load torchcodec DLLs."""
    import soundfile as sf
    import torch
    import torchaudio

    orig_load = torchaudio.load
    orig_save = torchaudio.save

    def _safe_load(
        uri,
        frame_offset: int = 0,
        num_frames: int = -1,
        normalize: bool = True,
        channels_first: bool = True,
        **kwargs,
    ):
        try:
            return orig_load(
                uri,
                frame_offset=frame_offset,
                num_frames=num_frames,
                normalize=normalize,
                channels_first=channels_first,
                **kwargs,
            )
        except Exception:
            data, sr = sf.read(
                uri,
                start=frame_offset,
                frames=num_frames,
                dtype="float32" if normalize else "int16",
                always_2d=True,
            )
            tensor = torch.from_numpy(data.T.copy() if channels_first else data.copy())
            return tensor, sr

    def _safe_save(uri, src, sample_rate: int, channels_first: bool = True, **kwargs):
        try:
            return orig_save(uri, src, sample_rate, channels_first=channels_first, **kwargs)
        except Exception:
            arr = src.detach().cpu().numpy()
            if channels_first and arr.ndim == 2:
                arr = arr.T
            sf.write(uri, arr, sample_rate)

    torchaudio.load = _safe_load
    torchaudio.save = _safe_save


def init_f5tts(ckpt_file: str | None = None, vocab_file: str | None = None):
    """Initialize F5TTS on CUDA (imported lazily after pre-flight validation)."""
    _patch_torchaudio_soundfile()
    from f5_tts.api import F5TTS

    kwargs: dict[str, str] = {"device": "cuda"}
    if ckpt_file:
        kwargs["ckpt_file"] = ckpt_file
        print(f"Loading fine-tuned F5-TTS checkpoint on CUDA: {ckpt_file}")
    else:
        print("Loading F5-TTS model on CUDA...")
    if vocab_file:
        kwargs["vocab_file"] = vocab_file
    return F5TTS(**kwargs)


def _get_tts_for_speaker(cfg: dict, cache: dict[tuple[str | None, str | None], object]):
    """Return a cached F5TTS instance matching the pundit's optional checkpoint."""
    ckpt = str(cfg["ckpt_file"]).strip() if cfg.get("ckpt_file") else None
    vocab = str(cfg["vocab_file"]).strip() if cfg.get("vocab_file") else None
    if ckpt and not Path(ckpt).exists():
        ckpt, vocab = None, None
    elif vocab and not Path(vocab).exists():
        vocab = None
    key = (ckpt, vocab)
    if key not in cache:
        cache[key] = init_f5tts(ckpt_file=ckpt, vocab_file=vocab)
    return cache[key]


def normalize_wav_loudness(
    wav_path: Path,
    target_dbfs: float = DEFAULT_TARGET_DBFS,
    gain_db: float = 0.0,
) -> Path:
    """Normalize a WAV file's RMS loudness to target_dbfs with smooth peak limiting."""
    samples, sr = sf.read(wav_path, dtype="float32")
    if samples.size == 0:
        return wav_path

    rms = float(np.sqrt(np.mean(samples**2)))
    if rms < 1e-8:
        return wav_path

    current_dbfs = 20.0 * float(np.log10(rms))
    delta_db = (target_dbfs - current_dbfs) + gain_db
    scaled = samples * (10.0 ** (delta_db / 20.0))

    threshold = 10.0 ** (PEAK_LIMIT_THRESHOLD_DBFS / 20.0)
    ceiling = 10.0 ** (PEAK_LIMIT_CEILING_DBFS / 20.0)
    abs_scaled = np.abs(scaled)
    over = abs_scaled > threshold
    if np.any(over):
        excess = (abs_scaled[over] - threshold) / (ceiling - threshold)
        limited = threshold + (ceiling - threshold) * np.tanh(excess)
        scaled[over] = np.sign(scaled[over]) * limited

    sf.write(wav_path, scaled, sr, subtype="PCM_16")
    return wav_path


def apply_pundit_loudness(wav_path: Path, cfg: dict) -> Path:
    """Normalize a synthesized WAV using the pundit's target_dbfs and optional gain_db."""
    target_dbfs = float(cfg.get("target_dbfs", DEFAULT_TARGET_DBFS))
    gain_db = float(cfg.get("gain_db", 0.0))
    return normalize_wav_loudness(wav_path, target_dbfs=target_dbfs, gain_db=gain_db)


def stitch_turns(
    turns: list[dict],
    line_paths: list[Path],
    output_mp3: Path,
) -> Path:
    """Stitch turn WAVs into an MP3 with normal pauses and ~350ms interrupt overlays."""
    combined = AudioSegment.empty()

    for idx, (turn, wav_path) in enumerate(zip(turns, line_paths)):
        clip = AudioSegment.from_wav(wav_path)
        is_interrupt = idx > 0 and bool(turn.get("interrupt", False))

        if len(combined) == 0:
            combined = clip
        elif is_interrupt:
            overlap_ms = min(INTERRUPT_OVERLAP_MS, len(combined), len(clip))
            head = combined[:-overlap_ms]
            tail_overlaid = combined[-overlap_ms:].overlay(clip[:overlap_ms])
            combined = head + tail_overlaid + clip[overlap_ms:]
        else:
            combined += clip

        # Insert pause after normal turns unless the next turn interrupts sharply.
        next_is_interrupt = (
            idx + 1 < len(turns) and bool(turns[idx + 1].get("interrupt", False))
        )
        if idx + 1 < len(turns) and not next_is_interrupt:
            pause_ms = int(turn.get("pause_after_ms", 350))
            combined += AudioSegment.silent(duration=pause_ms)

    output_mp3.parent.mkdir(parents=True, exist_ok=True)
    combined.export(output_mp3, format="mp3", bitrate="192k")
    print(f"Exported stitched debate -> {output_mp3}")
    return output_mp3


def synthesize_debate(
    pundits_path: Path = Path("pundits.yaml"),
    script_path: Path = Path("output/script.json"),
    lines_dir: Path = Path("output/lines"),
    output_mp3: Path = Path("output/henry_keane_debate.mp3"),
    speed: float = 1.0,
) -> Path:
    """Validate inputs, synthesize each turn with F5-TTS, and export final MP3."""
    pundits = load_pundits(pundits_path)
    turns = load_script(script_path)
    speakers = {turn["speaker"] for turn in turns}
    validate_speakers(speakers, pundits)

    tts_cache: dict[tuple[str | None, str | None], object] = {}
    lines_dir.mkdir(parents=True, exist_ok=True)
    line_paths: list[Path] = []

    for idx, turn in enumerate(turns, start=1):
        speaker = turn["speaker"]
        cfg = pundits[speaker]
        tts = _get_tts_for_speaker(cfg, tts_cache)
        line_path = lines_dir / f"{idx:03d}_{speaker.lower()}.wav"
        print(f"[{idx}/{len(turns)}] Synthesizing {speaker}: {turn['text']}")

        turn_speed = speed * float(cfg.get("speed_scale", 1.0))
        tts.infer(
            ref_file=str(cfg["voice_sample"]),
            ref_text=str(cfg["ref_text"]).strip(),
            gen_text=preprocess_tts_text(str(turn["text"])),
            file_wave=str(line_path),
            speed=turn_speed,
        )
        apply_pundit_loudness(line_path, cfg)
        line_paths.append(line_path)

    return stitch_turns(turns, line_paths, output_mp3)


def synthesize_quick_test(
    text: str,
    speaker: str | None = None,
    pundits_path: Path = Path("pundits.yaml"),
    output_dir: Path = Path("output"),
) -> list[Path]:
    """Render a single test sentence for one or all pundits without calling Gemini."""
    pundits = load_pundits(pundits_path)
    target_speakers = [speaker] if speaker else list(pundits.keys())
    validate_speakers(set(target_speakers), pundits)

    tts_cache: dict[tuple[str | None, str | None], object] = {}
    output_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: list[Path] = []

    for name in target_speakers:
        cfg = pundits[name]
        tts = _get_tts_for_speaker(cfg, tts_cache)
        out_path = output_dir / f"{name.lower()}_quick_test.wav"
        print(f"[Quick Test] Synthesizing {name} -> {out_path}")
        tts.infer(
            ref_file=str(cfg["voice_sample"]),
            ref_text=str(cfg["ref_text"]).strip(),
            gen_text=preprocess_tts_text(text),
            file_wave=str(out_path),
            speed=float(cfg.get("speed_scale", 1.0)),
        )
        apply_pundit_loudness(out_path, cfg)
        saved_paths.append(out_path)

    return saved_paths


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Synthesize debate audio from output/script.json using F5-TTS."
    )
    parser.add_argument(
        "--pundits",
        type=Path,
        default=Path("pundits.yaml"),
        help="Path to pundits.yaml (default: pundits.yaml)",
    )
    parser.add_argument(
        "--script",
        type=Path,
        default=Path("output/script.json"),
        help="Path to script JSON (default: output/script.json)",
    )
    parser.add_argument(
        "--lines-dir",
        type=Path,
        default=Path("output/lines"),
        help="Directory for per-turn WAV files (default: output/lines)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("output/henry_keane_debate.mp3"),
        help="Final stitched MP3 path (default: output/henry_keane_debate.mp3)",
    )
    parser.add_argument(
        "--speed",
        type=float,
        default=1.0,
        help="Speaking speed multiplier for F5-TTS (default: 1.0; lower is slower)",
    )
    args = parser.parse_args()

    try:
        synthesize_debate(
            pundits_path=args.pundits,
            script_path=args.script,
            lines_dir=args.lines_dir,
            output_mp3=args.output,
            speed=args.speed,
        )
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
