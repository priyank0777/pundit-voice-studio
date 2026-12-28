"""Download and trim reference audio clips for F5-TTS voice cloning."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

TRAILING_SILENCE_SEC = 0.8
MAX_TOTAL_DURATION_SEC = 12.0
TARGET_SAMPLE_RATE = 24000


def parse_timestamp(value: str | int | float) -> float:
    """Convert HH:MM:SS, MM:SS, or numeric seconds into float seconds."""
    if isinstance(value, (int, float)):
        return float(value)
    parts = [float(p) for p in str(value).strip().split(":")]
    if len(parts) == 1:
        return parts[0]
    if len(parts) == 2:
        return parts[0] * 60 + parts[1]
    if len(parts) == 3:
        return parts[0] * 3600 + parts[1] * 60 + parts[2]
    raise ValueError(f"Invalid timestamp format: {value!r}")


def resolve_yt_dlp() -> str | None:
    """Find yt-dlp on PATH or inside the active Python environment's Scripts/bin dir."""
    found = shutil.which("yt-dlp")
    if found:
        return found
    exe_name = "yt-dlp.exe" if sys.platform == "win32" else "yt-dlp"
    venv_candidate = Path(sys.executable).parent / exe_name
    return str(venv_candidate) if venv_candidate.exists() else None


def check_dependencies() -> str:
    """Ensure yt-dlp and ffmpeg are installed and return the resolved yt-dlp path."""
    yt_dlp_path = resolve_yt_dlp()
    missing: list[str] = []
    if yt_dlp_path is None:
        missing.append("yt-dlp")
    if shutil.which("ffmpeg") is None:
        missing.append("ffmpeg")
    if missing:
        raise RuntimeError(
            f"Missing required CLI tool(s) on PATH: {', '.join(missing)}. "
            "Install them and ensure they are accessible from your terminal."
        )
    return yt_dlp_path


def process_clip(name: str, cfg: dict, output_dir: Path, yt_dlp_bin: str = "yt-dlp") -> Path:
    """Download a clip with yt-dlp and trim/pad it into a mono 24kHz PCM WAV."""
    url = str(cfg.get("url", "")).strip()
    if not url or "REPLACE_WITH_" in url:
        raise ValueError(
            f"[{name}] Invalid or placeholder URL in clips_sources.yaml: {url!r}"
        )

    start_sec = parse_timestamp(cfg["start_time"])
    end_sec = parse_timestamp(cfg["end_time"])
    duration_sec = end_sec - start_sec
    if duration_sec <= 0:
        raise ValueError(
            f"[{name}] end_time ({cfg['end_time']}) must be after start_time ({cfg['start_time']})."
        )

    total_duration = duration_sec + TRAILING_SILENCE_SEC
    if total_duration > MAX_TOTAL_DURATION_SEC:
        print(
            f"Warning [{name}]: clip ({duration_sec:.2f}s) + {TRAILING_SILENCE_SEC}s silence = "
            f"{total_duration:.2f}s exceeds the recommended {MAX_TOTAL_DURATION_SEC}s limit.",
            file=sys.stderr,
        )

    output_name = cfg.get("output_name", f"{name.lower()}.wav")
    output_path = output_dir / output_name
    output_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_template = str(Path(tmp_dir) / "source.%(ext)s")
        yt_cmd = [yt_dlp_bin]
        if shutil.which("node"):
            yt_cmd.extend(["--js-runtimes", "node", "--remote-components", "ejs:github"])
        yt_cmd.extend([
            "-f",
            "bestaudio/best",
            "--no-playlist",
            "-o",
            tmp_template,
            url,
        ])
        print(f"[{name}] Downloading audio from {url}...")
        subprocess.run(yt_cmd, check=True)

        downloaded = list(Path(tmp_dir).glob("source.*"))
        if not downloaded:
            raise RuntimeError(f"[{name}] yt-dlp did not produce an audio file.")

        ffmpeg_cmd = [
            "ffmpeg",
            "-y",
            "-ss",
            f"{start_sec:.3f}",
            "-i",
            str(downloaded[0]),
            "-t",
            f"{duration_sec:.3f}",
            "-vn",
            "-ac",
            "1",
            "-ar",
            str(TARGET_SAMPLE_RATE),
            "-c:a",
            "pcm_s16le",
            "-af",
            f"apad=pad_dur={TRAILING_SILENCE_SEC}",
            str(output_path),
        ]
        print(
            f"[{name}] Trimming {duration_sec:.2f}s -> mono {TARGET_SAMPLE_RATE}Hz PCM WAV "
            f"(+{TRAILING_SILENCE_SEC}s trailing silence)..."
        )
        subprocess.run(ffmpeg_cmd, check=True)

    print(f"[{name}] Saved reference clip: {output_path}")
    return output_path


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Download and prepare mono 24kHz WAV reference clips for F5-TTS."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("clips_sources.yaml"),
        help="Path to clips_sources.yaml (default: clips_sources.yaml)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("samples"),
        help="Directory to write processed .wav files (default: samples)",
    )
    parser.add_argument(
        "--pundit",
        type=str,
        default=None,
        help="Optional single pundit key from clips_sources.yaml to process.",
    )
    args = parser.parse_args()

    try:
        yt_dlp_bin = check_dependencies()
        with args.config.open("r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}

        clips = data.get("clips", {})
        if not clips:
            raise ValueError(f"No entries found under 'clips' in {args.config}.")

        targets = (
            {args.pundit: clips[args.pundit]}
            if args.pundit
            else clips
        )
        for name, cfg in targets.items():
            process_clip(name, cfg, args.output_dir, yt_dlp_bin=yt_dlp_bin)

    except KeyError as exc:
        print(f"Error: Pundit {exc} not found in {args.config}.", file=sys.stderr)
        return 1
    except (ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
