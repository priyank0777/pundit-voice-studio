"""Extract multi-URL/multi-segment audio, combine per pundit, and split into 11s chunks."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml
from tqdm import tqdm

from prepare_samples import TARGET_SAMPLE_RATE, check_dependencies, parse_timestamp

CHUNK_DURATION_SEC = 11
MIN_CHUNK_DURATION_SEC = 1.5


AUDIO_EXTENSIONS = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".webm"}


def _convert_to_wav(source_audio: Path, out_wav: Path) -> None:
    """Convert an entire local audio file into 24kHz mono PCM WAV."""
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(source_audio),
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(TARGET_SAMPLE_RATE),
        "-c:a",
        "pcm_s16le",
        str(out_wav),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def _extract_segment(
    source_audio: Path,
    start_sec: float,
    duration_sec: float,
    out_wav: Path,
) -> None:
    """Trim a segment from downloaded audio into 24kHz mono PCM WAV."""
    cmd = [
        "ffmpeg",
        "-y",
        "-ss",
        f"{start_sec:.3f}",
        "-i",
        str(source_audio),
        "-t",
        f"{duration_sec:.3f}",
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(TARGET_SAMPLE_RATE),
        "-c:a",
        "pcm_s16le",
        str(out_wav),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def _download_audio(url: str, dest_dir: Path, idx: int, yt_dlp_bin: str) -> Path:
    """Download best audio once for a YouTube URL."""
    out_template = str(dest_dir / f"src_{idx:03d}.%(ext)s")
    cmd = [yt_dlp_bin]
    if shutil.which("node"):
        cmd.extend(["--js-runtimes", "node", "--remote-components", "ejs:github"])
    cmd.extend([
        "-f",
        "bestaudio/best",
        "--no-playlist",
        "-o",
        out_template,
        url,
    ])
    subprocess.run(cmd, check=True)
    matches = list(dest_dir.glob(f"src_{idx:03d}.*"))
    if not matches:
        raise RuntimeError(f"yt-dlp produced no file for URL: {url}")
    return matches[0]


def _normalize_sources(cfg: dict) -> list[dict]:
    """Support both new `sources` list and legacy single `url` + `start_time`/`end_time`."""
    if "sources" in cfg and cfg["sources"]:
        return cfg["sources"]
    if "url" in cfg and "start_time" in cfg and "end_time" in cfg:
        return [
            {
                "url": cfg["url"],
                "segments": [
                    {"start_time": cfg["start_time"], "end_time": cfg["end_time"]}
                ],
            }
        ]
    raise ValueError("Pundit config must define 'sources' or 'url'+'start_time'+'end_time'.")


def _get_wav_duration(wav_path: Path) -> float:
    """Return WAV duration in seconds via ffprobe."""
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(wav_path),
    ]
    out = subprocess.check_output(cmd, text=True).strip()
    return float(out) if out else 0.0


def build_pundit_dataset(
    name: str,
    cfg: dict,
    datasets_root: Path,
    chunk_sec: int,
    yt_dlp_bin: str,
) -> Path:
    """Download, extract, combine, and chunk audio for a single pundit."""
    sources = _normalize_sources(cfg)
    pundit_dir = datasets_root / name.lower()
    chunks_dir = pundit_dir / "chunks"
    chunks_dir.mkdir(parents=True, exist_ok=True)

    # Clear stale chunks so re-runs stay clean.
    for old_chunk in chunks_dir.glob("*.wav"):
        old_chunk.unlink()

    combined_wav = pundit_dir / "combined.wav"

    with tempfile.TemporaryDirectory() as tmp_str:
        tmp_dir = Path(tmp_str)
        url_cache: dict[str, Path] = {}
        segment_wavs: list[Path] = []
        seg_idx = 0

        for src_idx, src in enumerate(sources):
            local_dir = src.get("local_dir")
            if local_dir:
                folder = Path(str(local_dir))
                if not folder.exists():
                    raise FileNotFoundError(f"[{name}] local_dir not found: {folder}")
                local_files = sorted(
                    p for p in folder.iterdir()
                    if p.is_file() and p.suffix.lower() in AUDIO_EXTENSIONS
                )
                if not local_files:
                    raise ValueError(f"[{name}] No audio files found in {folder}")
                for local_file in tqdm(local_files, desc=f"[{name}] Converting {folder.name}", unit="file"):
                    seg_idx += 1
                    seg_wav = tmp_dir / f"seg_{seg_idx:04d}.wav"
                    _convert_to_wav(local_file, seg_wav)
                    segment_wavs.append(seg_wav)
                continue

            url = str(src.get("url", "")).strip()
            if not url or "REPLACE_WITH_" in url:
                raise ValueError(f"[{name}] Invalid or placeholder URL: {url!r}")

            if url not in url_cache:
                print(f"[{name}] Downloading audio source {src_idx + 1}: {url}")
                url_cache[url] = _download_audio(url, tmp_dir, src_idx, yt_dlp_bin)
            source_file = url_cache[url]

            segments = src.get("segments", [])
            if not segments:
                raise ValueError(f"[{name}] No segments defined for URL: {url}")

            for seg in tqdm(segments, desc=f"[{name}] Extracting src {src_idx + 1}", unit="seg"):
                start_sec = parse_timestamp(seg["start_time"])
                end_sec = parse_timestamp(seg["end_time"])
                duration_sec = end_sec - start_sec
                if duration_sec <= 0:
                    raise ValueError(
                        f"[{name}] end_time ({seg['end_time']}) must be after start_time ({seg['start_time']})."
                    )
                seg_idx += 1
                seg_wav = tmp_dir / f"seg_{seg_idx:04d}.wav"
                _extract_segment(source_file, start_sec, duration_sec, seg_wav)
                segment_wavs.append(seg_wav)

        # Concatenate all extracted segments into combined.wav.
        concat_list = tmp_dir / "concat.txt"
        concat_list.write_text(
            "\n".join(f"file '{p.as_posix()}'" for p in segment_wavs),
            encoding="utf-8",
        )
        print(f"[{name}] Combining {len(segment_wavs)} segment(s) -> {combined_wav}")
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(concat_list),
                "-c",
                "copy",
                str(combined_wav),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

    # Split combined.wav into <= chunk_sec chunks.
    chunk_pattern = str(chunks_dir / "chunk_%04d.wav")
    print(f"[{name}] Splitting {combined_wav} into {chunk_sec}s chunks -> {chunks_dir}")
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(combined_wav),
            "-f",
            "segment",
            "-segment_time",
            str(chunk_sec),
            "-c",
            "pcm_s16le",
            chunk_pattern,
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    kept = 0
    for chunk_path in sorted(chunks_dir.glob("chunk_*.wav")):
        if _get_wav_duration(chunk_path) < MIN_CHUNK_DURATION_SEC:
            chunk_path.unlink()
        else:
            kept += 1

    print(f"[{name}] Ready: {kept} chunks in {chunks_dir}")
    return chunks_dir


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Download multi-URL/multi-segment audio, combine, and split into 11s chunks."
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
        help="Root directory for prepared datasets (default: datasets)",
    )
    parser.add_argument(
        "--pundit",
        type=str,
        default=None,
        help="Optional single pundit key to process (default: all).",
    )
    parser.add_argument(
        "--chunk-sec",
        type=int,
        default=CHUNK_DURATION_SEC,
        help=f"Target chunk length in seconds (default: {CHUNK_DURATION_SEC})",
    )
    args = parser.parse_args()

    try:
        yt_dlp_bin = check_dependencies()
        with args.config.open("r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}

        entries = data.get("pundits") or data.get("clips") or {}
        if not entries:
            raise ValueError(f"No 'pundits' or 'clips' entries found in {args.config}.")

        targets = {args.pundit: entries[args.pundit]} if args.pundit else entries
        for name, cfg in targets.items():
            build_pundit_dataset(
                name=name,
                cfg=cfg,
                datasets_root=args.datasets_dir,
                chunk_sec=args.chunk_sec,
                yt_dlp_bin=yt_dlp_bin,
            )
    except KeyError as exc:
        print(f"Error: Pundit {exc} not found in {args.config}.", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
