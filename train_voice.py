"""Prepare F5-TTS Arrow dataset and run 8GB-VRAM-safe GPU fine-tuning for a pundit."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import f5_tts
import yaml
from tqdm import tqdm


def _find_cli(name: str) -> str:
    """Resolve a CLI executable in the active Python environment."""
    exe = f"{name}.exe" if sys.platform == "win32" else name
    candidate = Path(sys.executable).parent / exe
    if candidate.exists():
        return str(candidate)
    found = shutil.which(name)
    if found:
        return found
    raise FileNotFoundError(f"Could not find {name} in PATH or {Path(sys.executable).parent}.")


def train_pundit_voice(
    pundit: str,
    datasets_root: Path = Path("datasets"),
    checkpoints_root: Path = Path("checkpoints"),
    epochs: int = 50,
    batch_size_per_gpu: int = 1600,
    grad_accumulation_steps: int = 4,
    learning_rate: float = 1e-5,
) -> Path:
    """Build F5-TTS Arrow dataset from metadata.csv and fine-tune on GPU."""
    key = pundit.lower()
    metadata_csv = datasets_root / key / "metadata.csv"
    if not metadata_csv.exists():
        raise FileNotFoundError(
            f"Metadata CSV not found: {metadata_csv}. Run transcribe_dataset.py first."
        )

    dataset_name = f"pundit_{key}"
    f5_pkg_root = Path(f5_tts.__path__[0]).resolve()
    prepare_script = f5_pkg_root / "train" / "datasets" / "prepare_csv_wavs.py"
    pretrained_vocab = f5_pkg_root / "infer" / "examples" / "vocab.txt"
    f5_data_dir = (f5_pkg_root / ".." / ".." / "data" / f"{dataset_name}_pinyin").resolve()
    f5_ckpt_dir = (f5_pkg_root / ".." / ".." / "ckpts" / dataset_name).resolve()

    print(f"[{pundit}] Building F5-TTS Arrow dataset -> {f5_data_dir}")
    subprocess.run(
        [
            sys.executable,
            str(prepare_script),
            str(metadata_csv.resolve()),
            str(f5_data_dir),
            "--pretrain",
        ],
        check=True,
    )

    if pretrained_vocab.exists():
        shutil.copy2(pretrained_vocab, f5_data_dir / "vocab.txt")

    finetune_cli = _find_cli("f5-tts_finetune-cli")
    print(
        f"[{pundit}] Starting F5-TTS GPU fine-tuning "
        f"(epochs={epochs}, batch_frames={batch_size_per_gpu}, "
        f"grad_accum={grad_accumulation_steps}, 8-bit AdamW)..."
    )
    sitecustomize_code = (
        "import soundfile as sf, torch, torchaudio\n"
        "_orig_load, _orig_save = torchaudio.load, torchaudio.save\n"
        "def _safe_load(uri, frame_offset=0, num_frames=-1, normalize=True, channels_first=True, **kw):\n"
        "    try:\n"
        "        return _orig_load(uri, frame_offset=frame_offset, num_frames=num_frames, normalize=normalize, channels_first=channels_first, **kw)\n"
        "    except Exception:\n"
        "        data, sr = sf.read(uri, start=frame_offset, frames=num_frames, dtype='float32' if normalize else 'int16', always_2d=True)\n"
        "        return torch.from_numpy(data.T.copy() if channels_first else data.copy()), sr\n"
        "def _safe_save(uri, src, sample_rate, channels_first=True, **kw):\n"
        "    try:\n"
        "        return _orig_save(uri, src, sample_rate, channels_first=channels_first, **kw)\n"
        "    except Exception:\n"
        "        arr = src.detach().cpu().numpy()\n"
        "        sf.write(uri, arr.T if (channels_first and arr.ndim == 2) else arr, sample_rate)\n"
        "torchaudio.load, torchaudio.save = _safe_load, _safe_save\n"
    )
    with tempfile.TemporaryDirectory() as patch_dir:
        (Path(patch_dir) / "sitecustomize.py").write_text(sitecustomize_code, encoding="utf-8")
        env = os.environ.copy()
        env["PYTHONPATH"] = patch_dir + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        subprocess.run(
            [
                finetune_cli,
                "--exp_name",
                "F5TTS_v1_Base",
                "--dataset_name",
                dataset_name,
                "--finetune",
                "--bnb_optimizer",
                "--batch_size_type",
                "frame",
                "--batch_size_per_gpu",
                str(batch_size_per_gpu),
                "--grad_accumulation_steps",
                str(grad_accumulation_steps),
                "--epochs",
                str(epochs),
                "--learning_rate",
                str(learning_rate),
            ],
            check=True,
            env=env,
        )

    out_ckpt_dir = checkpoints_root / key
    out_ckpt_dir.mkdir(parents=True, exist_ok=True)
    if f5_ckpt_dir.exists():
        for ckpt in f5_ckpt_dir.glob("*.pt"):
            shutil.copy2(ckpt, out_ckpt_dir / ckpt.name)
        for ckpt in f5_ckpt_dir.glob("*.safetensors"):
            shutil.copy2(ckpt, out_ckpt_dir / ckpt.name)
    vocab_src = f5_data_dir / "vocab.txt"
    if vocab_src.exists():
        shutil.copy2(vocab_src, out_ckpt_dir / "vocab.txt")

    print(f"[{pundit}] Training complete! Checkpoints saved in {out_ckpt_dir}")
    return out_ckpt_dir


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
        description="Prepare F5-TTS dataset and fine-tune a pundit voice on GPU."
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
        "--checkpoints-dir",
        type=Path,
        default=Path("checkpoints"),
        help="Workspace directory to copy trained checkpoints (default: checkpoints)",
    )
    parser.add_argument("--epochs", type=int, default=50, help="Training epochs (default: 50)")
    parser.add_argument(
        "--batch-size-per-gpu",
        type=int,
        default=1600,
        help="Frame batch size per GPU (default: 1600 for 8GB VRAM)",
    )
    parser.add_argument(
        "--grad-accumulation-steps",
        type=int,
        default=4,
        help="Gradient accumulation steps (default: 4)",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=1e-5,
        help="Fine-tuning learning rate (default: 1e-5)",
    )
    args = parser.parse_args()

    try:
        targets = _resolve_pundits(args.pundit, args.config)
        for name in tqdm(targets, desc="Training pundits", unit="pundit"):
            train_pundit_voice(
                pundit=name,
                datasets_root=args.datasets_dir,
                checkpoints_root=args.checkpoints_dir,
                epochs=args.epochs,
                batch_size_per_gpu=args.batch_size_per_gpu,
                grad_accumulation_steps=args.grad_accumulation_steps,
                learning_rate=args.learning_rate,
            )
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
