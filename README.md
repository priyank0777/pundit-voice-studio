---
title: Pundit Voice Studio
emoji: 🎙️
colorFrom: red
colorTo: yellow
sdk: gradio
app_file: app.py
pinned: false
---

# 🎙️ Pundit Voice Studio

Modular AI football studio debate generator powered by **Google Gemini** (persona-driven scriptwriting) and **F5-TTS** (zero-shot voice cloning & local GPU fine-tuning).

Built to scale across any number of panelists via `pundits.yaml` and `clips_sources.yaml`—currently configured with **Thierry Henry** and **Roy Keane**, and ready for additional pundits with a single config entry.

## Key Features
- **Extensible Multi-Pundit Panel (`pundits.yaml`)**: Define rich character bibles per panelist (`archetype`, `voice_acting`, `football_brain`, `rhetoric`, `table_dynamics`, `storyline_hooks`) plus optional fine-tuned `ckpt_file` / `vocab_file`.
- **Multi-Source Dataset & Whisper Pipeline**: Combine local audio folders (`local_dir`) and multiple YouTube URLs/timestamps per pundit, split into 11s chunks, auto-transcribe locally with **Whisper** on CUDA, and fine-tune F5-TTS on an 8 GB VRAM GPU.
- **Broadcast-Style Stitching**: Synthesizes per-turn WAVs with configurable `--speed`, per-pundit loudness normalization, natural pauses (`250–600ms`), and `~350ms` interruption overlaps into a 192 kbps MP3.
- **Web UI & API (`app.py`)**: Gradio interface compatible with Hugging Face Spaces ZeroGPU, exposing `/run_debate` and `/run_quick_line` API endpoints.

---

## Target Environment
- **OS**: Windows 11 (or Linux / Hugging Face Spaces)
- **GPU**: NVIDIA RTX 4070 Laptop GPU (8 GB VRAM) with CUDA 12.8
  - **Inference**: ~2.0 GB VRAM
  - **Fine-tuning**: ~3.5–6.5 GB VRAM using 8-bit AdamW (`--bnb_optimizer`) and frame batching
- **Audio Guardrails**:
  - Keep zero-shot reference clips (`samples/<pundit>.wav`) under **12 seconds** (e.g., 8–10s + `0.8s` trailing silence) with an exact matching `ref_text` in `pundits.yaml` so F5-TTS preserves natural speaking speed and skips loading Whisper at inference time.
  - Keep training chunks at **≤ 11 seconds** (`prepare_dataset.py` handles this automatically).

---

## Setup (Windows 11 + CUDA 12.8)

1. **Create and activate a virtual environment**:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

2. **Install PyTorch with CUDA 12.8 support first**:
   ```powershell
   pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128
   ```

3. **Install project dependencies**:
   ```powershell
   pip install -r requirements.txt
   ```

4. **Ensure `ffmpeg` is on `PATH`**:
   ```powershell
   ffmpeg -version
   ```
   (`yt-dlp`, `pydub`, and `prepare_dataset.py` rely on `ffmpeg` / `ffprobe`.)

5. **Configure your Gemini API key**:
   ```powershell
   Copy-Item .env.example .env
   ```
   Edit `.env` and set `GEMINI_API_KEY`.

---

## Adding & Training a New Pundit

1. **Add their character profile in `pundits.yaml`**:
   Add a new entry under `pundits:` with `voice_sample`, `ref_text`, and their persona/rhetoric fields.

2. **Add their audio sources in `clips_sources.yaml`**:
   Under `pundits.<Name>.sources`, you can mix local folders and multiple YouTube URLs/segments:
   ```yaml
   pundits:
     NewPundit:
       sources:
         - local_dir: "samples/newpundit_raw"
         - url: "https://www.youtube.com/watch?v=VIDEO_ID"
           segments:
             - { start_time: "00:01:10", end_time: "00:04:30" }
             - { start_time: "00:10:00", end_time: "00:15:20" }
   ```

3. **Run the dataset → Whisper → GPU training pipeline** (runs for all pundits by default, or pass `--pundit <Name>`):
   ```powershell
   .\.venv\Scripts\python.exe prepare_dataset.py; if ($?) { .\.venv\Scripts\python.exe transcribe_dataset.py }; if ($?) { .\.venv\Scripts\python.exe train_voice.py }
   ```
   - `prepare_dataset.py` extracts, combines, and splits audio into `datasets/<pundit>/chunks/`.
   - `transcribe_dataset.py` transcribes chunks locally with Whisper (`openai/whisper-small` on CUDA) into `datasets/<pundit>/metadata.csv`.
   - `train_voice.py` builds the Arrow dataset and fine-tunes F5-TTS, saving checkpoints under `checkpoints/<pundit>/`.

4. **Link the trained checkpoint (optional)**:
   Add `ckpt_file` and `vocab_file` under the pundit in `pundits.yaml` (if omitted, `synthesize_audio.py` falls back to base F5-TTS zero-shot cloning):
   ```yaml
   ckpt_file: "checkpoints/<pundit>/model_last.pt"
   vocab_file: "checkpoints/<pundit>/vocab.txt"
   ```

---

## Generating Debates (CLI)

### Quick Voice Test (No Gemini Call)
```powershell
.\.venv\Scripts\python.exe main.py --test-line "Listen, at the end of the day, you have to score the big chances."
.\.venv\Scripts\python.exe main.py --test-line "That's his job. Absolute nonsense." --speaker Roy
```

### Full Debate Generation & Synthesis
```powershell
.\.venv\Scripts\python.exe main.py --topic "FIFA World Cup 2026: tactics vs mentality" --turns 12 --model gemini-2.5-flash
```
- Script is saved to `output/script.json`.
- Per-turn WAVs are saved to `output/lines/`.
- Final stitched MP3 is saved to `output/henry_keane_debate.mp3`.

### Re-render Existing Script (with Custom Speaking Speed)
```powershell
.\.venv\Scripts\python.exe synthesize_audio.py --speed 0.92
```

---

## Gradio Web UI & Hugging Face Space
Run the Gradio app locally:
```powershell
.\.venv\Scripts\python.exe app.py
```
Live Space: https://proudsoda-pundit-voice-studio.hf.space (exposes `/run_debate` and `/run_quick_line` via Gradio API / `gradio_client`).
