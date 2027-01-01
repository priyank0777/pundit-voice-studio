"""Gradio web UI for Pundit Voice Studio (compatible with Hugging Face ZeroGPU)."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import gradio as gr

try:
    import spaces
except ImportError:  # Local runs without the Hugging Face `spaces` package
    spaces = None

from generate_script import generate_debate_script
from synthesize_audio import (
    _get_tts_for_speaker,
    apply_pundit_loudness,
    load_pundits,
    preprocess_tts_text,
    stitch_turns,
    validate_speakers,
)

PUNDITS_PATH = Path("pundits.yaml")
_TTS_CACHE: dict[tuple[str | None, str | None], object] = {}


def _gpu_task(duration: int = 120):
    """Apply @spaces.GPU when running on Hugging Face Spaces ZeroGPU."""
    if spaces is not None:
        return spaces.GPU(duration=duration)
    return lambda fn: fn


@_gpu_task(duration=120)
def _synthesize_turns_on_gpu(turns: list[dict]) -> str:
    """Synthesize all debate turns with F5-TTS on GPU and return stitched MP3 path."""
    pundits = load_pundits(PUNDITS_PATH)
    speakers = {turn["speaker"] for turn in turns}
    validate_speakers(speakers, pundits)

    tmp_dir = Path(tempfile.mkdtemp(prefix="pundit_debate_"))
    lines_dir = tmp_dir / "lines"
    lines_dir.mkdir(parents=True, exist_ok=True)
    line_paths: list[Path] = []

    for idx, turn in enumerate(turns, start=1):
        speaker = turn["speaker"]
        cfg = pundits[speaker]
        tts = _get_tts_for_speaker(cfg, _TTS_CACHE)
        line_path = lines_dir / f"{idx:03d}_{speaker.lower()}.wav"
        tts.infer(
            ref_file=str(cfg["voice_sample"]),
            ref_text=str(cfg["ref_text"]).strip(),
            gen_text=preprocess_tts_text(str(turn["text"])),
            file_wave=str(line_path),
            speed=0.96 * float(cfg.get("speed_scale", 1.0)),
        )
        apply_pundit_loudness(line_path, cfg)
        line_paths.append(line_path)

    output_mp3 = tmp_dir / "henry_keane_debate.mp3"
    stitch_turns(turns, line_paths, output_mp3)
    return str(output_mp3)


@_gpu_task(duration=60)
def _synthesize_single_line_on_gpu(text: str, speaker: str) -> str:
    """Synthesize a single test line for one speaker on GPU."""
    pundits = load_pundits(PUNDITS_PATH)
    validate_speakers({speaker}, pundits)

    tmp_dir = Path(tempfile.mkdtemp(prefix="pundit_test_"))
    out_path = tmp_dir / f"{speaker.lower()}_test.wav"
    cfg = pundits[speaker]
    tts = _get_tts_for_speaker(cfg, _TTS_CACHE)
    tts.infer(
        ref_file=str(cfg["voice_sample"]),
        ref_text=str(cfg["ref_text"]).strip(),
        gen_text=preprocess_tts_text(text),
        file_wave=str(out_path),
        speed=0.96 * float(cfg.get("speed_scale", 1.0)),
    )
    apply_pundit_loudness(out_path, cfg)
    return str(out_path)


def _format_transcript_md(turns: list[dict]) -> str:
    """Format debate turns as readable Markdown."""
    return "\n\n".join(
        f"**{t['speaker']}**{' *(interrupts)*' if t.get('interrupt') else ''}: {t['text']}"
        for t in turns
    )


def run_debate(topic: str, num_turns: int, model: str) -> tuple[str | None, str]:
    """Generate a debate script with Gemini and synthesize audio with F5-TTS."""
    topic = (topic or "").strip()
    if not topic:
        raise gr.Error("Please enter a football debate topic.")
    if not os.getenv("GEMINI_API_KEY"):
        raise gr.Error(
            "GEMINI_API_KEY is not set. Add it in Space Settings -> Secrets."
        )

    with tempfile.TemporaryDirectory() as tmp_dir:
        script_path = Path(tmp_dir) / "script.json"
        turns = generate_debate_script(
            topic=topic,
            pundits_path=PUNDITS_PATH,
            output_path=script_path,
            num_turns=int(num_turns),
            model=model,
        )

    mp3_path = _synthesize_turns_on_gpu(turns)
    return mp3_path, _format_transcript_md(turns)


def synthesize_script(script_json: str) -> tuple[str | None, str]:
    """Synthesize a pre-written JSON script directly on GPU without calling Gemini."""
    raw = (script_json or "").strip()
    if not raw:
        raise gr.Error("Please provide a non-empty JSON script.")
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise gr.Error(f"Invalid JSON: {exc}") from exc

    if isinstance(data, dict) and "turns" in data:
        data = data["turns"]
    if not isinstance(data, list) or not data:
        raise gr.Error("Script JSON must be a non-empty list of turn objects (or {'turns': [...]}).")

    for idx, turn in enumerate(data, start=1):
        if not isinstance(turn, dict) or not turn.get("speaker") or not turn.get("text"):
            raise gr.Error(f"Turn {idx} must be an object with non-empty 'speaker' and 'text'.")

    mp3_path = _synthesize_turns_on_gpu(data)
    return mp3_path, _format_transcript_md(data)


def run_quick_line(text: str, speaker: str) -> str:
    """Synthesize a single custom line without calling Gemini."""
    text = (text or "").strip()
    if not text:
        raise gr.Error("Please enter a line of dialogue.")
    return _synthesize_single_line_on_gpu(text, speaker)


pundit_keys = list(load_pundits(PUNDITS_PATH).keys())

with gr.Blocks(title="Pundit Voice Studio") as demo:
    gr.Markdown(
        "# 🎙️ Pundit Voice Studio (Kate Abdo, Thierry Henry, Roy Keane & Zlatan Ibrahimovic)\n"
        "Generate a live football studio debate script with **Gemini** and "
        "synthesize cloned voices with **F5-TTS**."
    )

    with gr.Tab("Full Studio Debate"):
        topic_input = gr.Textbox(
            label="Debate Topic",
            value="Why Arsenal need a clinical number 9",
            placeholder="Enter any football topic...",
        )
        with gr.Row():
            turns_slider = gr.Slider(
                minimum=4,
                maximum=22,
                step=1,
                value=8,
                label="Number of Turns (8 ≈ 50s, 20 ≈ 2.5 min)",
            )
            model_dropdown = gr.Dropdown(
                choices=["gemini-2.5-flash", "gemini-3.5-flash-lite"],
                value="gemini-2.5-flash",
                label="Gemini Model",
            )
        generate_btn = gr.Button("Generate Debate Audio", variant="primary")
        debate_audio = gr.Audio(label="Generated Debate (MP3)", type="filepath")
        debate_transcript = gr.Markdown(label="Generated Script")

        generate_btn.click(
            fn=run_debate,
            inputs=[topic_input, turns_slider, model_dropdown],
            outputs=[debate_audio, debate_transcript],
        )

    with gr.Tab("Quick Voice Test (No Gemini)"):
        test_speaker = gr.Dropdown(
            choices=pundit_keys,
            value=pundit_keys[0],
            label="Speaker",
        )
        test_text = gr.Textbox(
            label="Line to Speak",
            value="Listen, at the end of the day, you have to score the big chances.",
        )
        test_btn = gr.Button("Synthesize Line", variant="primary")
        test_audio = gr.Audio(label="Synthesized Clip (WAV)", type="filepath")

        test_btn.click(
            fn=run_quick_line,
            inputs=[test_text, test_speaker],
            outputs=[test_audio],
        )

    with gr.Tab("Synthesize Custom Script (API / Bot)"):
        script_input = gr.Textbox(
            label="Script JSON (list of turns or {'turns': [...]})",
            lines=10,
            value='[{"speaker": "Kate", "text": "Welcome back to the studio.", "pause_after_ms": 400, "interrupt": false}]',
        )
        synth_btn = gr.Button("Synthesize Script JSON", variant="primary")
        custom_audio = gr.Audio(label="Synthesized Debate (MP3)", type="filepath")
        custom_transcript = gr.Markdown(label="Script Preview")

        synth_btn.click(
            fn=synthesize_script,
            inputs=[script_input],
            outputs=[custom_audio, custom_transcript],
            api_name="synthesize_script",
        )

if __name__ == "__main__":
    demo.launch()
