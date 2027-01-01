"""Generate a structured pundit debate script using Google GenAI."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from enum import Enum
from pathlib import Path

import yaml
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel, Field, create_model

DEFAULT_MODEL = "gemini-3.5-flash-lite"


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


def build_script_schema(speaker_names: list[str]) -> type[BaseModel]:
    """Build a Pydantic schema constraining speakers to configured pundits."""
    speaker_enum = Enum("SpeakerEnum", {name: name for name in speaker_names})

    turn_model = create_model(
        "Turn",
        speaker=(
            speaker_enum,
            Field(description="Exact pundit key from pundits.yaml."),
        ),
        text=(
            str,
            Field(
                description=(
                    "Strictly 1 to 2 punchy, conversational sentences suitable "
                    "for natural voice cloning."
                )
            ),
        ),
        pause_after_ms=(
            int,
            Field(
                ge=250,
                le=600,
                description=(
                    "Pause in milliseconds after this turn (250-600). Use longer "
                    "pauses after dramatic or rhetorical points."
                ),
            ),
        ),
        interrupt=(
            bool,
            Field(
                description=(
                    "True when this pundit cuts in sharply over the end of the "
                    "previous speaker's turn."
                )
            ),
        ),
    )

    return create_model(
        "DebateScript",
        turns=(
            list[turn_model],
            Field(description="Ordered list of back-and-forth studio debate turns."),
        ),
    )


def _format_section(title: str, data: dict) -> list[str]:
    """Render a nested pundit config dictionary into concise prompt lines."""
    lines = [f"  {title}:"]
    for field, val in data.items():
        if not val:
            continue
        if isinstance(val, list):
            lines.append(f"    - {field}: " + " | ".join(str(item) for item in val))
        elif isinstance(val, dict):
            nested = "; ".join(f"{k}: {v}" for k, v in val.items() if v)
            if nested:
                lines.append(f"    - {field}: {nested}")
        else:
            lines.append(f"    - {field}: {val}")
    return lines


def format_pundit_profile(key: str, cfg: dict) -> str:
    """Format either structured or legacy pundit definitions for the LLM prompt."""
    full_name = cfg.get("full_name", key)
    lines = [f"### Key: {key!r} | Full Name: {full_name}"]

    if "persona" in cfg and "archetype" not in cfg:
        lines.append(f"  - persona: {cfg['persona']}")
        return "\n".join(lines)

    for scalar_key in ("archetype", "career_lore"):
        if cfg.get(scalar_key):
            lines.append(f"  - {scalar_key}: {cfg[scalar_key]}")

    for section_key in (
        "voice_acting",
        "football_brain",
        "rhetoric",
        "table_dynamics",
        "storyline_hooks",
    ):
        section = cfg.get(section_key)
        if isinstance(section, dict) and section:
            lines.extend(_format_section(section_key, section))

    return "\n".join(lines)


def build_prompts(topic: str, pundits: dict[str, dict], num_turns: int) -> tuple[str, str]:
    """Create system instruction and user prompt from pundits.yaml."""
    panel_descriptions = "\n\n".join(
        format_pundit_profile(key, cfg) for key, cfg in pundits.items()
    )

    system_instruction = (
        "You are a television football studio scriptwriter crafting a sharp, "
        "authentic live broadcast debate between the following panelists:\n\n"
        f"{panel_descriptions}\n\n"
        "Rules:\n"
        "1. Keep every turn strictly 1 to 2 punchy, spoken sentences so TTS "
        "preserves each speaker's accent and cadence. Use '...' sparingly for "
        "natural dramatic pauses matching each pundit's `sentence_rhythm`, and "
        "avoid em-dashes ('—')—use commas or '...' instead.\n"
        "2. Spell out years and multi-digit numbers in words for clean TTS "
        "pronunciation (e.g., 'two thousand and six', 'twenty twenty-six').\n"
        "3. Follow each pundit's `voice_acting`, `rhetoric` (`opener_tics`, "
        "`interruption_style`, `when_interrupted`, `escalation_arc`), and "
        "`table_dynamics` (`rivalries`, `rage_triggers`, `blind_spots_and_hypocrisy`) "
        "so they sound authentic to how they speak IRL.\n"
        "4. If a studio anchor (e.g., Kate) is on the panel, have her actively "
        "cross-question and challenge both pundits with lively broadcast energy.\n"
        "5. Use `calibration_lines` as cadence and tone anchors—do not copy them verbatim.\n"
        "6. Alternate naturally with genuine disagreement, dry wit, and "
        "occasional sharp interruptions (`interrupt: true`, never on turn 1).\n"
        "7. Use `pause_after_ms` between 250 and 600 (longer after dramatic or "
        "rhetorical lines).\n"
        "8. Write plain spoken dialogue only—no stage directions, brackets, or "
        "sound-effect tags."
    )

    user_prompt = (
        f"Write a lively {num_turns}-turn studio debate on this topic:\n"
        f"{topic}\n\n"
        f"Use only these exact `speaker` keys: {', '.join(pundits.keys())}."
    )
    return system_instruction, user_prompt


def generate_debate_script(
    topic: str,
    pundits_path: Path = Path("pundits.yaml"),
    output_path: Path = Path("output/script.json"),
    num_turns: int = 10,
    model: str = DEFAULT_MODEL,
) -> list[dict]:
    """Generate a structured debate script with Gemini and save it to JSON."""
    load_dotenv()
    if not os.getenv("GEMINI_API_KEY"):
        raise RuntimeError(
            "GEMINI_API_KEY is not set. Copy .env.example to .env and add your key."
        )

    pundits = load_pundits(pundits_path)
    schema = build_script_schema(list(pundits.keys()))
    system_instruction, user_prompt = build_prompts(topic, pundits, num_turns)

    fallback_models = [model] + [
        m for m in ("gemini-2.5-flash", "gemini-3.5-flash-lite") if m != model
    ]

    client = genai.Client()
    last_exc: Exception | None = None
    response = None
    for candidate_model in fallback_models:
        for attempt in range(1, 3):
            try:
                response = client.models.generate_content(
                    model=candidate_model,
                    contents=user_prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=system_instruction,
                        response_mime_type="application/json",
                        response_schema=schema,
                    ),
                )
                break
            except Exception as exc:
                last_exc = exc
                msg = str(exc)
                is_transient = any(
                    code in msg
                    for code in ("503", "429", "UNAVAILABLE", "RESOURCE_EXHAUSTED")
                )
                if not is_transient:
                    raise
                wait_s = 2 ** attempt
                print(
                    f"Transient API error ({candidate_model}, attempt {attempt}/2): "
                    f"retrying in {wait_s}s...",
                    file=sys.stderr,
                )
                time.sleep(wait_s)
        if response is not None:
            break

    if response is None and last_exc is not None:
        raise last_exc

    parsed = schema.model_validate_json(response.text)
    turns = [turn.model_dump(mode="json") for turn in parsed.turns]
    if turns:
        turns[0]["interrupt"] = False

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(turns, f, indent=2, ensure_ascii=False)

    print(f"Generated {len(turns)} turns -> {output_path}")
    return turns


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate a structured Thierry Henry vs Roy Keane debate script."
    )
    parser.add_argument("--topic", required=True, help="Football debate topic.")
    parser.add_argument(
        "--pundits",
        type=Path,
        default=Path("pundits.yaml"),
        help="Path to pundits.yaml (default: pundits.yaml)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("output/script.json"),
        help="Output JSON path (default: output/script.json)",
    )
    parser.add_argument(
        "--turns",
        type=int,
        default=10,
        help="Target number of debate turns (default: 10)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_MODEL,
        help=f"Gemini model ID (default: {DEFAULT_MODEL})",
    )
    args = parser.parse_args()

    try:
        generate_debate_script(
            topic=args.topic,
            pundits_path=args.pundits,
            output_path=args.output,
            num_turns=args.turns,
            model=args.model,
        )
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
