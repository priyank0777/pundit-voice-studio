"""End-to-end CLI runner for AI pundit script generation and voice synthesis."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from generate_script import DEFAULT_MODEL, generate_debate_script
from synthesize_audio import synthesize_debate, synthesize_quick_test


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate and synthesize a Thierry Henry vs Roy Keane studio debate."
    )
    parser.add_argument(
        "--topic",
        type=str,
        default=None,
        help='Football topic for the debate (e.g., "Why Arsenal need a clinical number 9").',
    )
    parser.add_argument(
        "--turns",
        type=int,
        default=10,
        help="Target number of debate turns when generating a script (default: 10).",
    )
    parser.add_argument(
        "--skip-script",
        action="store_true",
        help="Skip Gemini script generation and render audio from existing output/script.json.",
    )
    parser.add_argument(
        "--test-line",
        type=str,
        default=None,
        help="Bypass Gemini and synthesize a single custom sentence for rapid voice testing.",
    )
    parser.add_argument(
        "--speaker",
        type=str,
        default=None,
        help="Optional speaker key (e.g., Thierry or Roy) for --test-line. Omit to test all.",
    )
    parser.add_argument(
        "--pundits",
        type=Path,
        default=Path("pundits.yaml"),
        help="Path to pundits.yaml (default: pundits.yaml).",
    )
    parser.add_argument(
        "--script",
        type=Path,
        default=Path("output/script.json"),
        help="Path to debate script JSON (default: output/script.json).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("output/henry_keane_debate.mp3"),
        help="Path to final stitched MP3 (default: output/henry_keane_debate.mp3).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_MODEL,
        help=f"Gemini model ID for script generation (default: {DEFAULT_MODEL}).",
    )
    parser.add_argument(
        "--speed",
        type=float,
        default=0.96,
        help="Speaking speed multiplier for F5-TTS (default: 0.96).",
    )
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    try:
        if args.test_line:
            synthesize_quick_test(
                text=args.test_line,
                speaker=args.speaker,
                pundits_path=args.pundits,
            )
            return 0

        if not args.skip_script:
            if not args.topic:
                parser.error(
                    "--topic is required unless --skip-script or --test-line is specified."
                )
            generate_debate_script(
                topic=args.topic,
                pundits_path=args.pundits,
                output_path=args.script,
                num_turns=args.turns,
                model=args.model,
            )

        synthesize_debate(
            pundits_path=args.pundits,
            script_path=args.script,
            output_mp3=args.output,
            speed=args.speed,
        )
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
