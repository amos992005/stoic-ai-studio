#!/usr/bin/env python3
"""
Find out what Microsoft's speech endpoint will accept *from this machine*.

``edge-tts`` talks to an undocumented endpoint that periodically changes how it
authenticates (``Sec-MS-GEC``) and which request shapes it tolerates. When it
starts answering with ``NoAudioReceived`` — no error, no audio, just an empty
turn — the useful question is not "is the network up" but "which of these
request shapes still produces a byte of audio".

This script asks that question directly. It opens a short synthesis for each
combination of (boundary mode, rate argument, voice) and records the outcome,
then writes a table. It is deliberately not part of the render gate: it is the
tool you reach for when the gate fails, and the first line of the table is the
configuration the pipeline should use.

    python scripts/tts_doctor.py            # write outputs/tts_doctor.md
    python scripts/tts_doctor.py --fast     # fewer variants
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import traceback
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

try:
    import edge_tts
except Exception as exc:  # pragma: no cover - only when deps are missing
    print(f"edge-tts is not importable: {exc}")
    raise SystemExit(1)

from scripts.episodes import EPISODES  # noqa: E402

REPORT = ROOT / "outputs" / "tts_doctor.md"

#: One short sentence is enough: the failure mode is total (an empty turn), not
#: partial, so there is nothing to learn from a longer passage except latency.
PROBE_TEXT = "Five billion decisions every second."


async def probe(label: str, voice: str, boundary: str, rate: str | None) -> Dict[str, Any]:
    """Synthesise the probe sentence once and describe what came back."""
    kwargs: Dict[str, Any] = {"boundary": boundary}
    if rate is not None:
        kwargs["rate"] = rate
    audio = 0
    words = 0
    error = ""
    try:
        communicate = edge_tts.Communicate(PROBE_TEXT, voice, **kwargs)
        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                audio += len(chunk.get("data") or b"")
            elif chunk["type"] == "WordBoundary":
                words += 1
    except Exception as exc:  # keep going: the next variant may work
        error = f"{type(exc).__name__}: {exc}"
        if not str(error).strip().split(": ", 1)[-1]:
            error = f"{type(exc).__name__}"
        detail = traceback.format_exc(limit=2).strip().splitlines()[-1]
        if detail not in error:
            error = f"{error} [{detail}]"
    return {
        "label": label,
        "voice": voice,
        "boundary": boundary,
        "rate": rate or "(default)",
        "audio_bytes": audio,
        "word_events": words,
        "ok": audio > 0 and (boundary == "SentenceBoundary" or words > 0),
        "error": error,
    }


def variants(fast: bool) -> List[tuple]:
    plan = EPISODES["ep01"]
    voice = plan["voice"]
    rows = [
        # The pipeline's shape. If this is the only failing row, the problem is
        # word-level metadata; if everything fails, it is authentication.
        ("pipeline: word boundary + rate", voice, "WordBoundary", "+10%"),
        # The v1 shape, which rendered successfully in this repository before.
        ("v1 shape: sentence boundary", voice, "SentenceBoundary", "+10%"),
        # No rate argument at all: some deployments dislike the prosody tags.
        ("word boundary, no rate", voice, "WordBoundary", None),
        # A different voice isolates "this voice was withdrawn" from "auth is broken".
        ("other voice, word boundary", "en-US-GuyNeural", "WordBoundary", "+10%"),
        # Multilingual voices route to a different deployment; so does the plain one.
        ("plain voice, word boundary", "en-US-AriaNeural", "WordBoundary", "+10%"),
    ]
    if fast:
        rows = rows[:2]
    return rows


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fast", action="store_true", help="probe two shapes only")
    parser.add_argument("--out", type=Path, default=REPORT)
    args = parser.parse_args(argv)

    print(f"edge-tts {getattr(edge_tts, '__version__', '?')}"
          f" · probing {len(variants(args.fast))} request shapes")

    results = []
    for label, voice, boundary, rate in variants(args.fast):
        row = asyncio.run(probe(label, voice, boundary, rate))
        results.append(row)
        verdict = "AUDIO" if row["ok"] else ("EMPTY" if not row["error"] else "ERROR")
        print(f"  {verdict:5s} {label:32s} {row['audio_bytes']:>7d} bytes"
              f" {row['word_events']:>3d} words" + (f" — {row['error']}" if row["error"] else ""))

    working = [r for r in results if r["ok"]]
    lines = ["# edge-tts doctor", ""]
    if working:
        lines += [f"{len(working)} of {len(results)} request shapes produced audio.", ""]
    else:
        lines += [
            "**No request shape produced audio.** The endpoint accepted the",
            "connection and returned an empty turn for every variant, which points",
            "at authentication (the `Sec-MS-GEC` token) or at the caller being",
            "blocked — not at the SSML or the voice.",
            "",
        ]
    lines += [
        "| shape | voice | boundary | rate | audio | word events | result |",
        "|---|---|---|---|---|---|---|",
    ]
    for row in results:
        outcome = "ok" if row["ok"] else ("empty turn" if not row["error"] else "error")
        lines.append(
            f"| {row['label']} | `{row['voice']}` | {row['boundary']} | {row['rate']} "
            f"| {row['audio_bytes']} B | {row['word_events']} | {outcome} |")
    errors = [r for r in results if r["error"]]
    if errors:
        lines += ["", "## errors", ""]
        lines += [f"- **{r['label']}**: `{r['error']}`" for r in errors]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {args.out.relative_to(ROOT)}")
    return 0 if working else 1


if __name__ == "__main__":
    raise SystemExit(main())
