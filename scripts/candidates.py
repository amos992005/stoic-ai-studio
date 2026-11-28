#!/usr/bin/env python3
"""
The hook-and-pacing candidates an episode is chosen from.

An episode is not one video, it is a *bet* on what holds a viewer: an opening
line, a cut rhythm, and the visuals under them. Those are the three levers that
move retention, and they are cheap to vary — one is a string, one is a number,
one is a list of shot kinds.

So they are modelled as data here, three candidates per episode, and
``scripts/arena_select.py`` renders stills of each and scores them. The winner
is written to ``episode_candidates.winner.json``; everything downstream — the
voiceover, the timing module, the composition — reads only the winner.

Two rules make this cheap enough to run on every render:

* the *hook* text is a field, so scoring it needs no audio at all;
* the *shots* are references to components, so a still can render any
  candidate without a branch in the scene code.

Nothing in here knows about rendering; it only describes what to render.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
WINNER_PATH = ROOT / "remotion" / "public" / "episode_candidates.winner.json"

#: The CTA every candidate ends on. The closer is the series' promise, not a
#: variable: changing it changes the product, not the test.
CTA_TEXT = "Follow for how the world actually works."

#: Words that open the reel, per candidate. The hook is the first thing said
#: and the first thing on screen, so it is the thing being selected.
CANDIDATES: Dict[str, Dict[str, Any]] = {
    "ep01": {
        "A": {
            "id": "A",
            "name": "Curiosity shock",
            "hook": "Your CPU makes 5 BILLION decisions before you blink.",
            "hook_spoken": "Your CPU makes five billion decisions before you blink.",
            "hook_style": "aggressive-curiosity",
            # The headline the still renders. Kept short because it is set in
            # Anton at display size: 24 characters is about three lines at
            # 1080 px, which is the most a hook can be and still be read in a
            # second.
            "headline": ["YOUR CPU", "MAKES 5", "BILLION"],
            #: Seconds per cut. 1.8 s is the "rapid" tier: fast enough to feel
            #: edited, slow enough that a 3-word shot is still legible.
            "cut_seconds": 1.8,
            "script": (
                "Your CPU makes five billion decisions before you blink. "
                "Five gigahertz means five billion ticks every second. "
                "Every tick: fetch, decode, execute, all inside one clock cycle. "
                "Fetch. Decode. Execute. "
                "Not magic, just timing. "
                "Follow for how the world actually works."
            ),
            #: Shot kinds, in order. Repeats are intentional: a fast cut needs
            #: fewer distinct ideas than a slow one.
            "shots": [
                "hook-number", "circuit-zoom", "clock-wave", "ghz-meter",
                "pipeline-spine", "stage-decode", "stage-execute", "outro-cta",
            ],
        },
        "B": {
            "id": "B",
            "name": "Hardware zoom",
            "hook": "Inside a 5 GHz silicon brain.",
            #: Screen text can drop the article; the spoken line cannot.
            "hook_spoken": "Inside a five gigahertz silicon brain.",
            "hook_style": "visual-first-hardware",
            "headline": ["INSIDE A", "5 GHz", "SILICON BRAIN"],
            "cut_seconds": 2.0,
            "script": (
                "Inside a five gigahertz silicon brain. "
                "Five billion clock ticks every second, each one doing work. "
                "Each tick: fetch the instruction, decode what it means, execute it. "
                "Fetch. Decode. Execute. "
                "Not magic, just timing. "
                "Follow for how the world actually works."
            ),
            "shots": [
                "circuit-zoom", "die-closeup", "clock-wave", "ghz-meter",
                "pipeline-spine", "stage-fetch", "stage-decode", "outro-cta",
            ],
        },
        "C": {
            "id": "C",
            "name": "Then vs now",
            "hook": "1995 vs 2026: how 5 GHz actually works.",
            "hook_spoken": "1995: one hundred megahertz. 2026: five gigahertz.",
            "hook_style": "contrast-then-now",
            "headline": ["1995 vs 2026", "THREE STEPS", "50x FASTER"],
            "cut_seconds": 1.5,
            "script": (
                "1995: one hundred megahertz. "
                "2026: five gigahertz. "
                "Fifty times faster, same three steps. "
                "Fetch the instruction, decode what it means, execute it. "
                "Fetch. Decode. Execute. "
                "More transistors, same rhythm, same clock. "
                "Not magic, just timing. "
                "Follow for how the world actually works."
            ),
            "shots": [
                "split-1995-2026", "clock-wave", "ghz-meter", "pipeline-spine",
                "stage-fetch", "stage-decode", "stage-execute", "outro-cta",
            ],
        },
    },
}


def get(episode_id: str) -> Dict[str, Dict[str, Any]]:
    """All candidates for an episode, keyed by id, or a clear error."""
    try:
        return CANDIDATES[episode_id]
    except KeyError:
        known = ", ".join(sorted(CANDIDATES))
        raise SystemExit(
            f"no arena candidates for {episode_id!r} (have: {known})") from None


def full_script(candidate: Dict[str, Any]) -> str:
    """
    The script that gets spoken: the candidate's hook, then its body.

    A candidate's ``script`` already opens with its hook — this exists so a
    caller can be explicit about which text is the hook, and so the two can be
    asserted equal rather than assumed.
    """
    return str(candidate["script"]).strip()


def words(candidate: Dict[str, Any]) -> List[str]:
    return full_script(candidate).split()


def spoken_hook(candidate: Dict[str, Any]) -> str:
    """The hook as it is *said*: numerals spelled out, articles intact."""
    return str(candidate.get("hook_spoken") or candidate["hook"])


def write_winner(candidate: Dict[str, Any], scores: Dict[str, Any] | None = None) -> Path:
    """
    Record the winning candidate where every other stage can read it.

    The composition and the audio stage both resolve their script from this
    file, so "the winner" cannot mean different things to different stages —
    the failure mode would be a reel whose captions describe a script nobody
    spoke.
    """
    from datetime import datetime, timezone

    payload = {
        "episode": "ep01" if candidate["id"] in CANDIDATES.get("ep01", {}) else "?",
        "winner": candidate["id"],
        "id": candidate["id"],
        "name": candidate["name"],
        "hook": candidate["hook"],
        "hook_style": candidate["hook_style"],
        "headline": candidate["headline"],
        "cut_seconds": candidate["cut_seconds"],
        "script": full_script(candidate),
        "word_count": len(words(candidate)),
        "shots": candidate["shots"],
        "chosen_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "scores": scores or {},
    }
    # The episode id is what the caller asked for; keep it verbatim.
    if scores and scores.get("episode"):
        payload["episode"] = scores["episode"]
    WINNER_PATH.parent.mkdir(parents=True, exist_ok=True)
    WINNER_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return WINNER_PATH


def load_winner(episode_id: str) -> Dict[str, Any]:
    """The recorded winner, or a clear error naming the command that writes it."""
    if not WINNER_PATH.is_file():
        raise SystemExit(
            f"{WINNER_PATH.relative_to(ROOT)} is missing — run "
            f"`python scripts/arena_select.py --episode {episode_id}` first")
    payload = json.loads(WINNER_PATH.read_text(encoding="utf-8"))
    if payload.get("episode") != episode_id:
        raise SystemExit(
            f"{WINNER_PATH.relative_to(ROOT)} holds the winner for "
            f"{payload.get('episode')!r}, not {episode_id!r}")
    return payload
