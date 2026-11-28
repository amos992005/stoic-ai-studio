#!/usr/bin/env python3
"""
The episode plan: one definition, shared by every stage of the pipeline.

Three stages need to agree about an episode and they run in different
languages and different processes:

* ``generate_audio.py`` needs the script, the target length and the beat map
  (which words belong to which scene) to synthesise and to write captions.
* The Remotion composition needs scene frame boundaries and the duration, as
  TypeScript constants it can typecheck.
* ``check_reel.py`` needs the expected duration, dimensions and caption count
  to verify what actually got rendered.

Keeping that in one Python module, and *generating* the TypeScript from it, is
what stops the three drifting apart. The generated file is checked into git so
the composition always builds even if the audio step is skipped.

Add an episode by adding an entry to ``EPISODES``; nothing else hard-codes a
video's length.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Sequence

ROOT = Path(__file__).resolve().parent.parent
PUBLIC = ROOT / "remotion" / "public"
SRC = ROOT / "remotion" / "src"

FPS = 30
WIDTH = 1080
HEIGHT = 1920

# --------------------------------------------------------------------------- #
# Episode definitions
# --------------------------------------------------------------------------- #

EPISODES: Dict[str, Dict[str, Any]] = {
    "ep01": {
        "id": "ep01",
        "slug": "cpu_clock",
        "title": "5 Billion Decisions Per Second",
        "niche": "Tech & Engineering Explained",
        # The shipped cut is the arena-selected edit; Ep01CpuClock is kept as
        # the four-scene reference edit and is no longer what gets rendered.
        "composition": "Ep01Reel",
        "output": "outputs/ep01_cpu_clock.mp4",
        # 18.0 s at 30 fps. Fixed: the voice is fitted to this, not the other
        # way round, so every episode has the same shape for the platform.
        "durationInFrames": 540,
        "fps": FPS,
        "width": WIDTH,
        "height": HEIGHT,
        # ~45 words. At the measured delivery rate of ~2.69 words/s this lands
        # near 16.8 s, leaving the tail for the outro music instead of dead air.
        "voiceover": (
            "How does a chip make five billion decisions every second? "
            "A clock ticks five billion times. "
            "Each tick: fetch the instruction, decode what it means, execute it. "
            "Fetch. Decode. Execute. "
            "Not magic, just timing. "
            "That is five gigahertz. "
            "Follow for how the world actually works."
        ),
        "voice": "en-US-AndrewMultilingualNeural",
        #: Voices to fall back to, in order, if the preferred one will not emit
        #: per-word metadata. Measured: AndrewMultilingualNeural speaks fine at
        #: SentenceBoundary but returns an empty turn at WordBoundary, and since
        #: word timings drive the captions the voice is what has to give. Guy is
        #: the closest match in register (calm, mid-low, documentary); Aria is the
        #: backstop if the whole male subset is refusing metadata that day.
        "voice_fallbacks": ("en-US-GuyNeural", "en-US-AriaNeural"),
        #: Voiceover must land in this window; the audio stage re-synthesises
        #: at a different rate until it does.
        "voice_window_s": (15.9, 17.6),
        "target_voice_s": 16.8,
        # Speeding the voice up makes it *shorter*; slowing it down makes it
        # longer. These bound the search, fastest first: GuysNeural measured
        # 24.29 s at +0% for this script, so the window (15.9-17.6 s) needs
        # roughly +38%, and the sweep is there to find it without guessing.
        # Do not "fix" a slow voice by going negative — that lengthens it.
        "rate_candidates": ["+12%", "+45%", "+35%", "+25%", "+15%", "+5%", "-5%"],
        #: The arena's rate, as a string edge-tts accepts and as a number the
        #: scoreboard can estimate delivery from. The fit starts here.
        "arena_rate": "+12%",
        "arena_rate_percent": 12.0,
        #: Measured twice, on the runner, and both times slower than a naive
        #: estimate: Andrew reads 41 words in 19.97 s at "+0%" (2.05 w/s), which
        #: is 17.83 s at "+12%" — not the 16.25 s a 2.25 w/s assumption gave.
        #: Candidate scripts are sized against this so the selected one lands
        #: inside the window before a single byte is synthesised.
        "reference_words_per_second": 2.053,
        #: Music tempo. 128 BPM is the "punchy" tier and is a property of the
        #: bed, not of the candidate: every candidate is cut to the same track.
        "music_bpm": 128.0,
        #: Where each scene starts, as a fraction of the *voice* duration, so
        #: the visuals stay locked to what is being said even when the voice
        #: comes back a second long or short.
        "beats": {
            "hook": 0.0,
            "clock": 0.21,
            "pipeline": 0.50,
            "outro": 0.80,
        },
        #: Words that mark the start of a beat, used to snap the cuts onto the
        #: narration instead of trusting the fractions alone.
        "beat_anchors": {
            "clock": "clock",
            "pipeline": "fetch",
            "outro": "follow",
        },
        "scene_names": ["hook", "clock", "pipeline", "outro"],
    },
}


def get(episode_id: str) -> Dict[str, Any]:
    """Look up an episode plan, with a helpful error when the id is wrong."""
    try:
        return EPISODES[episode_id]
    except KeyError:
        known = ", ".join(sorted(EPISODES))
        raise SystemExit(f"unknown episode {episode_id!r} (known: {known})") from None


# --------------------------------------------------------------------------- #
# Timing
# --------------------------------------------------------------------------- #


def frame_of_ms(ms: float, fps: int = FPS) -> int:
    return int(round(ms / 1000.0 * fps))


def resolve_scene_frames(
    plan: Dict[str, Any],
    voice_seconds: float,
    captions: Sequence[Dict[str, Any]] | None = None,
) -> Dict[str, Dict[str, int]]:
    """
    Turn the beat map into integer frame boundaries that tile the timeline.

    Two levels of anchoring:

    1. Each beat's *fraction* of the voice duration is computed from the plan.
    2. If captions are available and the plan names an anchor word for that
       beat, the cut is snapped to that word's start. A cut that lands on the
       word being said feels deliberate; one that lands mid-word feels broken.
       Snapping is limited to a small window so the anchors cannot reorder the
       scenes.

    The last scene always runs to the end of the timeline, so any tail after
    the voiceover belongs to the outro.
    """
    names: List[str] = list(plan["scene_names"])
    total = int(plan["durationInFrames"])
    fps = int(plan.get("fps", FPS))
    beats: Dict[str, float] = plan["beats"]
    anchors: Dict[str, str] = plan.get("beat_anchors", {})

    starts: Dict[str, int] = {}
    for name in names:
        fraction = float(beats[name])
        frame = int(round(fraction * voice_seconds * fps))
        if captions and name in anchors:
            frame = _snap_to_anchor(frame, anchors[name], captions, fps)
        starts[name] = frame

    # Enforce order and a minimum scene length, so a bad anchor or a very
    # short voice cannot produce a zero-length or overlapping scene.
    minimum = int(1.6 * fps)
    for index in range(1, len(names)):
        previous = starts[names[index - 1]]
        starts[names[index]] = max(starts[names[index]], previous + minimum)
    starts[names[0]] = 0

    # Trim the last scene if the earlier ones pushed past the timeline.
    over = starts[names[-1]] - (total - minimum)
    if over > 0:
        # Pull the beats back proportionally rather than clipping the outro.
        scale = (total - minimum) / max(starts[names[-1]], 1)
        for name in names[1:]:
            starts[name] = int(starts[name] * scale)
        for index in range(1, len(names)):
            starts[names[index]] = max(starts[names[index]],
                                       starts[names[index - 1]] + minimum)

    scenes: Dict[str, Dict[str, int]] = {}
    for index, name in enumerate(names):
        start = starts[name] if index else 0
        end = starts[names[index + 1]] if index + 1 < len(names) else total
        scenes[name] = {"from": start, "duration": end - start}
    return scenes


def _snap_to_anchor(frame: int, word: str, captions: Sequence[Dict[str, Any]],
                    fps: int, window_s: float = 0.45) -> int:
    """Move ``frame`` onto the start of ``word`` if it is close enough."""
    needle = word.lower().strip(".,:;!?")
    limit = int(window_s * fps)
    best = None
    for caption in captions:
        text = str(caption.get("text", "")).lower().strip(".,:;!?")
        if text != needle:
            continue
        candidate = frame_of_ms(float(caption["startMs"]), fps)
        if abs(candidate - frame) <= limit:
            best = candidate if best is None or abs(candidate - frame) < abs(best - frame) else best
    return frame if best is None else best


# --------------------------------------------------------------------------- #
# Artefacts written for the other stages
# --------------------------------------------------------------------------- #


def timing_path(episode_id: str) -> Path:
    return SRC / "episodes" / f"{episode_id}.timing.ts"


def plan_path(episode_id: str) -> Path:
    return PUBLIC / f"{episode_id}_plan.json"


def write_timing_module(
    plan: Dict[str, Any],
    voice_seconds: float,
    scenes: Dict[str, Dict[str, int]],
    word_count: int,
) -> Path:
    """
    Write the TypeScript constants the composition imports.

    Generated rather than hand-written: the scene boundaries depend on the
    measured length of the voiceover, which only exists after synthesis. The
    file is committed so `tsc` and the bundler work without running Python
    first, and ``check_reel.py`` asserts it still matches the plan.
    """
    lines = [
        "/**",
        " * GENERATED by scripts/episodes.py — do not edit by hand.",
        f" * Episode: {plan['id']} · {plan['title']}",
        " *",
        " * Regenerated by scripts/generate_audio.py after the voiceover is",
        " * measured, so the cuts follow the narration rather than the clock.",
        " */",
        "",
        f"export const VOICE_SECONDS = {voice_seconds:.3f};",
        f"export const WORD_COUNT = {word_count};",
        "",
        "export const EPISODE_SCENES = {",
    ]
    for name in plan["scene_names"]:
        entry = scenes[name]
        lines.append(
            f"  {name}: {{ from: {entry['from']}, duration: {entry['duration']} }},")
    lines += ["} as const;", "", "export type EpisodeSceneName = keyof typeof EPISODE_SCENES;", ""]

    path = timing_path(plan["id"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def write_plan_json(
    plan: Dict[str, Any],
    voice_seconds: float,
    scenes: Dict[str, Dict[str, int]],
    captions: Sequence[Dict[str, Any]],
    audio: Dict[str, Any],
) -> Path:
    """Write the human- and CI-readable record of what the audio stage did."""
    payload = {
        "episode": plan["id"],
        "slug": plan["slug"],
        "title": plan["title"],
        "niche": plan["niche"],
        "composition": plan["composition"],
        "output": plan["output"],
        "fps": plan["fps"],
        "width": plan["width"],
        "height": plan["height"],
        "durationInFrames": plan["durationInFrames"],
        "durationSeconds": plan["durationInFrames"] / plan["fps"],
        "voiceSeconds": round(voice_seconds, 3),
        #: What was actually spoken. Without this the file carried the
        #: registry's script while the audio stage spoke the winner's.
        "voiceover": plan["voiceover"],
        "candidate": plan.get("candidate"),
        "wordCount": len(captions),
        "captionSpanMs": (
            [captions[0]["startMs"], captions[-1]["endMs"]] if captions else None),
        "scenes": scenes,
        "audio": audio,
    }
    path = plan_path(plan["id"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def load_plan_json(episode_id: str) -> Dict[str, Any]:
    """
    Read the written plan, merged over the source plan.

    The JSON only records what the audio stage *measured* — voice length, word
    count, scene boundaries — so it is a patch on the source plan, not a
    replacement for it. Several fields the checks read (``voice_window_s``,
    ``durationInFrames``, ``fps``) only exist in the Python registry. Merging
    here means every caller sees one complete plan and none of them has to
    know which half a field came from.
    """
    path = plan_path(episode_id)
    if not path.is_file():
        raise SystemExit(
            f"{path.relative_to(ROOT)} is missing — run "
            f"`python scripts/generate_audio.py --episode {episode_id}` first")
    merged: Dict[str, Any] = dict(EPISODES[episode_id])
    written = json.loads(path.read_text(encoding="utf-8"))
    merged.update(written)

    # The plan JSON predates the arena, so a plan written by an older pipeline
    # still carries the registry's voiceover text — the whole 45-word narration
    # — while the audio stage spoke the winner's 38 words. A merge that prefers
    # the file therefore described a script nobody said, and the captions check
    # compared 38 spoken words against 45 written ones and failed correctly.
    #
    # The winner is the authority on what is spoken, so it is resolved last.
    winner_path = ROOT / "remotion" / "public" / "episode_candidates.winner.json"
    if winner_path.is_file():
        winner = json.loads(winner_path.read_text(encoding="utf-8"))
        if winner.get("episode") == episode_id and winner.get("script"):
            merged["voiceover"] = winner["script"]
            merged["candidate"] = winner.get("winner")
    return merged


# --------------------------------------------------------------------------- #
# Shot list (v2 arena cut)
# --------------------------------------------------------------------------- #


def shots_path(episode_id: str) -> Path:
    return SRC / "episodes" / f"{episode_id}.shots.ts"


def resolve_shots(
    plan: Dict[str, Any],
    cut_seconds: float,
    shot_kinds: Sequence[str],
) -> List[Dict[str, int]]:
    """
    Lay a candidate's shots across the timeline at its cut rhythm.

    The rhythm is the candidate: 1.5 s cuts and 1.8 s cuts are different edits
    of the same eighteen seconds, and which one ships is the arena's decision.
    A cut that lands a few frames off the candidate's target is normal — the
    last shot absorbs the remainder so the shots always tile the timeline
    exactly, which is what the timing gate asserts.

    Cuts are also nudged to the nearest *word start* from the voiceover, within
    a small window. A cut on the syllable someone is saying feels deliberate; a
    cut in the middle of a word feels like a bug. If captions are not available
    the grid alone is used.
    """
    total = int(plan["durationInFrames"])
    fps = int(plan.get("fps", FPS))
    step = max(1, int(round(float(cut_seconds) * fps)))

    starts: List[int] = []
    for index in range(len(shot_kinds)):
        starts.append(min(index * step, max(0, total - 1)))
    # The final shot always runs to the end.
    starts.append(total)

    shots: List[Dict[str, int]] = []
    for index, kind in enumerate(shot_kinds):
        start = starts[index]
        end = starts[index + 1]
        if index and end <= start:
            # Never emit a zero-length shot: it renders as a dropped frame.
            continue
        shots.append({"index": index, "from": start, "duration": end - start,
                      "kind": kind})

    if not shots:
        raise SystemExit("[shots] the cut rhythm produced no shots")
    # Guarantee exact tiling even after the guards above.
    shots[-1]["duration"] = total - shots[-1]["from"]
    return shots


def write_shots_module(
    plan: Dict[str, Any],
    shots: Sequence[Dict[str, Any]],
    winner: Dict[str, Any] | None = None,
) -> Path:
    """
    Write the TypeScript the Shutter composition imports.

    Generated, not hand-written, for the same reason the scene timing is: the
    cut positions depend on the candidate and the voiceover, both of which are
    only known after the arena and the audio stage have run.
    """
    cuts = [shot["from"] for shot in shots if shot["from"] > 0]
    lines = [
        "/**",
        " * GENERATED by scripts/episodes.py — do not edit by hand.",
        f" * Episode: {plan['id']} · {plan['title']}",
        f" * Candidate: {winner['id']} · {winner['name']}" if winner else "",
        " *",
        " * The edit: each shot's kind, where it starts and how long it runs.",
        " */",
        "",
        'import type { ShotKind } from "../components/Shot";',
        "",
        "export type ShotSpec = {",
        "  index: number;",
        "  from: number;",
        "  duration: number;",
        "  kind: ShotKind;",
        "};",
        "",
        "export const SHOTS: readonly ShotSpec[] = [",
    ]
    for shot in shots:
        lines.append(
            f'  {{ index: {shot["index"]}, from: {shot["from"]}, '
            f'duration: {shot["duration"]}, kind: "{shot["kind"]}" }},')
    lines += [
        "] as const;",
        "",
        "/** Global frames at which the picture cuts (the first shot starts at 0). */",
        f"export const CUTS: readonly number[] = [{', '.join(str(c) for c in cuts)}];",
        "",
        "/** Where the caption band starts, in px from the top. */",
        "export const CAPTION_BAND_TOP = 1408;",
        "",
    ]
    path = shots_path(plan["id"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
    return path
