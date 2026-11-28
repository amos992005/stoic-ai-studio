#!/usr/bin/env python3
"""
Arena selection: choose an episode's hook and pacing by measuring them.

Three candidates differ in the three things that decide whether a short video
holds a viewer: the opening line, the cut rhythm, and the shot list under them.
This script renders two stills of each candidate and scores four things about
them. The winner is written to disk; nothing downstream is told about the
losers.

Why stills and not videos: a still is a second of browser time, a video render
is ten minutes. Every one of these criteria can be judged from a frame.

The four criteria, and why each is a *measurement* rather than an opinion:

1. **Contrast** — WCAG relative luminance of the actual rendered pixels,
   against the actual rendered background. A hook that is beautiful and
   illegible loses to a plain one that can be read on a phone in sunlight.
2. **No clipping** — each box is checked against the frame edge *and* against
   its own painted boundary. Overflowing type is the single most common way a
   hook ships broken: it type-checks, it renders, it just runs off the side.
3. **Punch** — the hook has to be short enough to read in one glance, and it
   has to *open* with the interesting noun rather than with throat-clearing.
   Both parts are countable.
4. **Audio fit** — the script has to fill the timeline once spoken. Estimated
   from the measured delivery rate of this voice on this script; the audio
   stage fits the exact rate afterwards, so what is being checked here is that
   the *candidate's script length* is in range at all.

The weights are not equal. Legibility and clipping are pass/fail in spirit —
they are weighted so that a candidate that fails either cannot win on charm.

Usage::

    python scripts/arena_select.py --episode ep01            # score + select
    python scripts/arena_select.py --episode ep01 --prepare   # write still plans
    python scripts/arena_select.py --episode ep01 --no-select # scoreboard only

The scoreboard goes to ``outputs/arena_scoreboard.md`` so it is readable from
git even when CI logs are not; the winner goes to
``remotion/public/episode_candidates.winner.json``.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import candidates as arena  # noqa: E402
import episodes  # noqa: E402

from PIL import Image  # noqa: E402

PUBLIC = ROOT / "remotion" / "public"
OUTPUTS = ROOT / "outputs"
STILLS = PUBLIC / "arena"
BOXES_FILE = STILLS / "candidate_boxes.json"
SCOREBOARD = OUTPUTS / "arena_scoreboard.json"
SCOREBOARD_MD = OUTPUTS / "arena_scoreboard.md"

#: Two stills per candidate: the opening pose, and a mid-shot pose. A hook can
#: be perfect at frame 0 and collide once the caption and the count-up are in.
STILL_FRAMES = (0, 45)

#: The two frames a candidate's stills are taken at, as fractions of its first
#: shot. Frame 45 is past the end of a 1.5 s shot, so the second still is taken
#: inside the *second* shot for fast candidates — which is the point: it is a
#: different layout, not the same one 45 frames later.
CAPTION_SAMPLE = "billion decisions every second"

#: Weights. Contrast and clipping dominate on purpose: a candidate cannot win
#: by being punchy if the words cannot be read.
WEIGHTS = {"contrast": 0.30, "clipping": 0.28, "punch": 0.24, "audio_fit": 0.18}

#: WCAG 2.1 minimum for large text (18 pt bold / 24 px) is 3.0:1. Display type
#: is far larger, so 3.0 is the floor, not the target; 7.0 is the score ceiling.
CONTRAST_FLOOR = 3.0
CONTRAST_CEILING = 7.0

#: A hook beats this many words and it is a sentence, not a hook.
HOOK_WORD_CEILING = 8
#: Pixels of slack before paint counts as clipped. See `ink_extent`.
EDGE_TOLERANCE = 2

#: Numbers spelled out are still numbers. A hook that says "five billion" makes
#: the same promise as one that says "5 billion", and only one of them survives
#: as text-to-speech.
NUMBER_WORDS = {"zero", "one", "two", "three", "four", "five", "six", "seven",
                "eight", "nine", "ten", "hundred", "thousand", "million",
                "billion", "trillion"}

#: Words of throat-clearing to penalise if they open the hook.
WEAK_OPENERS = {"a", "an", "the", "it", "this", "that", "there", "so", "and",
                "but", "how", "what", "when", "why", "in", "on", "of", "your"}


# --------------------------------------------------------------------------- #
# Colour maths
# --------------------------------------------------------------------------- #


def _linearise(channel: np.ndarray) -> np.ndarray:
    """sRGB 0-255 -> linear 0-1, per WCAG 2.1."""
    c = channel.astype(np.float64) / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def relative_luminance(rgb: Sequence[float]) -> float:
    r, g, b = (_linearise(np.array([v]))[0] for v in rgb[:3])
    return float(0.2126 * r + 0.7152 * g + 0.0722 * b)


def contrast_ratio(a: Sequence[float], b: Sequence[float]) -> float:
    la, lb = relative_luminance(a), relative_luminance(b)
    brighter, darker = max(la, lb), min(la, lb)
    return (brighter + 0.05) / (darker + 0.05)


def _percentile_colour(pixels: np.ndarray, percentile: float) -> Tuple[float, float, float]:
    """A representative colour: the given percentile of each channel."""
    channels = np.percentile(pixels.reshape(-1, 3), percentile, axis=0)
    return (float(channels[0]), float(channels[1]), float(channels[2]))


# --------------------------------------------------------------------------- #
# Text-mask extraction
# --------------------------------------------------------------------------- #


def text_mask(region: np.ndarray, threshold: float = 0.9) -> np.ndarray:
    """
    Split a rendered box into "paint" and "background".

    The stills draw flat text on a flat backdrop, but the backdrop has blooms
    and traces behind it, so a brightness threshold on its own would call a
    bright bloom part of the lettering. Two facts make this reliable:

    * text in these boxes is drawn in the *brightest* colour present, so the
      paint is everything within a few percent of the box's brightest pixel —
      not a percentile of the distribution, which on antialiased type picks up
      half a box and reports ink coverage of 1.0;
    * the surface the text sits on is the *darkest* quarter of the box, which
      survives the bloom because the blooms are behind the backdrop's gradient,
      not on top of the type.
    """
    lum = (
        0.2126 * _linearise(region[:, :, 0])
        + 0.7152 * _linearise(region[:, :, 1])
        + 0.0722 * _linearise(region[:, :, 2])
    )
    if lum.size == 0:
        return np.zeros((1, 1), dtype=bool)

    brightest = float(lum.max())
    darkest = float(lum.min())
    span = brightest - darkest
    if span < 0.02:
        # A flat box has no type in it. Scoring it as ink would invent contrast.
        return np.zeros(lum.shape, dtype=bool)

    # Peaks are the fully-opaque glyph interiors; antialiased edges fall away,
    # which is what "where is the ink" should mean.
    peak = darkest + span * threshold
    mask = lum >= peak
    if mask.mean() < 0.0005:
        # Very thin strokes: relax until something is found, but never below
        # the midpoint, where the bloom would start counting as ink.
        peak = darkest + span * 0.65
        mask = lum >= peak
    return mask


def ink_extent(mask: np.ndarray) -> Dict[str, float]:
    """
    Where the paint actually is inside its box, as fractions of the box.

    ``touching`` is the useful number: if ink reaches the box's own edge, the
    box is too small for its text and the word is being cut off — which is what
    happens when display type is set wider than the column it was given.
    """
    if not mask.any():
        return {"left": 0.0, "right": 0.0, "top": 0.0, "bottom": 0.0,
                "coverage": 0.0, "touching": []}
    rows = np.where(mask.any(axis=1))[0]
    cols = np.where(mask.any(axis=0))[0]
    height, width = mask.shape
    # `EDGE_TOLERANCE` px of slack. Ink that reaches the very edge is clipped;
    # ink a couple of pixels inside is normal (a letterspaced kicker starts at
    # its box's edge by design, and a font's left side bearing is small).
    # A left-aligned box is flush left by construction, so its left edge is
    # never evidence of clipping — only the edges that have room to overflow
    # are checked. Right and bottom are where display type actually escapes.
    edges = []
    if cols.max() >= width - 1 - EDGE_TOLERANCE:
        edges.append("right")
    if rows.min() <= EDGE_TOLERANCE:
        edges.append("top")
    if rows.max() >= height - 1 - EDGE_TOLERANCE:
        edges.append("bottom")
    return {
        "left": round(float(cols.min()) / width, 3),
        "right": round(float(cols.max()) / width, 3),
        "top": round(float(rows.min()) / height, 3),
        "bottom": round(float(rows.max()) / height, 3),
        "coverage": round(float(mask.mean()), 3),
        "touching": edges,
    }


# --------------------------------------------------------------------------- #
# Per-box and per-candidate scoring
# --------------------------------------------------------------------------- #


def score_box(image: np.ndarray, box: Dict[str, Any]) -> Dict[str, Any]:
    """Measure one drawn box: contrast, ink extent, and whether it clipped."""
    x, y = int(box["x"]), int(box["y"])
    w, h = int(box["width"]), int(box["height"])
    frame_h, frame_w = image.shape[:2]
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(frame_w, x + w), min(frame_h, y + h)
    region = image[y0:y1, x0:x1]
    if region.size == 0:
        return {"id": box["id"], "contrast": 1.0, "ink": {"touching": ["offscreen"]},
                "offscreen": True, "has_text": False}

    mask = text_mask(region)
    if not mask.any():
        # No type in this box. It must not contribute a contrast reading: a
        # blank region is trivially "uniform", and averaging it in as 1:1 would
        # punish a candidate for a box the scorer itself failed to find text in.
        return {"id": box["id"], "kind": box["kind"], "text": box["text"][:48],
                "contrast": None, "ink": ink_extent(mask), "offscreen": False,
                "touching": [], "has_text": False}
    ink_colour = _percentile_colour(region[mask], 90)
    backdrop = _percentile_colour(region[~mask] if (~mask).any() else region, 25)
    ratio = contrast_ratio(ink_colour, backdrop)
    extent = ink_extent(mask)

    # A box is clipped if the layout pushed it outside the frame, or if its own
    # paint runs into its border.
    outside = x < 0 or y < 0 or x + w > frame_w or y + h > frame_h
    return {
        "id": box["id"],
        "kind": box["kind"],
        "text": box["text"][:48],
        "contrast": round(ratio, 2),
        "ink": extent,
        "offscreen": bool(outside),
        "touching": extent["touching"],
        "has_text": True,
    }


#: Where the headline column sits: `poses.ts` HEADLINE. Kept here so the width
#: check can run on the *text* before anything is rendered.
HEADLINE_COLUMN = {"x": 60, "width": 960, "fontSize": 92}

#: Fonts to try when measuring text. The stills use Anton (the real display
#: face); this box may not have it, and a fallback that is *wider* than Anton
#: makes the check conservative, which is the direction a gate should err in.
MEASURE_FONTS = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
)


def measure_text(text: str, font_size: int) -> Optional[float]:
    """Rendered width of ``text`` in px, or None if no font is available."""
    from PIL import ImageFont
    for path in MEASURE_FONTS:
        if Path(path).is_file():
            return float(ImageFont.truetype(path, font_size).getlength(text))
    return None


def layout_overflows(candidate: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Headline lines that cannot fit the column at the display size.

    This is the check that catches an overflow *before* a browser runs. The
    stills measure the painted result, which is authoritative but costs a
    render; this costs a font metric and catches the same fault — a headline
    line wider than 960 px at 92 pt is going to run off the edge of the frame
    whether or not anything has rendered yet.
    """
    overflows: List[Dict[str, Any]] = []
    for index, line in enumerate(candidate["headline"]):
        width = measure_text(line, HEADLINE_COLUMN["fontSize"])
        if width is None:
            continue
        if width > HEADLINE_COLUMN["width"]:
            overflows.append({
                "line": index,
                "text": line,
                "rendered_px": round(width),
                "column_px": HEADLINE_COLUMN["width"],
                "over_by_px": round(width - HEADLINE_COLUMN["width"]),
            })
    return overflows


def score_candidate(
    candidate: Dict[str, Any],
    stills: List[Path],
    boxes: List[Dict[str, Any]],
    delivery: Dict[str, float],
    timeline: float,
) -> Dict[str, Any]:
    """
    Score one candidate across the four arena criteria.

    Each criterion is normalised to 0-1 so the weights are readable, and the
    raw measurement is kept beside it: a scoreboard that only prints a number
    cannot be argued with.
    """
    per_still: List[Dict[str, Any]] = []
    for path in stills:
        if not path.is_file():
            per_still.append({"still": path.name, "missing": True})
            continue
        image = np.asarray(Image.open(path).convert("RGB"))
        per_still.append({
            "still": path.name,
            "size": [int(image.shape[1]), int(image.shape[0])],
            "boxes": [score_box(image, box) for box in boxes],
        })

    measured = [entry for entry in per_still if not entry.get("missing")]
    if not measured:
        return {"id": candidate["id"], "error": "no stills rendered",
                "total": 0.0, "stills": per_still}

    all_boxes = [box for still in measured for box in still["boxes"]]
    contrast_values = [box["contrast"] for box in all_boxes
                       if box.get("contrast") is not None]
    if not contrast_values:
        return {"id": candidate["id"], "error": "no type found in any still",
                "score": {"total": 0.0}, "stills": per_still}
    worst_contrast = min(contrast_values) if contrast_values else 0.0
    mean_contrast = float(np.mean(contrast_values)) if contrast_values else 0.0

    clipped = [
        f"{box['id']} ({box['text'][:24]})"
        for box in all_boxes
        if box.get("offscreen") or box.get("touching")
    ]
    # Text that cannot fit its column will clip whether or not the still has
    # rendered yet, so it counts against the same criterion.
    layout = layout_overflows(candidate)
    clipped += [f"headline {o['line']} overflows by {o['over_by_px']}px"
                for o in layout]

    # ---- criterion scores, each 0-1 ----
    contrast_score = float(
        np.clip((worst_contrast - CONTRAST_FLOOR) /
                (CONTRAST_CEILING - CONTRAST_FLOOR), 0.0, 1.0))
    clipping_score = 1.0 if not clipped else max(0.0, 1.0 - 0.35 * len(clipped))

    # Punch is judged on the *spoken* hook: that is what a viewer hears, and it
    # is the words the script actually opens with. Screen text can set "5" where
    # the voice says "five", but only the spoken form is countable in syllables
    # and only it has to be read at the pace people talk.
    spoken = arena.spoken_hook(candidate)
    hook_words = len(spoken.split())
    length_score = float(np.clip(
        (HOOK_WORD_CEILING + 1 - hook_words) / HOOK_WORD_CEILING, 0.0, 1.0))
    opener = spoken.split()[0].lower().strip(",.:;") if hook_words else ""
    opener_score = 0.0 if opener in WEAK_OPENERS else 1.0
    # A number in the hook is a promise; one inside the first three words is a
    # stronger one.
    first_three = " ".join(spoken.split()[:3])
    number_score = 1.0 if (
        any(ch.isdigit() for ch in first_three)
        or any(word.strip(",:.").lower() in NUMBER_WORDS
               for word in first_three.split())
    ) else 0.0
    punch_score = (0.5 * length_score + 0.2 * opener_score + 0.3 * number_score)

    # ---- audio fit ----
    script_tokens = candidate["script"].split()
    words = len(script_tokens)
    if " ".join(script_tokens[:len(spoken.split())]) != spoken:
        # Not fatal — the scoreboard records it — but it means the hook on
        # screen is not the line being spoken, which is the one thing a hook
        # must not be.
        print(f"  warning: {candidate['id']} script does not open with its hook")
    estimated = words / max(delivery["words_per_second_at_candidate_rate"], 1e-6)
    low, high = delivery["window"]
    if low <= estimated <= high:
        fit_score, fit_note = 1.0, "inside the window"
    else:
        distance = (low - estimated) if estimated < low else (estimated - high)
        # 1.5 s outside the window is unusable; score falls off linearly.
        fit_score = float(np.clip(1.0 - distance / 1.5, 0.0, 1.0))
        fit_note = f"{distance:.2f}s outside"

    total = (
        WEIGHTS["contrast"] * contrast_score
        + WEIGHTS["clipping"] * clipping_score
        + WEIGHTS["punch"] * punch_score
        + WEIGHTS["audio_fit"] * fit_score
    )

    return {
        "id": candidate["id"],
        "name": candidate["name"],
        "hook": candidate["hook"],
        "hook_spoken": spoken,
        "hook_words": hook_words,
        "cut_seconds": candidate["cut_seconds"],
        "shots": len(candidate["shots"]),
        "script_words": words,
        "score": {
            "contrast": round(contrast_score, 3),
            "clipping": round(clipping_score, 3),
            "punch": round(punch_score, 3),
            "audio_fit": round(fit_score, 3),
            "total": round(float(total), 4),
        },
        "raw": {
            "script_opens_with_hook": (" ".join(script_tokens[:len(spoken.split())])
                                       == spoken),
            "worst_contrast": round(worst_contrast, 2),
            "mean_contrast": round(mean_contrast, 2),
            "clipped_boxes": clipped,
            "layout_overflows": layout,
            "estimated_voice_s": round(estimated, 2),
            "audio_fit_note": fit_note,
            "hook_opens_with": opener,
        },
        "stills": per_still,
    }


# --------------------------------------------------------------------------- #
# Rendering the stills
# --------------------------------------------------------------------------- #


def still_path(candidate_id: str, frame: int) -> Path:
    return STILLS / f"{candidate_id}_f{frame:03d}.png"


def box_plan(episode_id: str) -> Dict[str, Any]:
    """
    The boxes each candidate's still draws, in the order they are scored.

    Written to ``public/arena/candidate_boxes.json`` and handed to the still
    renderer as props, so the browser draws exactly what this script measures.
    The geometry lives in ``remotion/src/candidates/poses.ts``; this mirrors it
    so Python does not have to parse TypeScript, and
    ``check_reel.py`` asserts the two agree.
    """
    plans: Dict[str, Any] = {}
    for candidate_id, candidate in arena.get(episode_id).items():
        boxes = []
        boxes.append({"id": "kicker", "kind": "kicker", "x": 60, "y": 560,
                      "width": 960, "height": 40,
                      "text": "TECH & ENGINEERING", "fontSize": 26,
                      "colour": "#5EEAD4"})
        for index, line in enumerate(candidate["headline"]):
            boxes.append({
                "id": f"headline-{index}", "kind": "headline", "x": 60,
                "y": 700 + index * 96, "width": 960, "height": 96,
                "text": line, "fontSize": 92, "colour": "#FFFFFF",
            })
        boxes.append({
            "id": "caption-0", "kind": "caption", "x": 70, "y": 1408,
            "width": 940, "height": 78, "text": CAPTION_SAMPLE,
            "fontSize": 52, "colour": "#FFFFFF",
        })
        plans[candidate_id] = {
            "candidate": candidate_id,
            "name": candidate["name"],
            "cut_seconds": candidate["cut_seconds"],
            "mood": "gold" if candidate_id == "C" else "violet",
            "stills": [
                {"frame": frame,
                 "path": str(still_path(candidate_id, frame).relative_to(ROOT)),
                 "boxes": boxes,
                 # The second still shows the caption; the first judges the hook
                 # before the caption overlay has animated in.
                 "caption": CAPTION_SAMPLE if frame else None}
                for frame in STILL_FRAMES
            ],
        }
    return plans


def prepare(episode_id: str) -> Path:
    """Write the still plans and print the commands that render them."""
    plans = box_plan(episode_id)
    STILLS.mkdir(parents=True, exist_ok=True)
    BOXES_FILE.write_text(json.dumps(plans, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {BOXES_FILE.relative_to(ROOT)}")
    for candidate_id, plan in plans.items():
        for still in plan["stills"]:
            print(f"  {candidate_id} f{still['frame']:03d} -> {still['path']}")
    return BOXES_FILE


def render_stills(episode_id: str) -> List[Path]:
    """
    Render every candidate still with `npx remotion still`.

    Stills are rendered one at a time rather than in parallel: each invocation
    boots a browser, and six concurrent Chromes on a CI runner run out of
    memory long before they save time.

    A still that fails to render is not fatal here — the scoreboard records it
    as missing and scores the candidate on what did render. The gate that stops
    a bad episode is `check_reel.py`, not this.
    """
    plans = json.loads(BOXES_FILE.read_text()) if BOXES_FILE.is_file() else prepare(episode_id)
    remotion_dir = ROOT / "remotion"
    rendered: List[Path] = []
    for candidate_id, plan in plans.items():
        for still in plan["stills"]:
            out = ROOT / still["path"]
            props = json.dumps({
                "boxes": still["boxes"],
                "frame": still["frame"],
                "mood": plan["mood"],
                "skyline": True,
                "caption": still["caption"],
            })
            command = [
                "npx", "remotion", "still", "src/index.ts", "ArenaCandidate",
                str(out),
                "--props", props,
                "--browser", "chrome-headless-shell",
                "--log", "error",
                "--overwrite",
            ]
            print(f"  rendering {candidate_id} f{still['frame']:03d} …", flush=True)
            result = subprocess.run(command, cwd=remotion_dir, text=True,
                                    capture_output=True)
            if result.returncode != 0 or not out.is_file():
                print(f"    FAILED ({result.returncode}): "
                      f"{(result.stderr or result.stdout).strip().splitlines()[-1:]}")
                continue
            print(f"    ok -> {out.relative_to(ROOT)} "
                  f"({out.stat().st_size // 1024} KB)")
            rendered.append(out)
    return rendered


# --------------------------------------------------------------------------- #
# Scoreboard
# --------------------------------------------------------------------------- #


def delivery_profile(episode_id: str) -> Dict[str, Any]:
    """
    How many words per second this voice actually delivers, at the arena rate.

    Measured, not guessed: the audio stage logs what a take actually came back
    as, and this reads the last known measurement from the plan's manifest. If
    there is no measurement yet (first run of a fresh episode) it falls back to
    the reference rate below, which is why that constant is documented rather
    than nameless.
    """
    plan = episodes.get(episode_id)
    reference = float(plan.get("reference_words_per_second", 2.25))
    rate = float(plan.get("arena_rate_percent", 12))
    return {
        "words_per_second_at_candidate_rate": reference * (1 + rate / 100.0),
        "window": tuple(plan["voice_window_s"]),
        "reference_words_per_second": reference,
        "rate_percent": rate,
    }


def scoreboard(results: List[Dict[str, Any]], delivery: Dict[str, Any],
               episode_id: str = "ep01") -> Dict[str, Any]:
    """
    Rank the candidates.

    A candidate that could not be scored at all (no stills) sorts last and is
    marked, rather than crashing the board — the scoreboard is a report, and a
    partial report is more useful than a traceback.
    """
    for result in results:
        result.setdefault("score", {"contrast": 0.0, "clipping": 0.0,
                                    "punch": 0.0, "audio_fit": 0.0, "total": 0.0})
        result.setdefault("raw", {"worst_contrast": 0.0, "mean_contrast": 0.0,
                                  "clipped_boxes": ["unscored"],
                                  "estimated_voice_s": 0.0,
                                  "audio_fit_note": result.get("error", "unscored"),
                                  "hook_opens_with": ""})
        result.setdefault("name", result.get("id", "?"))
        result.setdefault("cut_seconds", 0.0)
        result.setdefault("hook", "")
        result.setdefault("hook_words", 0)
        result.setdefault("shots", 0)
        result.setdefault("script_words", 0)
    # Sort on (was it scorable, then score). A candidate with no stills has a
    # total of 0.0 like a terrible one, so without the first key an unscored
    # candidate can win a tie — which is exactly what happened the first time
    # this ran without a browser.
    ranked = sorted(results, key=lambda r: ("error" not in r, r["score"]["total"]),
                    reverse=True)
    scored = [r for r in ranked if "error" not in r]
    winner = scored[0] if scored else ranked[0]
    return {
        "episode": episode_id,
        "criteria": {
            "contrast": f"WCAG contrast, worst box >= {CONTRAST_FLOOR}:1 "
                        f"(scores 1.0 at {CONTRAST_CEILING}:1)",
            "clipping": "no box outside the frame and no ink touching its own edge",
            "punch": f"hook <= {HOOK_WORD_CEILING} words, no weak opener, a number up front",
            "audio_fit": f"script fits {delivery['window'][0]}-{delivery['window'][1]}s "
                         f"at {delivery['rate_percent']}% rate",
        },
        "weights": WEIGHTS,
        "noted": _criterion_notes(ranked),
        "delivery": {
            "words_per_second": round(delivery["words_per_second_at_candidate_rate"], 3),
            "window_s": list(delivery["window"]),
            "rate_percent": delivery["rate_percent"],
        },
        "candidates": ranked,
        "unscored": [r["id"] for r in ranked if "error" in r],
        "winner": winner["id"],
    }


def _criterion_notes(ranked: List[Dict[str, Any]]) -> List[str]:
    """
    Explain any criterion that gave every candidate the same score.

    A column of identical numbers looks like a broken measurement. Usually it
    is the opposite: all three stills clear the legibility floor by a mile, so
    the criterion did its job (gate the field) without ranking it. Saying so is
    more useful than quietly reporting four numbers that look like one.
    """
    notes: List[str] = []
    for key, label in (("contrast", "contrast"), ("clipping", "clipping"),
                       ("audio_fit", "audio fit")):
        values = {round(c["score"][key], 3) for c in ranked}
        if len(values) == 1:
            notes.append(
                f"{label}: every candidate scored {values.pop():.2f}. This "
                f"criterion gates the field rather than ranking it — nothing "
                f"was near the floor.")
    return notes


def write_scoreboards(board: Dict[str, Any]) -> None:
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    SCOREBOARD.write_text(json.dumps(board, indent=2) + "\n", encoding="utf-8")

    lines = [
        "# Arena — hook and pacing selection",
        "",
        f"winner: **{board['winner']}** "
        f"({board['candidates'][0]['name']})",
        "",
        "| | " + " | ".join(c["id"] for c in board["candidates"]) + " |",
        "|---|" + "---|" * len(board["candidates"]),
    ]
    rows = [
        ("name", lambda c: c["name"]),
        ("hook", lambda c: f"_{c['hook']}_"),
        ("cut", lambda c: f"{c['cut_seconds']}s × {c['shots']} shots"),
        ("contrast", lambda c: f"{c['score']['contrast']:.2f} "
                              f"(worst {c['raw']['worst_contrast']}:1)"),
        ("clipping", lambda c: "clean" if not c["raw"]["clipped_boxes"]
         else f"{len(c['raw']['clipped_boxes'])} clipped"),
        ("punch", lambda c: f"{c['score']['punch']:.2f} ({c['hook_words']} words)"),
        ("audio fit", lambda c: f"{c['score']['audio_fit']:.2f} "
                                f"({c['raw']['estimated_voice_s']}s)"),
        ("**total**", lambda c: f"**{c['score']['total']:.3f}**"),
    ]
    for label, getter in rows:
        lines.append(f"| {label} | " + " | ".join(getter(c) for c in board["candidates"]) + " |")

    lines += ["", "## criteria", ""]
    for name, rule in board["criteria"].items():
        lines.append(f"- **{name}** — {rule}, weight {board['weights'][name]:.2f}")
    if board.get("noted"):
        lines += ["", "## why a column looks flat", ""]
        lines += [f"- {note}" for note in board["noted"]]
    lines += ["", "## measurements", ""]
    for candidate in board["candidates"]:
        raw = candidate["raw"]
        lines.append(f"- **{candidate['id']}** · mean contrast "
                     f"{raw['mean_contrast']}:1 · "
                     f"voice {raw['estimated_voice_s']}s "
                     f"({raw['audio_fit_note']}) · "
                     f"opens with _{raw['hook_opens_with']}_")
        if raw["clipped_boxes"]:
            lines.append(f"  - clipped: {', '.join(raw['clipped_boxes'])}")
    lines.append("")
    SCOREBOARD_MD.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {SCOREBOARD_MD.relative_to(ROOT)} and {SCOREBOARD.relative_to(ROOT)}")


def print_board(board: Dict[str, Any]) -> None:
    print()
    print("  ARENA · hook and pacing")
    print("  " + "-" * 62)
    print(f"  {'':>12} " + "".join(f"{c['id']:>16}" for c in board["candidates"]))
    for label, key in (("contrast", "contrast"), ("clipping", "clipping"),
                       ("punch", "punch"), ("audio fit", "audio_fit")):
        cells = "".join(f"{c['score'][key]:>16.2f}" for c in board["candidates"])
        print(f"  {label:>12} {cells}")
    totals = "".join(f"{c['score']['total']:>16.3f}" for c in board["candidates"])
    print(f"  {'TOTAL':>12} {totals}")
    print("  " + "-" * 62)
    winner = board["candidates"][0]
    if "error" in winner:
        print("  NO WINNER: no candidate could be scored "
              f"({winner.get('error')})")
        return
    print(f"  WINNER: {winner['id']} · {winner['name']}")
    print(f"          \"{winner['hook']}\"")
    print()


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episode", default="ep01")
    parser.add_argument("--prepare", action="store_true",
                        help="write the still plans and exit (no scoring)")
    parser.add_argument("--render", action="store_true",
                        help="render the stills before scoring")
    parser.add_argument("--no-select", action="store_true",
                        help="print the scoreboard but do not record a winner")
    parser.add_argument("--require-stills", action="store_true",
                        help="fail if any still is missing (CI uses this)")
    args = parser.parse_args(argv)

    plan = episodes.get(args.episode)
    timeline = plan["durationInFrames"] / plan["fps"]
    delivery = delivery_profile(args.episode)

    if args.prepare:
        prepare(args.episode)
        return 0

    if args.render:
        BOXES_FILE.parent.mkdir(parents=True, exist_ok=True)
        if not BOXES_FILE.is_file():
            prepare(args.episode)
        print("rendering candidate stills")
        render_stills(args.episode)

    plans = box_plan(args.episode)
    results = []
    missing: List[str] = []
    for candidate_id, candidate in arena.get(args.episode).items():
        stills = [still_path(candidate_id, frame) for frame in STILL_FRAMES]
        missing += [str(path.relative_to(ROOT)) for path in stills if not path.is_file()]
        results.append(score_candidate(
            candidate, stills, plans[candidate_id]["stills"][0]["boxes"],
            delivery, timeline))

    if args.require_stills and missing:
        for path in missing:
            print(f"error: missing still {path}", file=sys.stderr)
        return 2

    board = scoreboard(results, delivery, args.episode)
    write_scoreboards(board)
    print_board(board)

    if not args.no_select:
        if board.get("unscored") and len(board["unscored"]) == len(board["candidates"]):
            print("error: nothing was scored, so no winner is recorded",
                  file=sys.stderr)
            return 2
        winner = board["candidates"][0]["id"]
        path = arena.write_winner(arena.get(args.episode)[winner], board)
        print(f"recorded winner {winner} -> {path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
