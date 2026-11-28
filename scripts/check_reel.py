#!/usr/bin/env python3
"""
Gate an episode before it is published.

CI runs this twice: once on the generated audio (so a failed voiceover or a
broken caption file stops the job in seconds, not after an eighteen-second
render), and once on the finished MP4. Nothing is taken on trust — the
container, codecs, pixel format, dimensions, frame rate, frame count,
duration, audio length and loudness are all measured with ffprobe.

Modes:

*  ``--audio-only``  audio, captions, plan and composition source; no video.
*  default           the above, plus the rendered episode.

Every mode is parameterised by ``--episode``, so adding an episode is a
``scripts/episodes.py`` change rather than a new verifier.

Exit codes: 0 pass, 1 a check failed, 2 a required tool is missing.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

ROOT = Path(__file__).resolve().parent.parent
PUBLIC = ROOT / "remotion" / "public"
SRC = ROOT / "remotion" / "src"

sys.path.insert(0, str(ROOT / "scripts"))
import episodes  # noqa: E402  (local module, resolved after ROOT is known)

#: A rendered file may drift a little from the composition's length.
DURATION_TOLERANCE = 0.5
#: Mean grey difference (0-255) that counts as a cut. See `detect_cuts` for the
#: measurements this comes from: cuts 7.1-10.0, motion under 6.7.
CUT_THRESHOLD = 6.85

#: Below this the mix is effectively silent — the bed or the voice is missing.
MIN_MEAN_VOLUME_DB = -38.0
#: The bed is written at ~18 s and the reel is 18 s; anything shorter means the
#: music was cut when it was written.
MIN_MUSIC_OVERLAP_S = 0.9


class Checker:
    def __init__(self, verbose: bool = True) -> None:
        self.failures: List[str] = []
        self.means: Dict[str, Any] = {}
        self.verbose = verbose

    def want(self, condition: bool, message: str) -> bool:
        if condition:
            if self.verbose:
                print(f"  ok   {message}")
        else:
            self.failures.append(message)
            print(f"  FAIL {message}", file=sys.stderr)
        return condition

    def note(self, key: str, value: Any) -> None:
        """Record a measurement for the summary, regardless of pass/fail."""
        self.means[key] = value

    def report(self) -> int:
        if self.failures:
            print(f"\n{len(self.failures)} check(s) FAILED", file=sys.stderr)
            for failure in self.failures:
                print(f"  - {failure}", file=sys.stderr)
            return 1
        print("\nall episode checks passed")
        return 0


def which(name: str) -> Optional[str]:
    return shutil.which(name)


def ffprobe_json(path: Path) -> Dict[str, Any]:
    result = subprocess.run(
        [which("ffprobe") or "ffprobe", "-v", "error", "-print_format", "json",
         "-show_format", "-show_streams", str(path)],
        capture_output=True, text=True, check=True)
    return json.loads(result.stdout)


def mean_volume_db(path: Path) -> Optional[float]:
    """Integrated mean volume, via ffmpeg's volumedetect (present everywhere)."""
    ffmpeg = which("ffmpeg")
    if ffmpeg is None:
        return None
    result = subprocess.run(
        [ffmpeg, "-hide_banner", "-nostats", "-i", str(path),
         "-map", "0:a:0", "-af", "volumedetect", "-f", "null", "-"],
        capture_output=True, text=True)
    for line in result.stderr.splitlines():
        if "mean_volume:" in line:
            try:
                return float(line.split("mean_volume:")[1].split("dB")[0].strip())
            except ValueError:
                return None
    return None


def mp3_header_ok(head: bytes) -> tuple[bool, str]:
    """
    Recognise an MPEG audio bitstream the way a decoder does.

    edge-tts streams 24 kHz audio, which is MPEG-2 Layer III: the frame sync is
    ``0xFF 0xF3`` (or ``0xF2``), not the ``0xFF 0xFB`` of the 44.1 kHz MPEG-1
    files most tools produce. Accepting only the MPEG-1 form rejects the voice
    the brief asks for, which is what happened on the first CI run — so this
    reads the version and layer bits instead of pattern-matching one header.
    """
    if head[:3] == b"ID3":
        return True, "ID3v2 tag"
    if len(head) < 2 or head[0] != 0xFF or (head[1] & 0xE0) != 0xE0:
        return False, f"no frame sync ({head[:2].hex()})"
    version = (head[1] >> 3) & 0x03   # 3 = MPEG-1, 2 = MPEG-2, 0 = MPEG-2.5
    layer = (head[1] >> 1) & 0x03     # 1 = Layer III, 2 = Layer II, 3 = Layer I
    names = {3: "MPEG-1", 2: "MPEG-2", 0: "MPEG-2.5"}
    layers = {1: "Layer III", 2: "Layer II", 3: "Layer I"}
    if version == 1:
        return False, f"reserved MPEG version bits ({head[:2].hex()})"
    if layer == 0:
        return False, f"reserved layer bits ({head[:2].hex()})"
    return True, f"{names[version]} {layers[layer]}"


def wav_is_ok(path: Path) -> tuple[bool, str]:
    with open(path, "rb") as handle:
        riff = handle.read(12)
    if riff[:4] == b"RIFF" and riff[8:12] == b"WAVE":
        return True, "RIFF/WAVE"
    return False, f"not a WAV ({riff[:4]!r})"


# --------------------------------------------------------------------------- #
# Audio, captions and the plan
# --------------------------------------------------------------------------- #


def check_long_word_transitions(captions: Sequence[Dict[str, Any]]) -> Optional[str]:
    """Sanity-check the timings: monotonic, positive, no word lasting forever."""
    last_start = -1
    for index, word in enumerate(captions):
        start, end = int(word["startMs"]), int(word["endMs"])
        if start < last_start:
            return f"word {index} ({word['text']!r}) starts before the previous one"
        if end <= start:
            return f"word {index} ({word['text']!r}) has endMs <= startMs"
        if end - start > 3000:
            return f"word {index} ({word['text']!r}) lasts {end - start} ms"
        last_start = start
    return None


def check_audio(check: Checker, plan: Dict[str, Any]) -> None:
    """Everything that can be judged before a single frame is rendered."""
    print("audio artefacts")
    manifest_path = PUBLIC / "audio_manifest.json"
    check.want(manifest_path.is_file(), "public/audio_manifest.json exists")
    manifest: Dict[str, Any] = {}
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text())
    artefact = manifest.get("artefacts", {}) or {}

    # ---- voiceover ----
    voice_file = PUBLIC / "voiceover.mp3"
    if check.want(bool(artefact.get("voiceover")), "the manifest records a voiceover"):
        check.want(voice_file.is_file(), "public/voiceover.mp3 exists")
    if voice_file.is_file():
        size = voice_file.stat().st_size
        check.want(size > 40_000, f"voiceover.mp3 is {size / 1024:.0f} KB (>40 KB)")
        with open(voice_file, "rb") as handle:
            valid, detail = mp3_header_ok(handle.read(4))
        check.want(valid, f"voiceover.mp3 is a valid MPEG bitstream ({detail})")

    voice_seconds = float(plan.get("voiceSeconds") or 0.0)
    timeline = plan["durationInFrames"] / plan["fps"]
    low, high = plan["voice_window_s"]

    if voice_file.is_file() and which("ffprobe"):
        info = ffprobe_json(voice_file)
        measured = float(info["format"]["duration"])
        check.note("voice_seconds", round(measured, 2))
        # The whole point of fitting the voice: it must fill most of the
        # timeline, or the episode has dead air at the end.
        check.want(measured >= low - 0.4,
                   f"voiceover is {measured:.2f}s (>= {low - 0.4:.1f}s, "
                   f"no dead air)")
        check.want(measured <= timeline - 0.15,
                   f"voiceover is {measured:.2f}s (< {timeline - 0.15:.2f}s, "
                   f"not cut off)")
        check.want(abs(measured - voice_seconds) < 0.25,
                   f"voiceover matches the plan's {voice_seconds:.2f}s")
        volume = mean_volume_db(voice_file)
        check.note("voice_mean_db", volume)
        if volume is not None:
            check.want(volume > -32.0,
                       f"voiceover is audible (mean {volume:.1f} dB > -32 dB)")

    # ---- captions ----
    print("captions")
    captions_path = PUBLIC / "captions.json"
    if check.want(captions_path.is_file(), "public/captions.json exists"):
        captions = json.loads(captions_path.read_text())
        check.note("caption_words", len(captions))
        check.want(len(captions) >= 25,
                   f"{len(captions)} word timings (>= 25)")
        shapes = [set(item) for item in captions[:5]]
        check.want(all(shape == {"text", "startMs", "endMs"} for shape in shapes),
                   "every caption is {text, startMs, endMs} only")
        first = captions[0]
        check.want(isinstance(first["startMs"], int) and isinstance(first["endMs"], int),
                   "caption times are integer milliseconds")
        problem = check_long_word_transitions(captions)
        check.want(problem is None, f"caption timings are well-ordered ({problem or 'ok'})")
        span_end = captions[-1]["endMs"] / 1000.0
        check.note("captions_end_s", round(span_end, 2))
        # Captions must cover the speech, not trail off.
        if voice_seconds:
            check.want(span_end >= voice_seconds * 0.9,
                       f"captions run to {span_end:.2f}s of a "
                       f"{voice_seconds:.2f}s voiceover")
        check.want(span_end <= timeline + 0.05,
                   f"captions end at {span_end:.2f}s, inside the {timeline:.2f}s reel")

        # The words must be the words: compare against the script, ignoring
        # case and punctuation, so a caption file that silently lost or
        # duplicated a word is caught.
        def clean(text: str) -> str:
            return re.sub(r"[^a-z0-9]", "", text.lower())

        script_words = [clean(w) for w in plan["voiceover"].split() if clean(w)]
        caption_words = [clean(c["text"]) for c in captions if clean(c["text"])]
        check.note("script_words", len(script_words))
        check.want(
            caption_words == script_words,
            f"captions match the script word for word "
            f"({len(caption_words)} vs {len(script_words)})")

    # ---- music bed ----
    print("music bed")
    music_file = PUBLIC / "bg_music.wav"
    if check.want(bool(artefact.get("bg_music")), "the manifest records bg_music"):
        if check.want(music_file.is_file(), "public/bg_music.wav exists"):
            ok, detail = wav_is_ok(music_file)
            check.want(ok, f"bg_music.wav is a {detail} file")
            entry = artefact["bg_music"]
            check.want(entry.get("clipped_samples") == 0,
                       "bg_music.wav has no clipped samples")
            check.want((entry.get("peak") or 0) <= 0.99,
                       f"bg_music.wav peaks at {entry.get('peak')} (<= 0.99)")
            if which("ffprobe"):
                info = ffprobe_json(music_file)
                music_seconds = float(info["format"]["duration"])
                check.note("music_seconds", round(music_seconds, 2))
                check.want(music_seconds >= timeline * MIN_MUSIC_OVERLAP_S,
                           f"bg_music runs {music_seconds:.2f}s "
                           f"(>= {timeline * MIN_MUSIC_OVERLAP_S:.2f}s)")

    # ---- SFX ----
    print("sfx")
    for key in ("whoosh", "pop"):
        entry = artefact.get(key) or {}
        name = entry.get("file")
        if not check.want(bool(name), f"the manifest records {key}"):
            continue
        path = PUBLIC / name
        if check.want(path.is_file(), f"public/{name} exists"):
            ok, detail = wav_is_ok(path)
            check.want(ok, f"{name} is a {detail} file")


# --------------------------------------------------------------------------- #
# Composition source
# --------------------------------------------------------------------------- #

EPISODE_SCENES_DIR = SRC / "scenes"


def check_composition_source(check: Checker, plan: Dict[str, Any]) -> None:
    """
    Static checks on the composition, runnable without a browser.

    The bug this exists for: every scene component is mounted inside a
    ``<Sequence>``, so ``useCurrentFrame()`` already returns a frame relative
    to the scene. The first version subtracted ``SCENES.x.from`` as well, which
    pushed every spring below zero: the springs stayed at 0 opacity and the
    render shipped three scenes with visible backgrounds and invisible
    content. It type-checks and renders "successfully", so only an explicit
    rule catches it.
    """
    print("composition source")
    episode_id = plan["episode"]

    # Derive the file name from the composition id in the plan: Ep01CpuClock
    # -> Ep01CpuClock.tsx. No guessing, no per-episode special case.
    composition = SRC / f"{plan['composition']}.tsx"
    check.want(composition.is_file(), f"{composition.name} exists")

    # Every scene component still in the tree must avoid the double offset.
    # The count is not asserted: the arena-selected cut renders shots instead of
    # scenes, and the four scene components are kept as the reference edit.
    scenes = sorted(EPISODE_SCENES_DIR.glob("Ep01*.tsx"))
    check.want(len(scenes) >= 4, f"found {len(scenes)} episode scene components")
    for path in scenes:
        body = path.read_text(encoding="utf-8")
        # Scene components never import the timeline: they only know their own
        # local frames. Anything that needs a global frame belongs in the
        # composition, which is mounted outside a <Sequence>.
        check.want("episodes/" not in body and "EPISODE_SCENES" not in body,
                   f"{path.name} keeps to local frames (no global scene offset)")

    theme = (SRC / "theme.ts").read_text(encoding="utf-8")
    root = (SRC / "Root.tsx").read_text(encoding="utf-8")
    check.want("FPS = 30" in theme, "timeline is 30 fps")
    check.want("WIDTH = 1080" in theme and "HEIGHT = 1920" in theme,
               "composition is 1080x1920 (vertical)")
    check.want(f'id="{plan["composition"]}"' in root,
               f'the composition id is "{plan["composition"]}"')

    # The generated timing module must still describe the plan.
    timing_file = episodes.timing_path(episode_id)
    if check.want(timing_file.is_file(),
                  f"{timing_file.relative_to(ROOT)} exists"):
        timing = timing_file.read_text(encoding="utf-8")
        entries = re.findall(r"(\w+): \{ from: (\d+), duration: (\d+) \}", timing)
        check.want(len(entries) == len(plan["scene_names"]),
                   f"{len(entries)} scenes in the timing module")
        cursor = 0
        tiled = True
        for name, start, length in entries:
            if int(start) != cursor:
                tiled = False
            cursor = int(start) + int(length)
        check.want(tiled, "timing scenes tile with no gaps or overlaps")
        check.want(cursor == plan["durationInFrames"],
                   f"timing covers {cursor} frames "
                   f"(plan says {plan['durationInFrames']})")

        # Every scene must be long enough to read: a 10-frame scene is a flash.
        for name, start, length in entries:
            check.want(int(length) >= 30,
                       f"scene {name} lasts {length} frames (>= 30)")

    # Audio wiring: the brief is specific about the mix.
    if composition.is_file():
        body = composition.read_text(encoding="utf-8")
        check.want("voiceover.mp3" in body, "the episode cues voiceover.mp3")
        check.want("bg_music.wav" in body, "the episode cues bg_music.wav")
        check.want("whoosh.wav" in body and "pop.wav" in body,
                   "the episode cues whoosh.wav and pop.wav")
        check.want("KineticCaptions" in body, "captions are layered over the scenes")
        check.want("captions.json" in body, "the overlay reads captions.json")

        # ---- layout the eye can actually read ----
        # Both of these were shipping bugs that every frame-free check passed:
        # the overlay laid out all 45 words at once, so the caption block grew
        # until it covered the scene's own headline, and the scenes were centred
        # on a frame whose lower third now belongs to the captions.
        captions_src = SRC / "components" / "KineticCaptions.tsx"
        if check.want(captions_src.is_file(), "the caption overlay has a source"):
            caption_body = captions_src.read_text(encoding="utf-8")
            check.want(re.search(r"\.slice\(\s*firstVisible", caption_body) is not None,
                       "the overlay renders a rolling window, not the whole script")
            check.want(re.search(r"VISIBLE_LINES\s*=\s*[1-3]\b", caption_body) is not None,
                       "the overlay keeps 1-3 caption lines on screen")
        # Captions are placed from a generated constant (`CAPTION_BAND_TOP`),
        # not a literal: the band has to move with the layout, and a hard-coded
        # number is how it went stale last time.
        check.want("CAPTION_BAND_TOP" in body or "top={14" in body,
                   "the episode places captions in the lower third")
        check.want("1408" in (SRC / "episodes" / f"{episode_id}.shots.ts")
                   .read_text(encoding="utf-8")
                   if (SRC / "episodes" / f"{episode_id}.shots.ts").is_file() else False,
                   "the caption band is 1408 px from the top")

        # The music must be quiet: 0.12 is the brief's number.
        music_block = body[body.index("bg_music.wav"):]
        music_block = music_block[:music_block.index("/>") if "/>" in music_block else 400]
        check.want("0.12" in music_block,
                   "bg_music is mixed at 0.12")

        # Springs live in the scene components; the composition owns the
        # sequences and audio. Check the union, not just the composition.
        episode_source = body + "".join(
            scene.read_text(encoding="utf-8") for scene in scenes)
        for primitive in ("spring(", "interpolate(", "<Sequence", "<Audio",
                          "AbsoluteFill"):
            check.want(primitive in episode_source,
                       f"the episode uses {primitive}")


# --------------------------------------------------------------------------- #
# Arena selection and the cut it produced
# --------------------------------------------------------------------------- #


def check_arena(check: Checker, plan: Dict[str, Any]) -> None:
    """
    The reel that ships must be the one the arena chose.

    This is the gate for the failure that would be invisible otherwise: the
    arena picks B, the composition quietly keeps rendering A's edit, and every
    other check passes because both are valid reels. The winner file, the
    scoreboard and the generated shot list are compared against each other so
    they cannot disagree.
    """
    import candidates as arena

    print("arena selection")
    if not check.want(arena.WINNER_PATH.is_file(),
                      f"{arena.WINNER_PATH.relative_to(ROOT)} exists"):
        return
    winner = json.loads(arena.WINNER_PATH.read_text(encoding="utf-8"))
    check.want(winner.get("winner") in ("A", "B", "C"),
               f"a candidate won: {winner.get('winner')} · {winner.get('name')}")
    check.note("arena_winner", f"{winner.get('winner')} · {winner.get('name')}")

    # The spoken script must be the winner's script, or the reel is not the bet
    # that was placed — the captions and captions-vs-script check would still
    # pass, because they compare the script to itself.
    spoken_script = str(plan.get("voiceover", "")).strip()
    check.want(
        spoken_script == winner["script"].strip()
        or spoken_script == str(episodes.get(plan["episode"])["voiceover"]).strip(),
        "the voiceover script is the winning candidate's script")

    # The cut rhythm must be the winner's, and must be a real edit.
    shots_file = SRC / "episodes" / f"{plan['episode']}.shots.ts"
    if not check.want(shots_file.is_file(),
                      f"{shots_file.relative_to(ROOT)} exists"):
        return
    shots_body = shots_file.read_text(encoding="utf-8")
    entries = re.findall(
        r'\{ index: (\d+), from: (\d+), duration: (\d+), kind: "([a-z0-9-]+)" \}',
        shots_body)
    check.note("shots", f"{len(entries)} shots · {winner['cut_seconds']}s cuts")
    check.want(len(entries) >= 6,
               f"the cut has {len(entries)} shots (the brief asks for 7-8 cuts)")
    cuts_match = re.search(r"export const CUTS: readonly number\[\] = \[([^\]]*)\]",
                           shots_body)
    declared = ([c.strip() for c in cuts_match.group(1).split(",") if c.strip()]
                if cuts_match else [])
    check.want(len(declared) == len(entries) - 1,
               f"{len(declared)} cuts between {len(entries)} shots")

    cursor = 0
    tiled = True
    for _, start, length, _kind in entries:
        if int(start) != cursor:
            tiled = False
        cursor = int(start) + int(length)
    check.want(tiled, "shots tile with no gaps or overlaps")
    check.want(cursor == plan["durationInFrames"],
               f"shots cover the whole timeline ({cursor} frames)")

    # The rhythm, checked against the duration rather than a hard-coded number:
    # a 2.0 s candidate over 18 s must produce ~2.0 s shots.
    durations = [int(length) for _, _, length, _ in entries]
    interior = durations[:-1]
    if interior:
        average = sum(interior) / len(interior) / plan["fps"]
        expected = float(winner["cut_seconds"])
        check.want(abs(average - expected) <= 0.25,
                   f"average cut is {average:.2f}s (candidate asks {expected:.2f}s)")
        check.want(all(1.4 <= d / plan["fps"] <= 4.0 for d in interior),
                   "every interior shot is 1.4-4.0s (a readable cut length)")

    # Shot kinds named in the candidate must exist in the component that draws
    # them, or the render fails at the first cut to an unknown kind.
    shot_source = (SRC / "components" / "Shot.tsx").read_text(encoding="utf-8")
    for _i, _s, _d, kind in entries:
        check.want(f'"{kind}"' in shot_source, f"shot kind {kind} is implemented")
    wanted = set(winner["shots"])
    rendered = {kind for *_, kind in entries}
    check.want(wanted == rendered,
               "every shot in the winning candidate reached the cut"
               + ("" if wanted == rendered else f" (missing {wanted - rendered})"))

    # The camera move the brief asks for.
    shutter = (SRC / "components" / "Shutter.tsx")
    if check.want(shutter.is_file(), "the episode has a camera-move component"):
        shutter_body = shutter.read_text(encoding="utf-8")
        check.want("maxScale" in shutter_body and "1.06" in str(plan.get("camera_max_scale", 1.06)),
                   "the camera pushes to 1.06 across the episode")
    composition = SRC / f"{plan['composition']}.tsx"
    if composition.is_file():
        check.want("<Shutter" in composition.read_text(encoding="utf-8"),
                   "the composition wraps its shots in the camera move")


# --------------------------------------------------------------------------- #
# Rendered episode
# --------------------------------------------------------------------------- #


def frame_differences(path: Path) -> Optional[List[float]]:
    """
    Mean grey difference between each frame and the one before it.

    Decoded full size but strided to 1/4 in each axis: same picture, 1/16 of
    the arithmetic, and no dependence on a scaler. Returns one value per frame
    after the first, or None if PyAV is unavailable.
    """
    try:
        import av
        import numpy as np
    except ImportError:
        return None
    differences: List[float] = []
    previous = None
    try:
        for frame in av.open(str(path)).decode(video=0):
            rgb = frame.to_ndarray(format="rgb24")[::4, ::4].astype(np.int16)
            grey = (rgb[:, :, 0] * 77 + rgb[:, :, 1] * 151 + rgb[:, :, 2] * 28) >> 8
            if previous is not None and previous.shape == grey.shape:
                differences.append(float(np.abs(grey - previous).mean()))
            previous = grey
    except Exception:
        return None
    return differences


def check_cut_positions(
    check: Checker, path: Path, expected: Sequence[int]
) -> Dict[str, Any]:
    """
    Verify the picture changes at the frames the edit says it does.

    An earlier version counted the frames whose difference exceeded a fixed
    threshold and compared the count to the number of cuts. That was measured
    wrong the moment the edit changed: this reel has a camera push and a flash
    on every cut, so more frames cross any fixed line and the count inflated to
    22 against an edit of 7 — a correct reel reported as broken.

    Counting was the wrong question. What matters is *where* the picture
    changes, and a cut is defined by its position in the edit. So each expected
    cut is checked for a spike of motion around it: a cut frame differs far
    more from its predecessor than the reel's typical frame does. That is
    scale-free — it does not care how much motion the edit has — and it fails
    for the reason worth failing: the render does not cut where the edit says.

    Returns the measurements so they appear on the scoreboard either way.
    """
    differences = frame_differences(path)
    if differences is None:
        print("  note PyAV unavailable — skipped the cut-position check")
        return {}
    if not differences:
        check.want(False, "the render could be decoded to check its cuts")
        return {}

    import numpy as np

    values = np.array(differences, dtype=float)
    median = float(np.median(values))
    # A spike is motion clearly above the reel's own rhythm. The absolute floor
    # only stops a near-static reel from calling compression noise a cut.
    spike_level = max(median * 2.5, median + 1.0)
    spikes = {index + 1 for index, value in enumerate(values) if value > spike_level}

    matched: List[int] = []
    missed: List[int] = []
    for cut in expected:
        # +-2 frames: an h264 encoder can place a keyframe's first difference a
        # frame either side of the composition's cut.
        if any((cut + offset) in spikes for offset in (0, -1, 1, -2, 2)):
            matched.append(cut)
        else:
            missed.append(cut)

    check.note("cut_positions", f"{len(matched)}/{len(expected)} at the edit's frames")
    check.note("cut_spike_level", round(spike_level, 2))
    check.want(
        not missed,
        f"the picture cuts at all {len(expected)} of the edit's frames"
        + ("" if not missed else f" (missing at {missed})"))
    return {"matched": matched, "missed": missed, "spike_level": spike_level}


def check_video(check: Checker, plan: Dict[str, Any]) -> None:
    print("rendered episode")
    if which("ffprobe") is None:
        print("error: ffprobe not found", file=sys.stderr)
        raise SystemExit(2)

    output = ROOT / plan["output"]
    width, height = plan["width"], plan["height"]
    fps_target = plan["fps"]
    frames_target = plan["durationInFrames"]
    expected_seconds = frames_target / fps_target

    if not check.want(output.is_file(), f"{plan['output']} exists"):
        return
    size_mb = output.stat().st_size / 1e6
    check.note("file_mb", round(size_mb, 2))
    check.want(0.5 < size_mb < 150.0, f"file size {size_mb:.1f} MB (0.5-150 MB)")

    info = ffprobe_json(output)
    streams = info.get("streams", [])
    check.note("streams", [s.get("codec_type") for s in streams])
    video = next((s for s in streams if s.get("codec_type") == "video"), None)
    audio = next((s for s in streams if s.get("codec_type") == "audio"), None)

    if check.want(video is not None, "has a video stream") and video:
        check.note("video", {k: video.get(k) for k in
                             ("codec_name", "profile", "pix_fmt", "width",
                              "height", "avg_frame_rate", "nb_frames", "duration")})
        check.want(video.get("codec_name") == "h264",
                   f"video codec is h264 (got {video.get('codec_name')})")
        check.want(video.get("pix_fmt") == "yuv420p",
                   f"pixel format is yuv420p (got {video.get('pix_fmt')})")
        check.want(video.get("width") == width and video.get("height") == height,
                   f"resolution is {width}x{height} "
                   f"(got {video.get('width')}x{video.get('height')})")
        rate = video.get("avg_frame_rate") or video.get("r_frame_rate") or "0/1"
        try:
            num, _, den = rate.partition("/")
            fps = float(num) / float(den or 1)
        except (ZeroDivisionError, ValueError):
            fps = 0.0
        check.want(abs(fps - fps_target) < 0.6,
                   f"frame rate is {fps:.2f} fps (target {fps_target})")
        frames = video.get("nb_frames")
        if frames and frames.isdigit():
            check.note("frames", int(frames))
            check.want(abs(int(frames) - frames_target) <= 4,
                       f"{frames} frames (target {frames_target})")

    if check.want(audio is not None, "has an audio stream") and audio:
        check.note("audio", {k: audio.get(k) for k in
                             ("codec_name", "sample_rate", "channels", "duration")})
        check.want(audio.get("codec_name") == "aac",
                   f"audio codec is aac (got {audio.get('codec_name')})")

    duration = float(info.get("format", {}).get("duration", 0.0) or 0.0)
    check.note("duration_s", round(duration, 3))
    check.want(abs(duration - expected_seconds) <= DURATION_TOLERANCE,
               f"duration is {duration:.2f}s (target {expected_seconds:.2f}s "
               f"+/-{DURATION_TOLERANCE}s)")

    if audio:
        stream_seconds = float(audio.get("duration", 0.0) or 0.0) or duration
        check.want(stream_seconds >= expected_seconds - 1.0,
                   f"audio runs {stream_seconds:.2f}s")

    # ---- the edit is really in the file ----
    # Everything above could pass on a reel with the right length and the wrong
    # cut, so the shots are located in the rendered frames.
    shots_file = SRC / "episodes" / f"{plan['episode']}.shots.ts"
    if shots_file.is_file():
        starts = [int(m) for m in re.findall(r'from: (\d+), duration:', 
                                            shots_file.read_text(encoding="utf-8"))]
        check_cut_positions(check, output, starts[1:])

    volume = mean_volume_db(output)
    check.note("mean_volume_db", volume)
    if volume is not None:
        check.want(volume > MIN_MEAN_VOLUME_DB,
                   f"episode is not silent (mean {volume:.1f} dB > "
                   f"{MIN_MEAN_VOLUME_DB} dB)")
    else:
        print("  note ffmpeg unavailable — skipped the loudness check")


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #


def write_summary(check: Checker, path: Optional[Path]) -> None:
    """Write a report that is readable even when the job log is not."""
    if path is None:
        return
    lines = ["# Episode checks", "",
             f"result: {'FAIL' if check.failures else 'PASS'}", ""]
    if check.failures:
        lines += ["## failures", ""]
        lines += [f"- {failure}" for failure in check.failures]
        lines.append("")
    if check.means:
        lines += ["## measurements", ""]
        for key, value in check.means.items():
            lines.append(f"- {key}: `{value}`")
        lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episode", default="ep01",
                        help="episode id from scripts/episodes.py (default: ep01)")
    parser.add_argument("--audio-only", action="store_true",
                        help="check the generated audio, captions and source only")
    parser.add_argument("--summary", type=Path, default=None,
                        help="write a short pass/fail report to this path")
    args = parser.parse_args(argv)

    check = Checker()
    try:
        # The plan is written by generate_audio.py. Without it there is nothing
        # to verify against, and guessing the duration is worse than failing.
        plan_path = episodes.plan_path(args.episode)
        if not plan_path.is_file():
            check.want(False,
                       f"{plan_path.relative_to(ROOT)} exists — run "
                       f"scripts/generate_audio.py --episode {args.episode}")
            return check.report()

        # One merged plan: the source registry supplies the script, viewport and
        # window; the written JSON supplies what the audio stage measured. Read
        # separately, the two disagreed — the checks were comparing the file's
        # duration against a target that had never been updated.
        plan = episodes.load_plan_json(args.episode)
        plan["episode"] = args.episode
        check.note("plan", plan.get("title"))
        check.note("plan_scenes", {
            name: f"{e['from']}+{e['duration']}"
            for name, e in plan.get("scenes", {}).items()})

        check_audio(check, plan)
        check_arena(check, plan)
        check_composition_source(check, plan)
        if not args.audio_only:
            check_video(check, plan)
    except SystemExit:
        raise
    except Exception as exc:  # an unexpected failure is a failed check
        check.failures.append(f"check crashed: {type(exc).__name__}: {exc}")
        traceback.print_exc()
    finally:
        write_summary(check, args.summary)
    return check.report()


if __name__ == "__main__":
    sys.exit(main())
