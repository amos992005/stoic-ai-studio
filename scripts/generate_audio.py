#!/usr/bin/env python3
"""
Build an episode's audio: voiceover, word-level captions, music bed and SFX.

Two kinds of audio, two very different requirements:

*  **Voiceover** (``public/voiceover.mp3``) is synthesised by ``edge-tts``,
   which streams MP3 from Microsoft's speech endpoint. That needs outbound
   network access, so this script is written to fail with a clear message
   rather than emit a silent track — a reel with no narration should never
   pass as "done". Pass ``--allow-missing-voice`` (CI does not) if you only
   want the SFX while iterating offline.

*  **Word-level captions** (``public/captions.json``) come from the same
   stream: requesting ``boundary="WordBoundary"`` makes edge-tts emit one
   ``WordBoundary`` chunk per spoken word with a 100 ns-tick offset and
   duration. Those become ``{text, startMs, endMs}`` — the exact numbers the
   kinetic caption overlay animates to, so there is no re-alignment guesswork.

*  **Music and SFX** (``public/bg_music.wav``, ``whoosh.wav``, ``pop.wav``,
   ``riser.wav``) are synthesised from maths with numpy/scipy: no samples, no
   licensing, no network. 48 kHz mono WAV, so Chrome needs no extra codec.

The voiceover is *fitted* to the episode's target length by re-synthesising at
a different speaking rate until it lands inside a window. An 18 s reel with a
15 s voice leaves dead air, which is exactly the failure this avoids.

Everything is written to paths recorded in ``public/audio_manifest.json`` so
``check_audio.py`` (CI) can verify the artefacts instead of trusting this
module's exit code.

Usage::

    python scripts/generate_audio.py --episode ep01      # everything
    python scripts/generate_audio.py --episode ep01 --sfx-only   # offline
"""

from __future__ import annotations

import argparse
import asyncio
import json
import subprocess
import sys
import tempfile
import time
import wave
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import signal

import candidates
import episodes

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #

ROOT = Path(__file__).resolve().parent.parent
PUBLIC = ROOT / "remotion" / "public"

SAMPLE_RATE = 48_000
MANIFEST = PUBLIC / "audio_manifest.json"

VOICE_FILE = PUBLIC / "voiceover.mp3"
CAPTIONS_FILE = PUBLIC / "captions.json"
MUSIC_FILE = PUBLIC / "bg_music.wav"
WHOOSH_FILE = PUBLIC / "whoosh.wav"
POP_FILE = PUBLIC / "pop.wav"
RISER_FILE = PUBLIC / "riser.wav"

VOICE_PITCH = "+0Hz"

#: The music bed has to sit *under* a voice at 12% in the mix, so it is written
#: with a peak well below the SFX: headroom for the pad's slow swell without
#: ever competing with the narration.
MUSIC_PEAK = 0.52

#: Musical constants for the bed: A minor. The tempo comes from the plan
#: (128 BPM for this episode) — a pulse has to be set by the edit it sits under,
#: not by taste, or the cuts stop landing on the beat.
MUSIC_ROOT_HZ = 55.0          # A1
MUSIC_BPM = 128.0

# The web build only ever triggers this via ``--allow-missing-voice``; CI runs
# the default path, where a network failure is fatal.
VOICE_HINT = (
    "edge-tts streams from Microsoft's speech endpoint "
    "(speech.platform.bing.com:443). If this machine is offline or behind an "
    "egress allowlist, run `python scripts/generate_audio.py --sfx-only` to "
    "build the SFX while iterating, and let CI produce the voiceover."
)


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #


def log(message: str) -> None:
    print(f"[audio] {message}", flush=True)


def ensure_public() -> None:
    PUBLIC.mkdir(parents=True, exist_ok=True)


def write_wav(path: Path, samples: np.ndarray, peak: float = 0.89) -> Path:
    """
    Write float samples in [-1, 1] as 16-bit mono PCM.

    Normalised to ``peak`` rather than 1.0 so that three SFX layered under a
    voiceover cannot clip when Chrome sums them.
    """
    data = np.asarray(samples, dtype=np.float64).ravel()
    if data.size == 0:
        raise ValueError(f"{path.name}: no samples to write")
    data = np.clip(data, -1.0, 1.0)
    high = float(np.max(np.abs(data)))
    if high > 0:
        data = data * (peak / high)
    pcm = np.round(data * 32767.0).astype("<i2")
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(SAMPLE_RATE)
        handle.writeframes(pcm.tobytes())
    log(f"wrote {path.relative_to(ROOT)} ({pcm.size / SAMPLE_RATE:.2f}s, "
        f"{path.stat().st_size / 1024:.0f} KB)")
    return path


def _wav_peak(path: Path) -> Tuple[float, int]:
    """
    Peak amplitude and count of full-scale samples in a 16-bit WAV.

    Used to prove the music bed cannot clip: it is destined for a mix under a
    voice, and Chrome does not limit, so a hot bed would distort the whole
    episode even though the source numbers looked fine.
    """
    with wave.open(str(path), "rb") as handle:
        frames = handle.readframes(handle.getnframes())
    data = np.frombuffer(frames, dtype="<i2").astype(np.float64)
    # Integer full scale is 32767; treat anything within one LSB as clipped.
    return float(np.max(np.abs(data)) / 32767.0), int(np.sum(np.abs(data) >= 32767))


def t_axis(seconds: float) -> np.ndarray:
    return np.arange(int(seconds * SAMPLE_RATE), dtype=np.float64) / SAMPLE_RATE


def fade(samples: np.ndarray, attack: float, release: float) -> np.ndarray:
    """Apply a linear attack/release so no SFX ever starts or ends on a click."""
    out = samples.copy()
    a = min(int(attack * SAMPLE_RATE), out.size // 2)
    r = min(int(release * SAMPLE_RATE), out.size // 2)
    if a > 0:
        out[:a] *= np.linspace(0.0, 1.0, a)
    if r > 0:
        out[-r:] *= np.linspace(1.0, 0.0, r)
    return out


# --------------------------------------------------------------------------- #
# SFX synthesis
# --------------------------------------------------------------------------- #


def build_whoosh() -> np.ndarray:
    """
    A 0.85 s air-swipe: filtered noise whose cutoff sweeps up and back down.

    Noise through a band-pass whose centre frequency moves is the classic
    whoosh; doing it with ``signal.sosfilt`` per-block keeps it stable. The
    centre sweeps 320 Hz -> 4.2 kHz in the first third, then falls away, which
    reads as a fast object passing the listener.
    """
    duration = 0.85
    t = t_axis(duration)
    progress = t / duration

    rng = np.random.default_rng(7)
    noise = rng.standard_normal(t.size)

    # Sweep the band-pass centre, then collapse it so the tail dies out.
    centres = 320.0 * (4.2e3 / 320.0) ** np.minimum(progress * 2.4, 1.0)
    centres = centres * np.where(progress < 0.72, 1.0,
                                 np.maximum(0.12, 1.0 - (progress - 0.72) * 3.2))

    # Re-filter in short blocks so the centre can move; overlap-add the blocks.
    block = 512
    out = np.zeros_like(noise)
    window = np.hanning(block)
    for start in range(0, t.size - block, block // 2):
        centre = float(centres[start])
        low = max(centre / 2.2, 80.0)
        high = min(centre * 2.2, SAMPLE_RATE / 2 - 200.0)
        sos = signal.butter(2, [low, high], btype="bandpass", fs=SAMPLE_RATE,
                            output="sos")
        chunk = signal.sosfilt(sos, noise[start:start + block]) * window
        out[start:start + block] += chunk

    # A breath of low end gives the swipe weight on phone speakers.
    out = out / (np.max(np.abs(out)) or 1.0)
    body = np.sin(2 * np.pi * 90.0 * t) * np.exp(-t * 5.5) * 0.28
    out = out * np.exp(-progress * 1.4) + body
    return fade(out, 0.012, 0.12)


def build_pop() -> np.ndarray:
    """
    A 0.22 s UI pop: a pitch-dropping sine with a fast click on the front.

    Two components — a 60 ms noise click (the "tick") and a sine gliding
    880 Hz -> 420 Hz with an exponential decay (the "body") — is exactly how
    interface pops are made, and it cuts through a voiceover without masking
    it because the energy sits above 400 Hz.
    """
    duration = 0.22
    t = t_axis(duration)

    glide = 880.0 * (420.0 / 880.0) ** (t / duration)
    phase = 2 * np.pi * np.cumsum(glide) / SAMPLE_RATE
    body = np.sin(phase) * np.exp(-t * 16.0)

    rng = np.random.default_rng(3)
    click = rng.standard_normal(t.size) * np.exp(-t * 320.0) * 0.5

    # A little second harmonic keeps it from sounding like a test tone.
    body += 0.25 * np.sin(2 * phase) * np.exp(-t * 22.0)
    return fade(body + click, 0.002, 0.05)


def build_riser() -> np.ndarray:
    """
    A 1.9 s riser for the outro: a sawtooth climbing a fifth, swelling wide.

    Used under the CTA so the last three seconds lift instead of just sitting
    there. Two detuned saws panned together give the "wide" feel without any
    stereo file complexity.
    """
    duration = 1.9
    t = t_axis(duration)
    progress = t / duration

    def saw(freq: np.ndarray) -> np.ndarray:
        phase = np.cumsum(freq) / SAMPLE_RATE
        return 2.0 * (phase - np.floor(phase + 0.5))

    base = 110.0 * (1.5 ** (progress ** 1.6))
    tone = saw(base) + 0.6 * saw(base * 1.004) + 0.35 * saw(base * 0.5)
    # Low-pass opens as it climbs: dark at the bottom, bright at the top.
    tone = np.tanh(tone * (1.2 + 2.4 * progress))
    swell = np.linspace(0.05, 1.0, t.size) ** 1.8

    rng = np.random.default_rng(11)
    air = rng.standard_normal(t.size) * progress ** 2 * 0.18
    sos = signal.butter(2, 2500.0, btype="highpass", fs=SAMPLE_RATE,
                        output="sos")
    air = signal.sosfilt(sos, air)

    return fade(tone * swell * 0.8 + air, 0.05, 0.25)


def build_bg_music(duration: float, bpm: float = MUSIC_BPM) -> np.ndarray:
    """
    The dark-tech ambient bed: a warm sub-bass pad with a soft rhythmic pulse.

    Structure, working from the bottom up:

    * **Pad** — three sine partials on the root (55 Hz, a fifth, an octave)
      plus a detuned pair for width, each drifting on its own slow LFO. This is
      the "warm" part and it is deliberately low so it survives phone speakers
      as a feeling rather than a melody.
    * **Pulse** — a filtered kick-ish thump on the beat at 84 BPM, plus a
      closed hi-hat tick on the offbeat. Low-passed hard so it reads as
      "rhythmic" without adding treble that would fight the narration.
    * **Air** — band-passed noise at a very low level, swelling in and out,
      which stops the silence between pulses sounding empty.

    Everything is normalised to ``MUSIC_PEAK`` and survives a check that the
    sum never clips: this file is layered under a voiceover at 12% volume, so
    it must be quiet by construction, not by luck.
    """
    n = int(duration * SAMPLE_RATE)
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE

    # ---- pad: root, fifth, octave, with slow independent detune ----
    pad = np.zeros(n)
    for multiple, gain, lfo_hz in ((1.0, 1.00, 0.05), (1.5, 0.42, 0.031),
                                   (2.0, 0.33, 0.071), (3.0, 0.10, 0.043)):
        freq = MUSIC_ROOT_HZ * multiple
        drift = 1.0 + 0.0015 * np.sin(2 * np.pi * lfo_hz * t)
        pad += gain * np.sin(2 * np.pi * freq * t * drift)
        # A second voice a hair sharp gives the chorused "wide" quality.
        pad += 0.35 * gain * np.sin(2 * np.pi * freq * 1.0035 * t * drift)
    pad /= 2.4

    # Slow swell so the pad breathes across the episode instead of sitting flat.
    pad *= 0.72 + 0.28 * np.sin(2 * np.pi * 0.037 * t - np.pi / 2)

    # ---- pulse: 84 BPM kick + offbeat tick ----
    beat = 60.0 / bpm
    pulse = np.zeros(n)
    click = np.zeros(n)
    # A short decaying sine with a falling pitch is the whole trick of a kick.
    kick_len = int(0.22 * SAMPLE_RATE)
    kick_t = np.arange(kick_len, dtype=np.float64) / SAMPLE_RATE
    kick = np.sin(2 * np.pi * np.cumsum(58.0 * np.exp(-kick_t * 26.0) + 42.0) / SAMPLE_RATE)
    kick *= np.exp(-kick_t * 13.0)

    hat_len = int(0.045 * SAMPLE_RATE)
    rng = np.random.default_rng(21)
    hat = rng.standard_normal(hat_len) * np.exp(-np.arange(hat_len) / SAMPLE_RATE * 90.0)
    hat = signal.sosfilt(signal.butter(2, 5200.0, btype="highpass", fs=SAMPLE_RATE,
                                       output="sos"), hat)

    at = 0.0
    while at < duration - 0.3:
        start = int(at * SAMPLE_RATE)
        stop = min(start + kick_len, n)
        pulse[start:stop] += kick[:stop - start]
        # offbeat tick, half a beat later
        hat_start = int((at + beat / 2) * SAMPLE_RATE)
        hat_stop = min(hat_start + hat_len, n)
        if hat_start < n:
            click[hat_start:hat_stop] += hat[:hat_stop - hat_start] * 0.5
        at += beat

    # ---- air: quiet band-passed noise, slowly swelling ----
    air = rng.standard_normal(n)
    air = signal.sosfilt(signal.butter(2, [180.0, 900.0], btype="bandpass",
                                       fs=SAMPLE_RATE, output="sos"), air)
    air /= max(np.max(np.abs(air)), 1e-9)
    air *= 0.05 * (0.55 + 0.45 * np.sin(2 * np.pi * 0.021 * t))

    mix = pad * 0.62 + pulse * 0.34 + click * 0.10 + air
    # Fade the very start and end: the reel fades in and out, and a pad that
    # starts mid-cycle clicks.
    return fade(mix, 0.9, 1.4)


def write_captions(words: Sequence[Dict[str, Any]]) -> Path:
    """
    Write ``public/captions.json``: one entry per spoken word.

    Format is the one the overlay reads: ``{text, startMs, endMs}``, integers in
    milliseconds, in speaking order. Written as a bare array so the Remotion
    side can import it with ``staticFile`` and cast it once.
    """
    payload = [{"text": w["text"], "startMs": int(w["startMs"]),
                "endMs": int(w["endMs"])} for w in words]
    CAPTIONS_FILE.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    log(f"wrote {CAPTIONS_FILE.relative_to(ROOT)} ({len(payload)} words, "
        f"last ends at {payload[-1]['endMs']} ms)")
    return CAPTIONS_FILE


# --------------------------------------------------------------------------- #
# Voiceover
# --------------------------------------------------------------------------- #


def _have_edge_tts() -> bool:
    try:
        import edge_tts  # noqa: F401
    except Exception:
        return False
    return True


def _install_edge_tts() -> None:
    if _have_edge_tts():
        return
    log("edge-tts not installed — installing it now")
    subprocess.run([sys.executable, "-m", "pip", "install", "--quiet",
                    "edge-tts>=6.1.9"], check=True)


def _probe_seconds(path: Path) -> float:
    """
    Duration of an audio file, via ffprobe when available and a WAV reader
    otherwise. The voiceover is MP3, so ffprobe is the only option there; if it
    is missing we return 0.0 and skip the length gate rather than fail the run
    for a missing optional tool.
    """
    probe = _which("ffprobe")
    if probe is None:
        log("ffprobe not found — skipping the voiceover duration gate")
        return 0.0
    result = subprocess.run(
        [probe, "-v", "error", "-show_entries", "format=duration",
         "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
        capture_output=True, text=True)
    try:
        return float(result.stdout.strip())
    except ValueError:
        return 0.0


def _which(name: str):
    import shutil

    return shutil.which(name)


def _ms(delta) -> int:
    """A ``SubMaker`` cue boundary (a timedelta) as integer milliseconds."""
    return int(round(delta.total_seconds() * 1000))


#: Failures worth retrying rather than reporting. The endpoint occasionally
#: accepts the connection and then ends the turn with no audio at all — there is
#: no error code to inspect, so the only remedy is to ask again.
TRANSIENT_TTS_ERRORS = (
    "NoAudioReceived",
    "WebSocketError",
    "ClientError",
    "ServerDisconnectedError",
    "ServerTimeoutError",
    "TimeoutError",
    "ConnectionResetError",
)

#: Seconds to wait before each retry. Short enough that three attempts fit
#: inside a CI step, long enough to clear a one-second throttle.
RETRY_BACKOFF_S = (2.0, 6.0)


def synthesise(
    text: str,
    voice: str,
    rate: str,
    destination: Path,
    attempts: int = 3,
) -> Tuple[int, List[Dict[str, Any]]]:
    """
    Speak ``text`` into ``destination`` and return the word timings.

    Retries transient failures. ``edge-tts`` reports an empty turn as
    ``NoAudioReceived`` with no status code, and the service does return empty
    turns under load, so a single failed request is not evidence that the
    request was wrong. Each retry opens a fresh websocket, which is also what
    picks up a re-generated ``Sec-MS-GEC`` token.

    ``boundary="WordBoundary"`` is what makes edge-tts emit per-word metadata;
    the default is sentence-level, which cannot drive a word-by-word overlay.
    Each chunk carries ``offset`` and ``duration`` in 100 ns ticks, which
    ``SubMaker`` converts to cues — those cues are the source of truth for the
    captions, rather than re-parsing the text ourselves.

    Streaming goes to a temporary file first: a mid-stream network failure must
    not leave a truncated MP3 that looks like a finished voiceover.
    """
    _install_edge_tts()
    import edge_tts
    last_error: Optional[BaseException] = None
    for attempt in range(1, max(1, attempts) + 1):
        try:
            return _synthesise_once(text, voice, rate, destination)
        except SystemExit:
            raise
        except BaseException as exc:  # noqa: BLE001 - retried below or re-raised
            last_error = exc
            name = type(exc).__name__
            retryable = any(key in name for key in TRANSIENT_TTS_ERRORS)
            if not retryable or attempt >= max(1, attempts):
                raise
            wait = RETRY_BACKOFF_S[min(attempt - 1, len(RETRY_BACKOFF_S) - 1)]
            log(f"  attempt {attempt}/{attempts} failed ({name}) — retrying in "
                f"{wait:.0f}s")
            time.sleep(wait)
    raise last_error if last_error else SystemExit("[audio] no voiceover")


def _synthesise_once(
    text: str,
    voice: str,
    rate: str,
    destination: Path,
) -> Tuple[int, List[Dict[str, Any]]]:
    """One synthesis attempt. Raises whatever ``edge-tts`` raised."""
    _install_edge_tts()
    import edge_tts

    async def run() -> int:
        communicate = edge_tts.Communicate(
            text, voice, rate=rate, pitch=VOICE_PITCH, boundary="WordBoundary")

        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as handle:
            temp = Path(handle.name)
        writer = edge_tts.SubMaker()
        written = 0
        try:
            with open(temp, "wb") as sink:
                async for chunk in communicate.stream():
                    if chunk["type"] == "audio" and chunk.get("data"):
                        sink.write(chunk["data"])
                        written += len(chunk["data"])
                    elif chunk["type"] in ("WordBoundary", "SentenceBoundary"):
                        writer.feed(chunk)
            if written < 8_000:
                raise RuntimeError(
                    f"edge-tts returned only {written} bytes — the stream ended "
                    f"before any usable audio arrived")
            if not writer.cues:
                raise RuntimeError(
                    "edge-tts emitted no word boundaries, so the captions would "
                    "be empty (was boundary='WordBoundary' honoured?)")
            temp.replace(destination)
        finally:
            if temp.exists():
                temp.unlink()

        words = [{"text": cue.content, "startMs": _ms(cue.start),
                  "endMs": _ms(cue.end)} for cue in writer.cues]
        return written, words

    written, words = asyncio.run(run())
    return written, words


def _rate_percent(rate: str) -> float:
    """``"+10%"`` -> ``10.0``. edge-tts only accepts a signed percentage."""
    try:
        return float(rate.strip().rstrip("%"))
    except (AttributeError, ValueError):
        return 0.0


def build_voiceover(
    plan: Dict[str, Any],
    force: bool = False,
    text: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Synthesise the episode voiceover, fitting it to the target length.

    Two things are being fitted, in this order:

    *voice* — a voice that will not emit per-word metadata cannot drive this
    composition, so the preferred voice is tried first and the plan's fallbacks
    after it. Downgrading to sentence boundaries instead would cost the
    captions, which are the whole point of this pipeline.

    *rate* — the script is fixed, so if a take comes back too short the voice is
    slowed down and re-synthesised. Every attempt's words go through the same
    path, so the captions always describe the file that was finally kept.

    ``text`` is the winning candidate's script. It is passed in rather than read
    from the plan so that the arena, not this module, decides what is said.

    Returns a record for the manifest and the plan JSON, including the word
    timings so the caller can write ``captions.json`` from the kept take.
    """
    text = (text or plan["voiceover"]).strip()
    low, high = plan["voice_window_s"]
    target = float(plan["target_voice_s"])
    candidates: List[str] = list(plan["rate_candidates"])
    # The arena's rate is where the fit starts, because that is the delivery
    # speed the candidate was scored against. The fit still has to verify it:
    # measured pace drifts between runs, and the window is what matters.
    arena_rate = plan.get("arena_rate")
    if arena_rate and arena_rate not in candidates:
        candidates.insert(0, arena_rate)
    elif arena_rate and candidates[0] != arena_rate:
        candidates.remove(arena_rate)
        candidates.insert(0, arena_rate)
    preferred = plan["voice"]
    voices: List[str] = [preferred]
    for fallback in plan.get("voice_fallbacks", ()):
        if fallback not in voices:
            voices.append(fallback)

    if VOICE_FILE.is_file() and CAPTIONS_FILE.is_file() and not force:
        seconds = _probe_seconds(VOICE_FILE)
        if low <= seconds <= high:
            captions = json.loads(CAPTIONS_FILE.read_text(encoding="utf-8"))
            log(f"voiceover.mp3 and captions.json already present "
                f"({seconds:.2f}s, {len(captions)} words) — reusing them "
                f"(pass --force to regenerate)")
            return {"voice": preferred, "seconds": round(seconds, 3),
                    "reused": True, "text": text, "rate": None,
                    "words": captions, "attempts": []}
        log(f"cached voiceover is {seconds:.2f}s, outside {low:.1f}-{high:.1f}s "
            f"— regenerating")

    attempts: List[Dict[str, Any]] = []

    def take(voice: str, rate: str) -> Tuple[Optional[Dict[str, Any]], bool]:
        """
        One synthesis attempt.

        Returns ``(attempt, refused)``. "Refused" is separate from "raised"
        because the failure mode is not an error: the endpoint ends the turn
        with no audio and edge-tts reports NoAudioReceived.
        """
        log(f"requesting {voice} @ {rate} ({len(text.split())} words) …")
        try:
            written, words = synthesise(text, voice, rate, VOICE_FILE)
        except SystemExit:
            raise
        except Exception as exc:  # auth, protocol change, withdrawn voice
            log(f"  {voice} refused: {type(exc).__name__}: {exc}")
            return None, True

        seconds = _probe_seconds(VOICE_FILE)
        if seconds == 0.0:
            # No ffprobe: fall back to the last word's end, which is the best
            # available estimate of how long the speech runs.
            seconds = words[-1]["endMs"] / 1000.0
            log("no ffprobe — using the last word boundary as the duration")

        attempt = {"voice": voice, "rate": rate, "seconds": round(seconds, 3),
                   "words": len(words), "bytes": written,
                   "words_list": words, "rate_num": _rate_percent(rate)}
        attempts.append(attempt)
        log(f"  -> {seconds:.2f}s, {len(words)} words "
            f"(target {target:.1f}s, window {low:.1f}-{high:.1f}s)")
        return attempt, False

    def extrapolate(takes: List[Dict[str, Any]], goal: float) -> str:
        """
        The rate that should hit ``goal`` seconds, from what has been measured.

        Delivery is close to linear in the rate — measured on this service, Guy
        reads this script in 24.286 s at +0%, 22.916 s at +6% and 20.589 s at
        +18% — so ``(natural + 100) * measured / goal - 100`` lands within a
        few percent in one step. Averaging the takes cancels the per-request
        jitter, which is around ±100 ms.
        """
        natural = sum(a["rate_num"] for a in takes) / len(takes)
        measured = sum(a["seconds"] for a in takes) / len(takes)
        return f"{int(round((natural + 100) * measured / goal - 100)):+d}%"

    def search(voice: str) -> Tuple[Optional[Dict[str, Any]], bool]:
        """
        Fit one voice to the window. Returns (best take, voice refused).

        The sweep is fastest-first: it bounds the search, and whichever way it
        lands — a take inside the window, past it, or not far enough — the
        linear model then solves for the rate that hits the target. Both voices
        need this: Guy reads the script in 24.29 s and Andrew in 19.97 s, so
        they want +38% and +19% respectively, and a sweep alone would miss both.

        A voice whose *fastest* take is still longer than the window cannot read
        this script in time at any rate, and is returned for the caller to
        either accept or discard. Slowing it down would make it worse.
        """
        takes: List[Dict[str, Any]] = []
        for rate in candidates:
            attempt, refused = take(voice, rate)
            if refused:
                return (min(takes, key=lambda a: abs(a["seconds"] - target))
                        if takes else None), True
            takes.append(attempt)
            if low <= attempt["seconds"] <= high:
                return attempt, False
            if attempt["seconds"] < low:
                break  # already too quick; the rest are slower still

        fastest = min(takes, key=lambda a: a["seconds"])
        if fastest["seconds"] > high:
            log(f"  {voice} reads this script in {fastest['seconds']:.2f}s at best "
                f"({fastest['rate']}), longer than the {high:.1f}s window — "
                f"it cannot fill the reel")
            return fastest, False

        # Two corrections at most: the model is sound, so a second shot is only
        # needed when the service's jitter lands badly.
        for _ in range(2):
            predicted = extrapolate(takes, target)
            if predicted in {a["rate"] for a in takes}:
                break
            log(f"  {voice} is at {takes[-1]['seconds']:.2f}s on "
                f"{takes[-1]['rate']}; extrapolating {predicted} for "
                f"{target:.1f}s")
            attempt, refused = take(voice, predicted)
            if refused:
                break
            takes.append(attempt)
            if low <= attempt["seconds"] <= high:
                return attempt, False
        return min(takes, key=lambda a: abs(a["seconds"] - target)), False

    spoken_by: Optional[str] = None
    best: Optional[Dict[str, Any]] = None
    for index, voice in enumerate(voices):
        if index:
            log(f"{voices[0]} would not produce word timings — trying {voice}")
        result, refused = search(voice)
        if refused and result is None:
            continue
        if result is None:
            continue
        spoken_by, best = voice, result
        break

    if best is None:
        raise SystemExit(
            "[audio] no voice produced a voiceover; every one of "
            f"{', '.join(voices)} either failed or refused word-level timings\n"
            f"[audio] {VOICE_HINT}")

    # The winner is usually not the last take written to disk, and the file on
    # disk is what the renderer plays and what the captions must describe — so
    # re-synthesise it rather than trusting an earlier attempt.
    last = attempts[-1]
    if best["rate"] != last["rate"] or best["voice"] != last["voice"]:
        log(f"best take is {best['voice']} @ {best['rate']} "
            f"({best['seconds']:.2f}s) — re-synthesising it to disk")
        result, refused = take(best["voice"], best["rate"])
        if result is not None and not refused:
            best["words_list"] = result["words_list"]
            best["bytes"] = result["bytes"]
            best["seconds"] = result["seconds"]

    seconds = float(best["seconds"])
    log(f"kept {best['voice']} @ {best['rate']}: {seconds:.2f}s, "
        f"{VOICE_FILE.stat().st_size / 1024:.0f} KB")

    if not (low <= seconds <= high):
        # Not fatal: the composition is a fixed 18 s, so a voice that is a
        # little short only means a longer outro. A voice *longer* than the
        # timeline would be cut off, and that is worth stopping for.
        timeline = plan["durationInFrames"] / plan["fps"]
        if seconds > timeline - 0.2:
            raise SystemExit(
                f"[audio] voiceover is {seconds:.2f}s but the episode is "
                f"{timeline:.1f}s — it would be cut off mid-sentence")
        log(f"warning: {seconds:.2f}s is outside the "
            f"{low:.1f}-{high:.1f}s window; the outro will hold longer")

    return {"voice": best["voice"], "seconds": round(seconds, 3),
            "effective_words_per_second": round(
                len(text.split()) / seconds, 4) if seconds else None,
            "reused": False, "text": text, "rate": best["rate"],
            "words": best["words_list"], "attempts": attempts,
            "bytes": best["bytes"]}


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episode", default="ep01",
                        help="episode id from scripts/episodes.py (default: ep01)")
    parser.add_argument("--sfx-only", action="store_true",
                        help="skip the voiceover, captions and music (offline)")
    parser.add_argument("--allow-missing-voice", action="store_true",
                        help="downgrade a voiceover failure to a warning")
    parser.add_argument("--force", action="store_true",
                        help="regenerate the voiceover even if it exists")
    args = parser.parse_args(argv)

    ensure_public()
    plan = dict(episodes.get(args.episode))
    # The arena decides what is said and how the reel is cut. Its winner is read
    # once, here, and everything downstream works from these three values.
    winner = candidates.load_winner(args.episode)
    plan["voiceover"] = winner["script"]
    log(f"candidate {winner['winner']} · {winner['name']} · "
        f"{winner['word_count']} words · {winner['cut_seconds']}s cuts")
    log(f"numpy {np.__version__} · scipy ok · {SAMPLE_RATE} Hz · "
        f"episode {plan['id']} ({plan['title']})")

    artefacts: Dict[str, Any] = {"sample_rate": SAMPLE_RATE}

    # ---- music bed: exactly as long as the episode, faded at both ends ----
    episode_seconds = plan["durationInFrames"] / plan["fps"]
    bpm = float(plan.get("music_bpm", MUSIC_BPM))
    music = build_bg_music(episode_seconds, bpm)
    artefacts["bg_music"] = {
        "file": write_wav(MUSIC_FILE, music, peak=MUSIC_PEAK).name,
        "seconds": round(music.size / SAMPLE_RATE, 3),
        "role": "ambient bed under the voiceover at 0.12",
        "bpm": bpm,
    }
    # Measure the file that was written, not the buffer before normalisation:
    # write_wav scales the mix to MUSIC_PEAK but quantises to 16-bit, so the
    # number to publish is the one a decoder will see.
    peak, clipped = _wav_peak(MUSIC_FILE)
    artefacts["bg_music"]["peak"] = round(peak, 4)
    artefacts["bg_music"]["clipped_samples"] = clipped
    if peak > 0.99 or clipped:
        raise SystemExit(
            f"[audio] bg_music.wav peaks at {peak:.3f} with {clipped} clipped "
            f"samples — it would distort under the voiceover")

    # ---- SFX ----
    artefacts["whoosh"] = {"file": write_wav(WHOOSH_FILE, build_whoosh()).name,
                           "scene": "hook"}
    artefacts["pop"] = {"file": write_wav(POP_FILE, build_pop()).name,
                        "scene": "clock/pipeline"}

    captions: List[Dict[str, Any]] = []
    voice_seconds = float(plan["target_voice_s"])

    if args.sfx_only:
        log("--sfx-only: skipping the voiceover, captions and timing")
        artefacts["voiceover"] = None
        status = "sfx-only"
        # Fall back to the plan's target so the timing module and the plan JSON
        # still exist and the composition still builds offline.
        scenes = episodes.resolve_scene_frames(plan, voice_seconds)
        episodes.write_timing_module(plan, voice_seconds, scenes, 0)
        shots = episodes.resolve_shots(plan, winner["cut_seconds"], winner["shots"])
        episodes.write_shots_module(plan, shots, winner)
        episodes.write_plan_json(plan, voice_seconds, scenes, [], artefacts)
    else:
        try:
            voice = build_voiceover(plan, force=args.force, text=plan["voiceover"])
            captions = list(voice.pop("words") or [])
            voice_seconds = float(voice["seconds"])
            write_captions(captions)
            artefacts["voiceover"] = voice
            artefacts["captions"] = {
                "file": CAPTIONS_FILE.name,
                "words": len(captions),
                "last_word_ends_ms": captions[-1]["endMs"] if captions else None,
            }
            scenes = episodes.resolve_scene_frames(plan, voice_seconds, captions)
            status = "complete"
        except SystemExit as exc:
            if not args.allow_missing_voice:
                raise
            log(str(exc))
            artefacts["voiceover"] = None
            status = "missing-voice"
            scenes = episodes.resolve_scene_frames(plan, voice_seconds)

        episodes.write_timing_module(plan, voice_seconds, scenes, len(captions))
        shots = episodes.resolve_shots(plan, winner["cut_seconds"], winner["shots"])
        episodes.write_shots_module(plan, shots, winner)
        episodes.write_plan_json(plan, voice_seconds, scenes, captions, artefacts)

    payload = {"status": status, "episode": plan["id"], "title": plan["title"],
               "voice": plan["voice"], "text": plan["voiceover"],
               "voice_seconds": round(voice_seconds, 3),
               "scenes": scenes, "artefacts": artefacts}
    MANIFEST.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    log(f"wrote {MANIFEST.relative_to(ROOT)} (status={status})")
    log("shots: " + ", ".join(
        f"{shot['kind']} {shot['from']}+{shot['duration']}" for shot in shots))
    log("scenes: " + ", ".join(
        f"{name} {entry['from']}-{entry['from'] + entry['duration']}"
        for name, entry in scenes.items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
