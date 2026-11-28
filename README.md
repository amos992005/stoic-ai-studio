# Stoic — Tech & Engineering Explained

A code-first motion-graphics pipeline for a vertical video series. Every frame
and every sample is generated from code and rendered on a CPU in GitHub
Actions.

```
scripts/episodes.py          the plan: script, beats, length, output
        │
        ├──► edge-tts ──► public/voiceover.mp3 ─┐
        │    └─ WordBoundary ──► public/captions.json
        ├──► numpy/scipy ──► public/bg_music.wav, whoosh.wav, pop.wav
        └──► src/episodes/ep01.timing.ts (scene frame boundaries)
                                        │
                              Remotion (React/TS) ──► outputs/ep01_cpu_clock.mp4
                                        1080x1920 · 30fps · 540 frames
```

No GPU, no Kaggle, no model weights. The render is a Node build plus headless
Chrome rasterising CSS.

## Episode 01 — "5 Billion Decisions Per Second"

`outputs/ep01_cpu_clock.mp4` · 1080x1920 · 30 fps · 540 frames (18.000 s) ·
h264 `yuv420p` + AAC.

| Scene | What happens |
|-------|--------------|
| 1 · Hook | The number counts to **5** while "BILLION" lands under it; circuit traces route themselves in behind, with packets running along them |
| 2 · Clock | A genuinely periodic square wave scrolls past a "now" marker while a **5.0 GHz** meter climbs; the trace and the meter run off one clock, so they cannot disagree |
| 3 · Pipeline | Fetch → Decode → Execute stacked vertically, data packets travelling the spine and lighting each stage as they arrive |
| 4 · Outro | "FOLLOW FOR HOW THE WORLD ACTUALLY WORKS", pulsing and slowing as the reel settles |

Under it all: a word-by-word kinetic caption overlay synced to edge-tts's own
word timings, voiceover at full level, an 84 BPM ambient bed at 0.12, and
whoosh/pop accents on the cuts and stage entries.

## How the pieces fit

**`scripts/episodes.py`** is the single source of truth. It holds the script,
the beat map, the target voice length and the viewport. Because it *generates*
`remotion/src/episodes/<id>.timing.ts`, the composition's scene boundaries and
the pipeline's expectations cannot drift apart — the last render fails loudly
if they do.

**Voice fitting.** Two things get fitted, and the order matters.

First the *voice*: Andrew Multilingual reads this script happily at sentence
boundaries and returns an empty turn at word boundaries — 15 KB of audio versus
zero — so a voice that will not emit per-word metadata is swapped for one that
will (Guy, then Aria). Downgrading to sentence boundaries would "work" and cost
the captions, which are the reason this pipeline exists. `scripts/tts_doctor.py`
is how that was found: it probes five request shapes and tables which ones
return audio.

Then the *rate*: the reel is a fixed 18 s, so the voice has to fill 16–17 s of
it or the ending is dead air. Guys Natural pace is ~24.3 s for this script, so
it needs roughly +38%. The fitter sweeps rate candidates fastest-first, and
when none lands in the window it extrapolates from the takes it has —
delivery is linear in the rate, so `(natural + 100) × measured / target − 100`
hits within a few percent in one shot. It never slows a too-slow voice down:
if the fastest take is still too slow, that voice cannot read this script in
time and the next one is tried. The winner is re-synthesised at the end, so the
file on disk is the file the captions describe.

**Captions.** edge-tts is asked for `boundary="WordBoundary"`, which makes it
emit one event per spoken word with a 100 ns-tick offset and duration.
`SubMaker` turns those into cues, and the cues are written to
`public/captions.json` as `{text, startMs, endMs}`. The overlay converts
milliseconds to frames and highlights the word whose start has passed — no
re-alignment, no estimation.

**The music bed.** Three sine partials on A1 with independent detune LFOs, an
84 BPM kick-and-tick pulse, and band-passed noise swelling underneath. Written
at a peak of 0.52 with zero clipped samples, because it is mixed at 12% under a
voice and Chrome does not limit.

## Layout

```
remotion/
  src/
    index.ts                 registerRoot — the file CI names on the CLI
    Root.tsx                 compositions: DemoReel (v1), Ep01CpuClock (v2)
    Ep01CpuClock.tsx         scenes + captions + the audio mix
    scenes/Ep01*.tsx         hook · clock · pipeline · outro
    components/
      KineticCaptions.tsx    word-by-word overlay, reads captions.json
      CircuitTraces.tsx      glowing PCB traces with travelling pulses
      Backdrop · Grid · GlassCard · GlowOrb
    episodes/ep01.timing.ts  GENERATED scene boundaries
  public/                    fonts, SFX, bg_music, captions, plan
scripts/
  episodes.py                the episode plan + timing maths + TS generation
  generate_audio.py          voiceover, captions, music, SFX
  tts_doctor.py              probe the speech endpoint when synthesis fails
  check_reel.py              ffprobe + caption + source gates
  render_setup.sh            npm ci + Chrome Headless Shell + typecheck
```

## Running it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

bash scripts/render_setup.sh
python scripts/generate_audio.py --episode ep01     # needs network
python scripts/check_reel.py --episode ep01 --audio-only

cd remotion
npx remotion render src/index.ts Ep01CpuClock ../outputs/ep01_cpu_clock.mp4 \
  --browser=chrome-headless-shell --codec=h264 --pixel-format=yuv420p
cd ..
python scripts/check_reel.py --episode ep01
```

`--sfx-only` builds the music and SFX without the voice, for working offline on
visuals. CI always runs the full path: a failed voiceover fails the job.

## What the gates check

Before the render (seconds, not minutes):

- the MP3 is a real MPEG bitstream, audible, and inside the episode's window
- the voice is not longer than the timeline
- `captions.json` is `{text, startMs, endMs}`, ordered, non-overlapping per
  word, **word-for-word identical to the script**, and spanning the voiceover
- the music bed is a valid WAV, has zero clipped samples, and is long enough
- the generated timing tiles the timeline with no gaps, and every scene is
  long enough to read
- no scene component references the global timeline (the v1 bug: a scene that
  subtracts its start frame twice renders empty and still "succeeds")
- the composition mixes `bg_music` at 0.12 and cues every SFX

After the render: h264 / `yuv420p` / 1080x1920 / ~30 fps / ~540 frames /
AAC / duration within 0.5 s of 18.0 / mean volume above −38 dB.

## Adding an episode

Add an entry to `EPISODES` in `scripts/episodes.py`, write its scenes, and
register the composition in `Root.tsx`. Nothing else in the pipeline hard-codes
an episode: the workflow selects one by id and reads its length, composition
and output path from the plan.
