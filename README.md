# Stoic — Tech & Engineering Explained

A code-first motion-graphics pipeline for a vertical video series. Every frame
and every sample is generated from code and rendered on a CPU in GitHub
Actions.

```
scripts/episodes.py ──┐        scripts/candidates.py  (A/B/C hooks + cut rhythms)
                      │                 │
                      │        scripts/arena_select.py
                      │           │  npx remotion still × 6
                      │           │  score: contrast · clipping · punch · audio fit
                      │           ▼
                      │      episode_candidates.winner.json  ← the bet that ships
                      ▼                 │
        ┌─────────────────────────────┴──────────────┐
        │                                            │
   edge-tts ──► voiceover.mp3 + captions.json   numpy/scipy ──► bg_music, whoosh, pop
        │                                                      (128 BPM)
        └──► src/episodes/ep01.shots.ts  (the cut: 8 shots, 2.0s each)
                                        │
                              Remotion (React/TS) ──► outputs/ep01_cpu_clock.mp4
                                        1080x1920 · 30fps · 540 frames
```

No GPU, no Kaggle, no model weights. The render is a Node build plus headless
Chrome rasterising CSS.

## Episode 01 — "5 Billion Decisions Per Second"

`outputs/ep01_cpu_clock.mp4` · 1080x1920 · 30 fps · 540 frames (18.000 s) ·
h264 `yuv420p` + AAC.

The cut is generated from the winning candidate, so these are the shots the
candidate was scored on. The first real run selected **B (Hardware zoom)** at
0.925 against C's 0.910 and A's 0.760 — A lost on punch alone (9 words against
the 8-word ceiling, opening with "your"). 8 shots, 2.0 s each, 7 cuts.

| # | Shot | What happens |
|---|------|--------------|
| 1 | `circuit-zoom` | The number counts to **5** while "BILLION" lands under it, PCB traces routing in behind |
| 2 | `die-closeup` | A silicon die grid with the **5 GHz** legend at its centre |
| 3 | `clock-wave` | A genuinely periodic square wave scrolling past the now marker |
| 4 | `ghz-meter` | The **5.0 GHz** meter climbs as its bar fills |
| 5 | `pipeline-spine` | Fetch → Decode → Execute, each stage lighting in turn |
| 6–7 | `stage-fetch`, `stage-decode` | One stage per shot, big type, the wave underneath |
| 8 | `outro-cta` | "FOLLOW FOR HOW THE WORLD ACTUALLY WORKS", holding twice as long as the rest |

Over all of it: a continuous 1.00 → 1.06 camera push with a 4-frame jolt on
every cut, bold word-by-word captions in the band at 1408 px, a whoosh-and-pop
on each cut, and a 128 BPM bed at 0.12 under the voice at 1.0.

Under it all: a word-by-word kinetic caption overlay synced to edge-tts's own
word timings, voiceover at full level, an 84 BPM ambient bed at 0.12, and
whoosh/pop accents on the cuts and stage entries.

## Arena selection: the episode is chosen, not written

An episode is not one video, it is a bet: an opening line, a cut rhythm, and the
pictures under them. Those are the three levers that decide whether a short
holds a viewer, and all three are cheap to vary — a string, a number, a list.

`scripts/candidates.py` holds three bets per episode. `scripts/arena_select.py`
renders two stills of each with `npx remotion still` (a second apiece, not a
video render) and scores four things on the pixels:

| criterion | how it is measured | weight |
|---|---|---|
| contrast | WCAG relative luminance of the painted type against the surface it sits on, worst box | 0.30 |
| clipping | each box against the frame edge, *and* its own paint against its border; plus a font-metric width check before anything renders | 0.28 |
| punch | hook ≤ 8 words, no throat-clearing opener, a number in the first three words | 0.24 |
| audio fit | script length against the measured delivery rate and the 15.9–17.6 s window | 0.18 |

The winner is written to `remotion/public/episode_candidates.winner.json` and
**every later stage reads only that**: the voiceover speaks its script, the
generated shot list uses its cut rhythm, and `check_reel.py` fails the run if
the reel that shipped is not the one that won.

Two things about the scoring worth knowing:

* the scoreboard says when a column is flat and why. White type on a near-black
  reel scores 20:1, so the contrast criterion gates the field rather than
  ranking it — which is the honest result, not a broken measurement;
* the four criteria did not all rank: contrast, clipping and audio fit each
  scored 1.00 for all three candidates once the scripts were sized correctly.
  The scoreboard says so explicitly rather than leaving four flat columns that
  look like a broken measurement.

Two things worth knowing about the scoring: the clipping check runs twice on
purpose. Once as a font measurement before
  any browser starts (a headline wider than its 960 px column at 92 pt cannot
  fit, and that is knowable from the string), once on the rendered pixels. The
  first attempt at this scored all three candidates as clean while one of them
  rendered at 1018 px in a 960 px column.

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
    scenes/Ep01*.tsx         the four-scene reference edit
    components/
      Shot.tsx               every shot kind the candidates can name
      Shutter.tsx            camera push 1.00 -> 1.06, jolt on each cut
      KineticCaptions.tsx    word-by-word overlay, reads captions.json
    candidates/
      poses.ts               one definition of every scored box's geometry
      PoseBoard.tsx          draws those boxes, plain, for measurement
      CandidateStill.tsx     the composition `arena_select.py` renders
      CircuitTraces.tsx      glowing PCB traces with travelling pulses
      Backdrop · Grid · GlassCard · GlowOrb
    episodes/ep01.timing.ts  GENERATED scene boundaries
    episodes/ep01.shots.ts   GENERATED the cut: shot kinds, starts, durations
  public/                    fonts, SFX, bg_music, captions, plan
scripts/
  episodes.py                the episode plan + timing maths + TS generation
  candidates.py              the A/B/C hooks, cut rhythms and shot lists
  arena_select.py            render stills, score them, record the winner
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
python scripts/arena_select.py --episode ep01 --render   # picks the cut
python scripts/generate_audio.py --episode ep01          # needs network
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
- the reel that shipped is the arena winner: its script is spoken, its shot list
  is generated, every named shot kind exists, the shots tile the timeline, the
  average cut matches the candidate's rhythm, and the composition wraps them in
  the camera move
- the *rendered* file cuts where the edit says — frame-to-frame difference is
  checked at each frame the shot list names, so a correct-length reel with the
  wrong edit cannot pass. (Counting spikes instead of locating them was the
  first attempt and it mis-reported a correct render, because this edit's
  camera push makes more frames cross any fixed threshold.)

After the render: h264 / `yuv420p` / 1080x1920 / ~30 fps / ~540 frames /
AAC / duration within 0.5 s of 18.0 / mean volume above −38 dB.

## Adding an episode

Add an entry to `EPISODES` in `scripts/episodes.py`, write its scenes, and
register the composition in `Root.tsx`. Nothing else in the pipeline hard-codes
an episode: the workflow selects one by id and reads its length, composition
and output path from the plan.
