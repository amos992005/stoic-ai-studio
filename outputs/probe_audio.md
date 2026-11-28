# audio probe

## remotion/public/voiceover.mp3
-rw------- 1 runner runner 99216 Nov 28 23:14 remotion/public/voiceover.mp3
format_name=mp3
duration=16.536000
bit_rate=48000

## remotion/public/bg_music.wav
-rw-r--r-- 1 runner runner 1728044 Nov 28 23:14 remotion/public/bg_music.wav
format_name=wav
duration=18.000000
bit_rate=768019

## remotion/public/captions.json
-rw-r--r-- 1 runner runner 2642 Nov 28 23:14 remotion/public/captions.json
[
  {
    "text": "Inside",
    "startMs": 87,
    "endMs": 457
  },
  {
    "text": "a",
    "startMs": 476,
    "endMs": 522
  },
  {
    "text": "five",
    "startMs": 541,
    "endMs": 782
  },
  {
    "text": "gigahertz",
    "startMs": 800,
    "endMs": 1217
  },
  {
    "text": "silicon",
    "startMs": 1226,
    "endMs": 1559
  },
  {
    "text": "brain",
    "startMs": 1578,
    "endMs": 

## manifest
{
  "status": "complete",
  "episode": "ep01",
  "title": "5 Billion Decisions Per Second",
  "voice": "en-US-AndrewMultilingualNeural",
  "text": "Inside a five gigahertz silicon brain. Five billion clock ticks every second, each one doing work. Each tick does three things: fetch, decode, execute. Fetch. Decode. Execute. Not magic, just timing. Follow for how the world actually works.",
  "voice_seconds": 16.536,
  "scenes": {
    "hook": {
      "from": 0,
      "duration": 93
    },
    "clock": {
      "from": 93,
      "duration": 155
    },
    "pipeline": {
      "from": 248,
      "duration": 149
    },
    "outro": {
      "from": 397,
      "duration": 143
    }
  },
  "artefacts": {
    "sample_rate": 48000,
    "bg_music": {
      "file": "bg_music.wav",
      "seconds": 18.0,
      "role": "ambient bed under the voiceover at 0.12",
      "bpm": 128.0,
      "peak": 0.52,
      "clipped_samples": 0
    },
    "whoosh": {
      "file": "whoosh.wav",
      "scene": "hook"
    },
    "pop": {
      "file": "pop.wav",
      "scene": "clock/pipeline"
    },
    "voiceover": {
      "voice": "en-US-GuyNeural",
      "seconds": 16.536,
      "effective_words_per_second": 2.298,
      "reused": false,
      "text": "Inside a five gigahertz silicon brain. Five billion clock ticks every second, each one doing work. Each tick does three things: fetch, decode, execute. Fetch. Decode. Execute. Not magic, just timing. Follow for how the world actually works.",
      "rate": "+35%",
      "attempts": [
        {
          "voice": "en-US-GuyNeural",
          "rate": "+12%",
          "seconds": 19.92,
          "words": 38,
          "bytes": 119520,
          "words_list": [
            {
              "text": "Inside",
              "startMs": 95,
              "endMs": 541
            },
            {
              "text": "a",
              "startMs": 563,
              "endMs": 619
            },
            {
              "text": "five",
              "startMs"