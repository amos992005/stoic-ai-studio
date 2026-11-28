# audio probe

## remotion/public/voiceover.mp3
-rw------- 1 runner runner 123552 Nov 28 22:12 remotion/public/voiceover.mp3
format_name=mp3
duration=20.592000
bit_rate=48000

## remotion/public/bg_music.wav
-rw-r--r-- 1 runner runner 1728044 Nov 28 22:11 remotion/public/bg_music.wav
format_name=wav
duration=18.000000
bit_rate=768019

## remotion/public/captions.json
MISSING

## manifest
{
  "status": "sfx-only",
  "episode": "ep01",
  "title": "5 Billion Decisions Per Second",
  "voice": "en-US-AndrewMultilingualNeural",
  "text": "How does a chip make five billion decisions every second? A clock ticks five billion times. Each tick: fetch the instruction, decode what it means, execute it. Fetch. Decode. Execute. Not magic, just timing. That is five gigahertz. Follow for how the world actually works.",
  "voice_seconds": 16.8,
  "scenes": {
    "hook": {
      "from": 0,
      "duration": 106
    },
    "clock": {
      "from": 106,
      "duration": 146
    },
    "pipeline": {
      "from": 252,
      "duration": 151
    },
    "outro": {
      "from": 403,
      "duration": 137
    }
  },
  "artefacts": {
    "sample_rate": 48000,
    "bg_music": {
      "file": "bg_music.wav",
      "seconds": 18.0,
      "role": "ambient bed under the voiceover at 0.12",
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
    "voiceover": null
  }
}
