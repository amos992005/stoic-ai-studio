# audio probe

## remotion/public/voiceover.mp3
-rw------- 1 runner runner 99792 Nov 28 22:25 remotion/public/voiceover.mp3
format_name=mp3
duration=16.632000
bit_rate=48000

## remotion/public/bg_music.wav
-rw-r--r-- 1 runner runner 1728044 Nov 28 22:24 remotion/public/bg_music.wav
format_name=wav
duration=18.000000
bit_rate=768019

## remotion/public/captions.json
-rw-r--r-- 1 runner runner 3119 Nov 28 22:25 remotion/public/captions.json
[
  {
    "text": "How",
    "startMs": 84,
    "endMs": 147
  },
  {
    "text": "does",
    "startMs": 158,
    "endMs": 242
  },
  {
    "text": "a",
    "startMs": 242,
    "endMs": 284
  },
  {
    "text": "chip",
    "startMs": 294,
    "endMs": 557
  },
  {
    "text": "make",
    "startMs": 567,
    "endMs": 714
  },
  {
    "text": "five",
    "startMs": 714,
    "endMs": 1176
  },
  {
  

## manifest
{
  "status": "complete",
  "episode": "ep01",
  "title": "5 Billion Decisions Per Second",
  "voice": "en-US-AndrewMultilingualNeural",
  "text": "How does a chip make five billion decisions every second? A clock ticks five billion times. Each tick: fetch the instruction, decode what it means, execute it. Fetch. Decode. Execute. Not magic, just timing. That is five gigahertz. Follow for how the world actually works.",
  "voice_seconds": 16.632,
  "scenes": {
    "hook": {
      "from": 0,
      "duration": 98
    },
    "clock": {
      "from": 98,
      "duration": 151
    },
    "pipeline": {
      "from": 249,
      "duration": 150
    },
    "outro": {
      "from": 399,
      "duration": 141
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
    "voiceover": {
      "voice": "en-US-AndrewMultilingualNeural",
      "seconds": 16.632,
      "reused": false,
      "text": "How does a chip make five billion decisions every second? A clock ticks five billion times. Each tick: fetch the instruction, decode what it means, execute it. Fetch. Decode. Execute. Not magic, just timing. That is five gigahertz. Follow for how the world actually works.",
      "rate": "+19%",
      "attempts": [
        {
          "voice": "en-US-AndrewMultilingualNeural",
          "rate": "+45%",
          "seconds": 13.776,
          "words": 45,
          "bytes": 82656,
          "words_list": [
            {
              "text": "How",
              "startMs": 69,
              "endMs": 103
            },
            {
              "text": "does",
              "startMs": 103,
              "endMs": 181
            },
            {
              "text": 