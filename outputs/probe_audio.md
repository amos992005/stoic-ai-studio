# audio probe

## remotion/public/voiceover.mp3
-rw------- 1 runner runner 82656 Nov 28 22:23 remotion/public/voiceover.mp3
format_name=mp3
duration=13.776000
bit_rate=48000

## remotion/public/bg_music.wav
-rw-r--r-- 1 runner runner 1728044 Nov 28 22:22 remotion/public/bg_music.wav
format_name=wav
duration=18.000000
bit_rate=768019

## remotion/public/captions.json
-rw-r--r-- 1 runner runner 3110 Nov 28 22:23 remotion/public/captions.json
[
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
    "text": "a",
    "startMs": 190,
    "endMs": 224
  },
  {
    "text": "chip",
    "startMs": 233,
    "endMs": 440
  },
  {
    "text": "make",
    "startMs": 491,
    "endMs": 638
  },
  {
    "text": "five",
    "startMs": 638,
    "endMs": 991
  },
  {
   

## manifest
{
  "status": "complete",
  "episode": "ep01",
  "title": "5 Billion Decisions Per Second",
  "voice": "en-US-AndrewMultilingualNeural",
  "text": "How does a chip make five billion decisions every second? A clock ticks five billion times. Each tick: fetch the instruction, decode what it means, execute it. Fetch. Decode. Execute. Not magic, just timing. That is five gigahertz. Follow for how the world actually works.",
  "voice_seconds": 13.776,
  "scenes": {
    "hook": {
      "from": 0,
      "duration": 84
    },
    "clock": {
      "from": 84,
      "duration": 123
    },
    "pipeline": {
      "from": 207,
      "duration": 124
    },
    "outro": {
      "from": 331,
      "duration": 209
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
      "seconds": 13.776,
      "reused": false,
      "text": "How does a chip make five billion decisions every second? A clock ticks five billion times. Each tick: fetch the instruction, decode what it means, execute it. Fetch. Decode. Execute. Not magic, just timing. That is five gigahertz. Follow for how the world actually works.",
      "rate": "+45%",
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