# audio probe

## remotion/public/voiceover.mp3
-rw------- 1 runner runner 100512 Nov 28 22:15 remotion/public/voiceover.mp3
format_name=mp3
duration=16.752000
bit_rate=48000

## remotion/public/bg_music.wav
-rw-r--r-- 1 runner runner 1728044 Nov 28 22:15 remotion/public/bg_music.wav
format_name=wav
duration=18.000000
bit_rate=768019

## remotion/public/captions.json
-rw-r--r-- 1 runner runner 3115 Nov 28 22:15 remotion/public/captions.json
[
  {
    "text": "How",
    "startMs": 84,
    "endMs": 214
  },
  {
    "text": "does",
    "startMs": 222,
    "endMs": 343
  },
  {
    "text": "a",
    "startMs": 360,
    "endMs": 395
  },
  {
    "text": "chip",
    "startMs": 403,
    "endMs": 602
  },
  {
    "text": "make",
    "startMs": 610,
    "endMs": 748
  },
  {
    "text": "five",
    "startMs": 766,
    "endMs": 981
  },
  {
   

## manifest
{
  "status": "complete",
  "episode": "ep01",
  "title": "5 Billion Decisions Per Second",
  "voice": "en-US-AndrewMultilingualNeural",
  "text": "How does a chip make five billion decisions every second? A clock ticks five billion times. Each tick: fetch the instruction, decode what it means, execute it. Fetch. Decode. Execute. Not magic, just timing. That is five gigahertz. Follow for how the world actually works.",
  "voice_seconds": 16.752,
  "scenes": {
    "hook": {
      "from": 0,
      "duration": 106
    },
    "clock": {
      "from": 106,
      "duration": 145
    },
    "pipeline": {
      "from": 251,
      "duration": 151
    },
    "outro": {
      "from": 402,
      "duration": 138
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
      "voice": "en-US-GuyNeural",
      "seconds": 16.752,
      "reused": false,
      "text": "How does a chip make five billion decisions every second? A clock ticks five billion times. Each tick: fetch the instruction, decode what it means, execute it. Fetch. Decode. Execute. Not magic, just timing. That is five gigahertz. Follow for how the world actually works.",
      "rate": "+45%",
      "attempts": [
        {
          "voice": "en-US-GuyNeural",
          "rate": "+45%",
          "seconds": 16.752,
          "words": 45,
          "bytes": 100512,
          "words_list": [
            {
              "text": "How",
              "startMs": 84,
              "endMs": 214
            },
            {
              "text": "does",
              "startMs": 222,
              "endMs": 343
            },
            {
              "text": "a",
              "startMs