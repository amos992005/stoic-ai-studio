# edge-tts doctor

3 of 5 request shapes produced audio.

| shape | voice | boundary | rate | audio | word events | result |
|---|---|---|---|---|---|---|
| pipeline: word boundary + rate | `en-US-AndrewMultilingualNeural` | WordBoundary | +10% | 0 B | 0 | error |
| v1 shape: sentence boundary | `en-US-AndrewMultilingualNeural` | SentenceBoundary | +10% | 15552 B | 0 | ok |
| word boundary, no rate | `en-US-AndrewMultilingualNeural` | WordBoundary | (default) | 0 B | 0 | error |
| other voice, word boundary | `en-US-GuyNeural` | WordBoundary | +10% | 17280 B | 5 | ok |
| plain voice, word boundary | `en-US-AriaNeural` | WordBoundary | +10% | 17136 B | 5 | ok |

## errors

- **pipeline: word boundary + rate**: `NoAudioReceived: No audio was received. Please verify that your parameters are correct. [edge_tts.exceptions.NoAudioReceived: No audio was received. Please verify that your parameters are correct.]`
- **word boundary, no rate**: `NoAudioReceived: No audio was received. Please verify that your parameters are correct. [edge_tts.exceptions.NoAudioReceived: No audio was received. Please verify that your parameters are correct.]`
