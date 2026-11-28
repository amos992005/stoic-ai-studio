import React, { useMemo } from "react";
import {
  AbsoluteFill,
  continueRender,
  delayRender,
  interpolate,
  spring,
  staticFile,
  useCurrentFrame,
  useVideoConfig,
} from "remotion";
import { COLORS, FONTS } from "../theme";

/**
 * Word-by-word kinetic captions, driven by the timings edge-tts reported.
 *
 * The sync is exact rather than estimated: `scripts/generate_audio.py` asks
 * edge-tts for `WordBoundary` events and writes `captions.json` with the
 * service's own `{text, startMs, endMs}` per word. This component converts
 * those to frames and asks `useCurrentFrame()` what is being said right now.
 *
 * Presentation rules:
 *  - words are revealed as they are spoken, not before (no karaoke lie),
 *  - the word currently being spoken is lifted, brightened and given a glow,
 *  - already-spoken words stay legible but dim, so the eye tracks forward,
 *  - text wraps into short lines that never cover the lower third, and the
 *    line breaks are computed from character count so they are stable across
 *    frames (a layout that rewraps mid-sentence would jitter),
 *  - only the line being spoken (plus the one after it) is laid out. Rendering
 *    the whole script meant the block grew as the voice went on: it pushed up
 *    through the scene's own headline and, by the middle of the episode, half
 *    the frame was caption.
 */

/** Lines kept laid out around the active one: the spoken line and the next. */
const VISIBLE_LINES = 2;

export type CaptionWord = { text: string; startMs: number; endMs: number };

type Props = {
  /** File in `public/`, e.g. "captions.json". */
  src?: string;
  /** Words, when already loaded (lets a caller pass them directly). */
  words?: CaptionWord[];
  /** Baseline position of the caption block, px from the top. */
  top?: number;
  /** Frames to hide captions on either edge of the timeline. */
  hideFromFrame?: number;
  hideAfterFrame?: number;
  /** Accent colour for the active word. */
  accent?: string;
};

const MAX_CHARS_PER_LINE = 26;

/**
 * Fetch the caption file once per render and hold it with delayRender.
 *
 * `staticFile` returns a URL the bundle can serve; fetching it is the only way
 * to get JSON into a Remotion composition at render time. The promise is
 * cached at module scope so 450 frames cause one request, not 450.
 */
let captionCache: Record<string, CaptionWord[]> = {};
let pending: Record<string, Promise<CaptionWord[]>> = {};

const loadCaptions = (src: string): Promise<CaptionWord[]> => {
  if (captionCache[src]) {
    return Promise.resolve(captionCache[src]);
  }
  if (!pending[src]) {
    pending[src] = fetch(staticFile(src))
      .then((response) => {
        if (!response.ok) {
          throw new Error(`captions fetch failed: ${response.status}`);
        }
        return response.json() as Promise<CaptionWord[]>;
      })
      .then((words) => {
        captionCache[src] = words;
        return words;
      });
  }
  return pending[src];
};

/** Split a word list into lines of roughly equal visual length. */
const toLines = (words: CaptionWord[]): CaptionWord[][] => {
  const lines: CaptionWord[][] = [];
  let current: CaptionWord[] = [];
  let length = 0;
  for (const word of words) {
    const cost = word.text.length + 1;
    if (current.length && length + cost > MAX_CHARS_PER_LINE) {
      lines.push(current);
      current = [];
      length = 0;
    }
    current.push(word);
    length += cost;
  }
  if (current.length) {
    lines.push(current);
  }
  return lines;
};

export const KineticCaptions: React.FC<Props> = ({
  src = "captions.json",
  words: wordsProp,
  top = 1290,
  hideFromFrame = 0,
  hideAfterFrame,
  accent = COLORS.mint,
}) => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();

  // One handle per render, released as soon as the file is in memory.
  const [handle] = React.useState(() =>
    wordsProp ? null : delayRender(`loading ${src}`),
  );
  const [words, setWords] = React.useState<CaptionWord[] | null>(
    wordsProp ?? captionCache[src] ?? null,
  );

  React.useEffect(() => {
    if (words) {
      return;
    }
    loadCaptions(src)
      ?.then((loaded) => {
        setWords(loaded);
        if (handle !== null) {
          continueRender(handle);
        }
      })
      .catch((error: unknown) => {
        // Fail visibly: captions are the product here, not decoration.
        // eslint-disable-next-line no-console
        console.error("caption load failed", error);
        if (handle !== null) {
          continueRender(handle);
        }
      });
  }, [src, words, handle]);

  const lines = useMemo(() => (words ? toLines(words) : []), [words]);
  const activeIndex = useMemo(() => {
    if (!words) {
      return -1;
    }
    const ms = (frame / fps) * 1000;
    // The word being spoken *now*: the last one whose start has passed.
    let index = -1;
    for (let i = 0; i < words.length; i++) {
      if (words[i].startMs <= ms) {
        index = i;
      } else {
        break;
      }
    }
    return index;
  }, [words, frame, fps]);

  if (!words || !lines.length) {
    return null;
  }
  if (frame < hideFromFrame || (hideAfterFrame !== undefined && frame > hideAfterFrame)) {
    return null;
  }

  // Which line is being spoken. Until the first word lands, the first line is
  // the one to show — the voice starts within ~100 ms, so this is only the
  // opening frames.
  let firstVisible = 0;
  if (activeIndex >= 0) {
    let seen = 0;
    for (let lineIndex = 0; lineIndex < lines.length; lineIndex++) {
      if (activeIndex < seen + lines[lineIndex].length) {
        firstVisible = lineIndex;
        break;
      }
      seen += lines[lineIndex].length;
    }
  }
  const window = lines.slice(firstVisible, firstVisible + VISIBLE_LINES);
  // Word indices are global for the active-word comparison, so track where this
  // window starts in the full word list.
  const windowStart = lines
    .slice(0, firstVisible)
    .reduce((total, line) => total + line.length, 0);

  let running = windowStart;
  return (
    <AbsoluteFill style={{ pointerEvents: "none" }}>
      <div
        style={{
          position: "absolute",
          top,
          left: 0,
          right: 0,
          display: "flex",
          flexDirection: "column",
          alignItems: "center",
          gap: 10,
        }}
      >
        {window.map((line, lineIndex) => {
          const lineStart = running;
          running += line.length;
          return (
            <div
              key={`${firstVisible}-${lineIndex}`}
              style={{
                display: "flex",
                flexWrap: "wrap",
                justifyContent: "center",
                gap: "2px 14px",
                maxWidth: 940,
              }}
            >
              {line.map((word, wordIndex) => {
                const index = lineStart + wordIndex;
                const startFrame = (word.startMs / 1000) * fps;
                const endFrame = (word.endMs / 1000) * fps;
                const spoken = frame >= startFrame;
                const isActive = index === activeIndex;

                // Reveal: a short spring from below. `interpolate` clamps so a
                // word already spoken keeps its final transform.
                const enter = spoken
                  ? spring({
                      frame: frame - startFrame,
                      fps,
                      config: { damping: 14, stiffness: 170, mass: 0.5 },
                    })
                  : 0;
                const lift = interpolate(enter, [0, 1], [18, 0]);
                const scale = interpolate(enter, [0, 1], [0.92, 1]);
                const opacity = spoken ? interpolate(enter, [0, 1], [0, 0.62]) : 0;

                // The active word gets an extra kick for its spoken duration.
                const activeAge = frame - startFrame;
                const activePulse = isActive
                  ? Math.max(0, 1 - activeAge / Math.max(endFrame - startFrame, 1))
                  : 0;

                return (
                  <span
                    key={`${index}-${word.text}`}
                    style={{
                      display: "inline-block",
                      fontFamily: FONTS.text,
                      fontWeight: isActive ? 900 : 700,
                      fontSize: isActive ? 58 : 52,
                      letterSpacing: "-0.01em",
                      lineHeight: 1.15,
                      color: isActive ? COLORS.white : "rgba(255,255,255,0.86)",
                      transform: `translateY(${lift}px) scale(${scale + activePulse * 0.06})`,
                      opacity: isActive ? 1 : opacity,
                      textShadow: isActive
                        ? `0 0 ${18 + activePulse * 26}px ${accent}, 0 4px 18px rgba(0,0,0,0.85)`
                        : "0 3px 14px rgba(0,0,0,0.8)",
                      // A soft underline on the active word reads as a cursor.
                      borderBottom: isActive
                        ? `3px solid ${accent}`
                        : "3px solid transparent",
                      paddingBottom: 2,
                    }}
                  >
                    {word.text}
                  </span>
                );
              })}
            </div>
          );
        })}
      </div>
    </AbsoluteFill>
  );
};
