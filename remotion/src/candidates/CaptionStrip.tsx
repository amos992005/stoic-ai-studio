import React from "react";
import { COLORS, FONTS } from "../theme";

/**
 * The caption line as a still renders it: a rolling window of bold words, the
 * spoken one lifted and accented.
 *
 * This mirrors `components/KineticCaptions` at the level the arena scores —
 * word size, weight, colour, and the band it lives in — without the fetch and
 * the springs, which cannot run in a measurement still. Keep the two in step:
 * the band (`bandTop`) and the 52/58 px type sizes come from the real overlay,
 * so a legibility score here means something about the video.
 */
export const CaptionStrip: React.FC<{
  /** The words to lay out, one line. */
  text: string;
  /** First caption line's y, in px. Defaults to the overlay's band. */
  bandTop?: number;
  accent?: string;
  /** Index of the word being spoken; it gets the weight and the underline. */
  activeIndex?: number;
}> = ({ text, bandTop = 1408, accent = COLORS.mint, activeIndex = 0 }) => {
  const words = text.split(" ").filter(Boolean);
  return (
    <div
      style={{
        position: "absolute",
        top: bandTop,
        left: 0,
        right: 0,
        display: "flex",
        flexWrap: "wrap",
        justifyContent: "center",
        gap: "2px 14px",
        padding: "0 70px",
        maxWidth: 1080,
      }}
    >
      {words.map((word, index) => {
        const active = index === activeIndex;
        return (
          <span
            key={`${index}-${word}`}
            style={{
              display: "inline-block",
              fontFamily: FONTS.text,
              fontWeight: active ? 900 : 700,
              fontSize: active ? 58 : 52,
              lineHeight: 1.15,
              letterSpacing: "-0.01em",
              color: active ? COLORS.white : "rgba(255,255,255,0.86)",
              textShadow: active
                ? `0 0 22px ${accent}, 0 4px 18px rgba(0,0,0,0.85)`
                : "0 3px 14px rgba(0,0,0,0.8)",
              borderBottom: active ? `3px solid ${accent}` : "3px solid transparent",
              paddingBottom: 2,
            }}
          >
            {word}
          </span>
        );
      })}
    </div>
  );
};
