import React from "react";
import { AbsoluteFill, useCurrentFrame } from "remotion";
import { Backdrop } from "../components/Backdrop";
import { CircuitTraces } from "../components/CircuitTraces";
import { GlowOrb } from "../components/GlowOrb";
import { COLORS } from "../theme";
import { CaptionStrip } from "./CaptionStrip";
import type { Box } from "./poses";
import { PoseBoard } from "./PoseBoard";

/**
 * One candidate, at one moment, as a still.
 *
 * The arena needs the same candidate rendered twice — an opening frame and a
 * later one — to judge it. That could be two compositions, or two props on
 * one; props are simpler and keep the registry in one place:
 *
 *   --props='{"boxes": [...], "frame": 0}'
 *
 * `frame` selects the moment: 0 is the hook at rest (nothing has animated in
 * yet, which is when a hook is judged), 45 is a mid-shot frame. Two stills per
 * candidate is enough to catch the two failures that matter — a hook that
 * overflows the frame, and copy that collides at a second layout.
 *
 * The scenery is the *real* backdrop, traces and bloom from the episode, so
 * contrast is measured against the background the video actually has.
 */
export type CandidateStillProps = {
  boxes: Box[];
  frame: number;
  /** Show the circuit traces: the hardware candidates sit on them. */
  skyline?: boolean;
  /** Warm or cool backdrop, matching the candidate's register. */
  mood?: "gold" | "violet";
  /** The caption line, if this candidate's still should show one. */
  caption?: string | null;
};

export const CandidateStill: React.FC<CandidateStillProps> = ({
  boxes = [],
  frame = 0,
  skyline = true,
  mood = "violet",
  caption = null,
}) => {
  const currentFrame = useCurrentFrame();
  // A still renders frame 0; `frame` is the *pose* being judged, so drive the
  // scenery from it and keep the animation deterministic per still.
  const t = currentFrame + frame;

  return (
    <AbsoluteFill style={{ backgroundColor: COLORS.ink }}>
      <Backdrop mood={mood} intensity={0.85} />
      {skyline ? <CircuitTraces opacity={0.8} /> : null}

      <AbsoluteFill style={{ justifyContent: "center", alignItems: "center" }}>
        <GlowOrb
          size={980}
          color={mood === "gold" ? COLORS.gold : COLORS.mint}
          opacity={0.14}
          style={{ position: "absolute" }}
        />
      </AbsoluteFill>

      {/* The pose boxes: exactly the geometry `scripts/arena_select.py`
          measures, so the render and the score cannot disagree. */}
      <PoseBoard boxes={boxes} />

      {caption ? (
        <CaptionStrip text={caption} bandTop={1408} accent={COLORS.mint} />
      ) : null}

      {/* A hint of motion so the still reads as a frame of a video rather than
          a slide: this is part of the backdrop, not of any measured box. */}
      <AbsoluteFill
        style={{
          background: `radial-gradient(circle at 50% ${30 + (t % 60) * 0.4}%, rgba(139,124,246,0.10), transparent 55%)`,
        }}
      />
    </AbsoluteFill>
  );
};
