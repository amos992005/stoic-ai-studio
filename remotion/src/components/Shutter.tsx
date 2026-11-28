import React from "react";
import { AbsoluteFill, interpolate, useCurrentFrame } from "remotion";

/**
 * Continuous camera motion plus a jolt on every cut.
 *
 * Two motions, deliberately different in kind:
 *
 *  - **creep** — a slow push from 1.00 to 1.06 across the whole episode. It is
 *    the reason 18 seconds of mostly-static design does not read as a
 *    slideshow: something is always very slightly moving, even when the shot
 *    is holding. It is per-episode, not per-shot, so the frame never resets
 *    visibly at a cut.
 *  - **jolt** — on each cut, a 4-frame scale hit plus a 6 px lateral kick. This
 *    is what makes a cut land instead of simply changing the picture.
 *
 * Motion is applied around the frame's centre, and the scale is always >= 1,
 * so the pushed frame never exposes an edge.
 */

export type ShutterProps = {
  /** Episode length in frames, so the creep spans the whole reel. */
  durationInFrames: number;
  /** Global frames at which the picture cuts. */
  cuts: readonly number[];
  /** Scale at the top of the creep. 1.06 is subtle; 1.12 is a zoom. */
  maxScale?: number;
  children: React.ReactNode;
};

/** Frames over which a cut's jolt decays to nothing. */
const JOLT_FRAMES = 5;

export const Shutter: React.FC<ShutterProps> = ({
  durationInFrames,
  cuts,
  maxScale = 1.06,
  children,
}) => {
  const frame = useCurrentFrame();

  const creep = interpolate(frame, [0, durationInFrames], [1, maxScale], {
    extrapolateLeft: "clamp",
    extrapolateRight: "clamp",
  });

  // The jolt belongs to the most recent cut, and only for a few frames.
  let joltAmount = 0;
  for (const cut of cuts) {
    const age = frame - cut;
    if (age >= 0 && age < JOLT_FRAMES) {
      // 1 at the cut, 0 at JOLT_FRAMES. Monotonic, so it cannot flicker.
      joltAmount = Math.max(joltAmount, 1 - age / JOLT_FRAMES);
    }
  }
  const joltScale = 1 + joltAmount * 0.035;
  const kick = joltAmount * 6 * (cuts.length % 2 === 0 ? 1 : -1);

  return (
    <AbsoluteFill
      style={{
        transform: `scale(${(creep * joltScale).toFixed(4)}) translateX(${kick.toFixed(2)}px)`,
        transformOrigin: "50% 46%",
        // Promotes the layer: the scale happens on the compositor instead of
        // re-laying-out 1080x1920 of text on every frame.
        willChange: "transform",
      }}
    >
      {children}
    </AbsoluteFill>
  );
};
