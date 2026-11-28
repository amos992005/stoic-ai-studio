import React from "react";
import { Composition } from "remotion";
import { DemoReel } from "./DemoReel";
import { Ep01CpuClock } from "./Ep01CpuClock";
import { EPISODE_SCENES } from "./episodes/ep01.timing";
import { DURATION_IN_FRAMES, FPS, HEIGHT, WIDTH } from "./theme";

/**
 * Composition registry.
 *
 * Ids are what CI names on the command line, so they must not be renamed.
 *
 *   DemoReel      v1 brand reel — 1080x1920 @ 30fps, 450 frames (15.000 s)
 *   Ep01CpuClock  v2 episode 1 — 1080x1920 @ 30fps, 540 frames (18.000 s)
 *
 * Episode durations are not written here by hand: the scenes come from the
 * generated timing module, so the length in the composition and the length in
 * the pipeline cannot disagree. The last scene always runs to the timeline's
 * end; `EPISODE_DURATION` is derived from that sum.
 */
const EPISODE_DURATION =
  EPISODE_SCENES.outro.from + EPISODE_SCENES.outro.duration;
export const RemotionRoot: React.FC = () => {
  return (
    <>
      <Composition
        id="DemoReel"
        component={DemoReel}
        durationInFrames={DURATION_IN_FRAMES}
        fps={FPS}
        width={WIDTH}
        height={HEIGHT}
      />
      <Composition
        id="Ep01CpuClock"
        component={Ep01CpuClock}
        durationInFrames={EPISODE_DURATION}
        fps={FPS}
        width={WIDTH}
        height={HEIGHT}
      />
    </>
  );
};
