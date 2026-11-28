import React from "react";
import { Composition } from "remotion";
import { DemoReel } from "./DemoReel";
import { CandidateStill } from "./candidates/CandidateStill";
import { Ep01CpuClock } from "./Ep01CpuClock";
import { Ep01Reel } from "./Ep01Reel";
import { CUTS as EP01_CUTS, SHOTS as EP01_SHOTS } from "./episodes/ep01.shots";
import { EPISODE_SCENES } from "./episodes/ep01.timing";
import { DURATION_IN_FRAMES, FPS, HEIGHT, WIDTH } from "./theme";

/**
 * Composition registry.
 *
 * Ids are what CI names on the command line, so they must not be renamed.
 *
 *   DemoReel       v1 brand reel — 1080x1920 @ 30fps, 450 frames (15.000 s)
 *   Ep01CpuClock   v2 episode 1, four-scene cut — kept as the reference edit
 *   Ep01Reel       v2 episode 1 as the arena selected it: the shipped cut
 *   ArenaCandidate one still of one candidate, for `scripts/arena_select.py`
 *
 * The arena still is a composition rather than a `<Still>` because it takes
 * its geometry as props: the scoreboard measures boxes the still draws from
 * the same JSON, so what is scored is what was rendered.
 *
 * Episode durations are not written here by hand: the scenes come from the
 * generated timing module, so the length in the composition and the length in
 * the pipeline cannot disagree. The last scene always runs to the timeline's
 * end; `EPISODE_DURATION` is derived from that sum.
 */
const EPISODE_DURATION =
  EPISODE_SCENES.outro.from + EPISODE_SCENES.outro.duration;

/** Sum of the shot durations — the reel's length is the edit, not a constant. */
const REEL_DURATION = EP01_SHOTS.reduce(
  (total, shot) => Math.max(total, shot.from + shot.duration),
  0,
);
// Referenced so a change to the cut list is visible here rather than silent.
export const REEL_CUT_COUNT = EP01_CUTS.filter((cut) => cut > 0).length;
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
        id="Ep01Reel"
        component={Ep01Reel}
        durationInFrames={REEL_DURATION}
        fps={FPS}
        width={WIDTH}
        height={HEIGHT}
      />
      <Composition
        id="ArenaCandidate"
        component={CandidateStill}
        durationInFrames={90}
        fps={FPS}
        width={WIDTH}
        height={HEIGHT}
        defaultProps={{
          boxes: [],
          frame: 0,
          skyline: true,
          mood: "violet" as const,
          caption: null,
        }}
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
