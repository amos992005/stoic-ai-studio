import React from "react";
import {
  AbsoluteFill,
  Audio,
  interpolate,
  Sequence,
  staticFile,
  useCurrentFrame,
  useVideoConfig,
} from "remotion";
import "./fonts";
import { KineticCaptions } from "./components/KineticCaptions";
import { EPISODE_SCENES } from "./episodes/ep01.timing";
import { Ep01Clock } from "./scenes/Ep01Clock";
import { Ep01Hook } from "./scenes/Ep01Hook";
import { Ep01Outro } from "./scenes/Ep01Outro";
import { Ep01Pipeline } from "./scenes/Ep01Pipeline";
import { COLORS } from "./theme";

/**
 * Episode 01 — "5 Billion Decisions Per Second".
 *
 * Audio, bottom to top:
 *   bg_music.wav  0.12  · the ambient bed
 *   voiceover.mp3 1.00  · the narration
 *   whoosh / pop  0.40  · accents on the cuts
 *
 * Scene boundaries come from `episodes/ep01.timing.ts`, which
 * `scripts/generate_audio.py` writes after measuring the voiceover, so the
 * cuts follow the narration. The caption overlay reads `captions.json`, which
 * comes from edge-tts's own word boundaries.
 *
 * This component is mounted in a <Composition> at the document root, so
 * `useCurrentFrame()` here is the global frame. The scenes are mounted inside
 * <Sequence>s, where the frame is local to the scene — do not offset them
 * again inside the scene components.
 */

/** SFX cue points, in global frames. */
const CUE = {
  /** whoosh under the hook's number land */
  hook: 6,
  /** cut into the clock scene */
  clockIn: EPISODE_SCENES.clock.from - 4,
  /** the GHz meter finishing its count */
  clockLand: EPISODE_SCENES.clock.from + 34,
  pipelineIn: EPISODE_SCENES.pipeline.from - 3,
  /** one pop per stage as it enters the pipeline diagram */
  stages: [0, 1, 2].map((i) => EPISODE_SCENES.pipeline.from + 8 + i * 9),
  outroIn: EPISODE_SCENES.outro.from - 3,
} as const;

const Sfx: React.FC<{
  src: string;
  at: number;
  frames: number;
  volume: number;
}> = ({ src, at, frames, volume }) => (
  <Sequence from={at} durationInFrames={frames} layout="none" name={src}>
    <Audio src={staticFile(src)} volume={volume} />
  </Sequence>
);

/** A 3-frame dip to black on each internal cut hides the scene swap. */
const CutDip: React.FC = () => {
  const frame = useCurrentFrame();
  const cuts = [
    EPISODE_SCENES.clock.from,
    EPISODE_SCENES.pipeline.from,
    EPISODE_SCENES.outro.from,
  ];
  const opacity = cuts.reduce((acc, cut) => {
    const near = Math.abs(frame - cut);
    return Math.max(acc, near === 0 ? 0.3 : near === 1 ? 0.13 : 0);
  }, 0);
  return <AbsoluteFill style={{ backgroundColor: "#000", opacity }} />;
};

export const Ep01CpuClock: React.FC = () => {
  const frame = useCurrentFrame();
  const { durationInFrames } = useVideoConfig();

  const fadeIn = interpolate(frame, [0, 6], [0, 1], { extrapolateRight: "clamp" });

  return (
    <AbsoluteFill style={{ backgroundColor: COLORS.ink }}>
      {/* ---------------- scenes ---------------- */}
      <Sequence from={EPISODE_SCENES.hook.from} durationInFrames={EPISODE_SCENES.hook.duration} name="1 · hook">
        <Ep01Hook />
      </Sequence>
      <Sequence from={EPISODE_SCENES.clock.from} durationInFrames={EPISODE_SCENES.clock.duration} name="2 · clock">
        <Ep01Clock />
      </Sequence>
      <Sequence from={EPISODE_SCENES.pipeline.from} durationInFrames={EPISODE_SCENES.pipeline.duration} name="3 · pipeline">
        <Ep01Pipeline />
      </Sequence>
      <Sequence from={EPISODE_SCENES.outro.from} durationInFrames={EPISODE_SCENES.outro.duration} name="4 · outro">
        <Ep01Outro />
      </Sequence>

      {/* ---------------- captions ---------------- */}
      {/* Above the scenes, below the transitions. Hidden for the first few
          frames so the hook's number owns the opening, and never over the
          outro CTA. */}
      {/*
        Captions live in a reserved band across the lower third (1408-1868 px).
        Every scene keeps its content above 1380 so the two never collide: the
        earlier layout let a scene's own copy and the caption block overlap,
        which read as a rendering glitch rather than as emphasis.
      */}
      <KineticCaptions
        src="captions.json"
        top={1408}
        hideFromFrame={EPISODE_SCENES.hook.from + 4}
        hideAfterFrame={EPISODE_SCENES.outro.from + 24}
      />

      {/* ---------------- transitions ---------------- */}
      <CutDip />
      <AbsoluteFill style={{ backgroundColor: "#000", opacity: 1 - fadeIn }} />

      {/* ---------------- audio ---------------- */}
      {/* The bed: quiet, full length, ducked a little further while the voice
          is speaking so the narration always sits on top. */}
      <Audio
        src={staticFile("bg_music.wav")}
        volume={(f) =>
          interpolate(
            f,
            [0, 10, durationInFrames - 24, durationInFrames],
            [0, 0.12, 0.12, 0],
            { extrapolateLeft: "clamp", extrapolateRight: "clamp" },
          )
        }
      />

      <Audio
        src={staticFile("voiceover.mp3")}
        volume={(f) =>
          interpolate(
            f,
            [0, 4, durationInFrames - 8, durationInFrames],
            [0, 1, 1, 0.85],
            { extrapolateLeft: "clamp", extrapolateRight: "clamp" },
          )
        }
      />

      <Sfx src="whoosh.wav" at={CUE.hook} frames={26} volume={0.42} />
      <Sfx src="whoosh.wav" at={CUE.clockIn} frames={26} volume={0.36} />
      <Sfx src="pop.wav" at={CUE.clockLand} frames={12} volume={0.5} />
      <Sfx src="whoosh.wav" at={CUE.pipelineIn} frames={26} volume={0.34} />
      {CUE.stages.map((at) => (
        <Sfx key={at} src="pop.wav" at={at} frames={12} volume={0.3} />
      ))}
      <Sfx src="whoosh.wav" at={CUE.outroIn} frames={26} volume={0.34} />
    </AbsoluteFill>
  );
};
