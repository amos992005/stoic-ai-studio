import React from "react";
import {
  AbsoluteFill,
  interpolate,
  spring,
  useCurrentFrame,
  useVideoConfig,
} from "remotion";
import { Backdrop } from "../components/Backdrop";
import { CircuitTraces } from "../components/CircuitTraces";
import { GlowOrb, PulseRing } from "../components/GlowOrb";
import { COLORS, FONTS } from "../theme";

/**
 * Episode 1, scene 4 — the outro.
 *
 * A channel CTA, not a brand ad: the line is the promise of the series, and
 * the "follow" affordance is spelled out. It holds to the last frame as a
 * readable poster, with the pulse slowing down so the reel settles rather than
 * stopping dead.
 */

const PULSE_PERIOD = 30;

export const Ep01Outro: React.FC = () => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();

  const enter = (delay: number) =>
    spring({ frame: frame - delay, fps, config: { damping: 15, stiffness: 150, mass: 0.7 } });

  const lead = enter(2);
  const line1 = enter(8);
  const line2 = enter(16);
  const cta = enter(30);

  // Slow the pulse as the scene ends: 30 frames -> ~48 frames per beat.
  const slow = interpolate(frame, [0, 130], [PULSE_PERIOD, PULSE_PERIOD * 1.6], {
    extrapolateRight: "clamp",
  });
  const ringProgress = (frame % slow) / slow;
  const beat = Math.sin((frame / slow) * Math.PI * 2) * 0.5 + 0.5;

  return (
    <AbsoluteFill style={{ backgroundColor: COLORS.ink }}>
      <Backdrop mood="gold" intensity={0.8 + beat * 0.2} />
      <CircuitTraces opacity={0.5} />

      <AbsoluteFill style={{ justifyContent: "center", alignItems: "center", paddingBottom: 300 }}>
        <GlowOrb size={1150} color={COLORS.gold} opacity={0.14 + beat * 0.08}
          style={{ position: "absolute", top: 760 }} />
        <PulseRing size={760} progress={ringProgress} color={COLORS.gold} opacity={0.35} />
        <PulseRing size={760} progress={(ringProgress + 0.5) % 1} color={COLORS.mint} opacity={0.28} />
      </AbsoluteFill>

      <AbsoluteFill
        style={{
          justifyContent: "center",
          alignItems: "center",
          padding: "0 76px",
          textAlign: "center",
        }}
      >
        <div
          style={{
            fontFamily: FONTS.text,
            fontSize: 26,
            fontWeight: 800,
            letterSpacing: "0.42em",
            color: COLORS.gold,
            opacity: lead,
            marginBottom: 30,
          }}
        >
          THAT IS ONE CLOCK CYCLE
        </div>

        <div
          style={{
            fontFamily: FONTS.display,
            fontSize: 116,
            lineHeight: 0.98,
            color: COLORS.white,
            opacity: Math.min(1, line1 * 1.4),
            transform: `translateY(${(1 - line1) * 34}px)`,
          }}
        >
          FOLLOW FOR
        </div>
        <div
          style={{
            fontFamily: FONTS.display,
            fontSize: 104,
            lineHeight: 1.02,
            letterSpacing: "0.01em",
            backgroundImage: `linear-gradient(180deg, ${COLORS.white}, ${COLORS.gold} 58%, ${COLORS.goldDeep})`,
            WebkitBackgroundClip: "text",
            backgroundClip: "text",
            color: "transparent",
            opacity: Math.min(1, line2 * 1.4),
            transform: `translateY(${(1 - line2) * 30}px) scale(${0.94 + line2 * 0.06})`,
            filter: `drop-shadow(0 0 ${30 + beat * 26}px rgba(245,196,107,0.45))`,
          }}
        >
          HOW THE WORLD
        </div>
        <div
          style={{
            fontFamily: FONTS.display,
            fontSize: 104,
            lineHeight: 1.02,
            letterSpacing: "0.01em",
            backgroundImage: `linear-gradient(180deg, ${COLORS.white}, ${COLORS.gold} 58%, ${COLORS.goldDeep})`,
            WebkitBackgroundClip: "text",
            backgroundClip: "text",
            color: "transparent",
            opacity: Math.min(1, line2 * 1.4),
            transform: `translateY(${(1 - line2) * 30}px) scale(${0.94 + line2 * 0.06})`,
          }}
        >
          ACTUALLY WORKS
        </div>

        <div
          style={{
            display: "flex",
            alignItems: "center",
            gap: 18,
            marginTop: 58,
            opacity: cta,
            transform: `translateY(${(1 - cta) * 26}px)`,
          }}
        >
          <div style={{ width: 68, height: 2, background: `linear-gradient(90deg, transparent, ${COLORS.mint})` }} />
          <div
            style={{
              fontFamily: FONTS.text,
              fontSize: 32,
              fontWeight: 800,
              letterSpacing: "0.26em",
              color: COLORS.white,
            }}
          >
            EPISODE 01 · CPU
          </div>
          <div style={{ width: 68, height: 2, background: `linear-gradient(90deg, ${COLORS.mint}, transparent)` }} />
        </div>
      </AbsoluteFill>
    </AbsoluteFill>
  );
};
