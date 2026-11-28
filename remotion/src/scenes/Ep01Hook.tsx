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
import { GlowOrb } from "../components/GlowOrb";
import { COLORS, FONTS } from "../theme";

/**
 * Episode 1, scene 1 — the hook: "5 Billion Decisions Per Second".
 *
 * The number is the hero: it counts up to 5 while the word "billion" lands
 * under it, with circuit traces routing themselves in behind. Everything here
 * is spring-driven so the scene has weight on entry rather than fading in.
 */
export const Ep01Hook: React.FC = () => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();

  const kicker = spring({ frame: frame - 2, fps, config: { damping: 200 } });
  const bigNumber = spring({
    frame: frame - 6,
    fps,
    config: { damping: 12, stiffness: 150, mass: 0.7 },
  });
  const billion = spring({
    frame: frame - 20,
    fps,
    config: { damping: 14, stiffness: 130 },
  });
  const perSecond = spring({
    frame: frame - 34,
    fps,
    config: { damping: 18, stiffness: 110 },
  });

  // Count 0 -> 5 on the same curve as the spring, so number and scale agree.
  const count = interpolate(bigNumber, [0, 1], [0, 5]);

  // Slow push-in keeps the frame alive during the hold.
  const push = interpolate(frame, [0, 105], [1, 1.045], {
    extrapolateRight: "clamp",
  });

  return (
    <AbsoluteFill style={{ backgroundColor: COLORS.ink }}>
      <Backdrop mood="violet" intensity={0.9} />
      <CircuitTraces opacity={0.85} />

      <AbsoluteFill
        style={{ justifyContent: "center", alignItems: "center", paddingBottom: 300 }}
      >
        <GlowOrb size={900} color={COLORS.mint} opacity={0.16}
          style={{ position: "absolute" }} />
      </AbsoluteFill>

      <AbsoluteFill
        style={{
          justifyContent: "center",
          alignItems: "center",
          padding: "0 80px",
          textAlign: "center",
          transform: `scale(${push})`,
        }}
      >
        <div
          style={{
            fontFamily: FONTS.text,
            fontSize: 26,
            fontWeight: 800,
            letterSpacing: "0.44em",
            color: COLORS.mint,
            opacity: kicker,
            marginBottom: 26,
          }}
        >
          TECH &amp; ENGINEERING
        </div>

        <div
          style={{
            display: "flex",
            alignItems: "flex-start",
            justifyContent: "center",
            gap: 4,
            transform: `scale(${0.8 + bigNumber * 0.2})`,
            opacity: Math.min(1, bigNumber * 1.5),
          }}
        >
          <div
            style={{
              fontFamily: FONTS.display,
              fontSize: 430,
              lineHeight: 0.84,
              color: COLORS.white,
              fontVariantNumeric: "tabular-nums",
              textShadow: `0 0 90px ${COLORS.mint}55`,
            }}
          >
            {Math.round(count)}
          </div>
          <div
            style={{
              fontFamily: FONTS.display,
              fontSize: 118,
              lineHeight: 1,
              color: COLORS.gold,
              marginTop: 40,
              transform: `scale(${0.6 + billion * 0.4}) rotate(${(1 - billion) * -8}deg)`,
              opacity: billion,
              transformOrigin: "left center",
            }}
          >
            BILLION
          </div>
        </div>

        <div
          style={{
            fontFamily: FONTS.display,
            fontSize: 116,
            lineHeight: 1.05,
            letterSpacing: "-0.005em",
            marginTop: 8,
            color: "transparent",
            backgroundImage: `linear-gradient(96deg, ${COLORS.white} 0%, ${COLORS.mint} 60%, ${COLORS.violet} 100%)`,
            WebkitBackgroundClip: "text",
            backgroundClip: "text",
            transform: `translateY(${(1 - perSecond) * 40}px)`,
            opacity: Math.min(1, perSecond * 1.4),
          }}
        >
          DECISIONS
        </div>

        <div
          style={{
            fontFamily: FONTS.text,
            fontSize: 40,
            fontWeight: 700,
            letterSpacing: "0.3em",
            color: COLORS.muted,
            marginTop: 22,
            opacity: perSecond,
            transform: `translateY(${(1 - perSecond) * 22}px)`,
          }}
        >
          PER SECOND
        </div>
      </AbsoluteFill>
    </AbsoluteFill>
  );
};
