import React from "react";
import {
  AbsoluteFill,
  interpolate,
  spring,
  useCurrentFrame,
  useVideoConfig,
} from "remotion";
import { Backdrop } from "../components/Backdrop";
import { GlowOrb } from "../components/GlowOrb";
import { COLORS, FONTS } from "../theme";

/**
 * Episode 1, scene 3 — Fetch → Decode → Execute.
 *
 * A vertical flow diagram, because the reel is vertical: three stages stacked
 * down the frame with glowing packets travelling between them. Each stage
 * lights up in turn as a packet reaches it, so the diagram reads as a
 * process happening rather than three boxes existing.
 *
 * The packet timing is the animation's spine: `PACKET_PERIOD` frames per
 * full traversal, and each stage's highlight is derived from the same clock,
 * so the glow always coincides with a packet arriving.
 */

const STAGES = [
  {
    key: "fetch",
    label: "FETCH",
    detail: "pull the instruction from memory",
    colour: COLORS.mint,
  },
  {
    key: "decode",
    label: "DECODE",
    detail: "work out what it means",
    colour: COLORS.gold,
  },
  {
    key: "execute",
    label: "EXECUTE",
    detail: "do it, in one clock cycle",
    colour: COLORS.violet,
  },
] as const;

const PACKET_PERIOD = 54;
const PACKETS = 3;

export const Ep01Pipeline: React.FC = () => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();

  const title = spring({ frame: frame - 1, fps, config: { damping: 200 } });

  const stageEnter = (index: number) =>
    spring({
      frame: frame - (8 + index * 9),
      fps,
      config: { damping: 16, stiffness: 120, mass: 0.8 },
    });

  return (
    <AbsoluteFill style={{ backgroundColor: COLORS.ink }}>
      <Backdrop mood="violet" intensity={0.8} />
      <AbsoluteFill style={{ justifyContent: "center", alignItems: "center" }}>
        <GlowOrb size={900} color={COLORS.violet} opacity={0.12}
          style={{ position: "absolute", top: 700 }} />
      </AbsoluteFill>

      <AbsoluteFill style={{ justifyContent: "center", padding: "0 64px 300px" }}>
        <div
          style={{
            fontFamily: FONTS.text,
            fontSize: 25,
            fontWeight: 800,
            letterSpacing: "0.4em",
            color: COLORS.mint,
            opacity: title,
            marginBottom: 14,
            textAlign: "center",
          }}
        >
          THE INSTRUCTION CYCLE
        </div>
        <div
          style={{
            fontFamily: FONTS.display,
            fontSize: 84,
            lineHeight: 1,
            color: COLORS.white,
            opacity: title,
            textAlign: "center",
            marginBottom: 52,
          }}
        >
          THREE STEPS, REPEATED FOREVER
        </div>

        <div style={{ position: "relative" }}>
          {/* the spine the packets run down */}
          <div
            style={{
              position: "absolute",
              top: 90,
              bottom: 90,
              left: 46,
              width: 4,
              borderRadius: 2,
              background: `linear-gradient(180deg, ${COLORS.mint}66, ${COLORS.gold}66, ${COLORS.violet}66)`,
            }}
          />

          {/* travelling data packets */}
          {Array.from({ length: PACKETS }).map((_, packet) => {
            const progress =
              ((frame + (packet * PACKET_PERIOD) / PACKETS) % PACKET_PERIOD) /
              PACKET_PERIOD;
            // Travel from the top of the first card to the bottom of the last.
            const top = interpolate(progress, [0, 1], [90, 700]);
            const activeStage = Math.min(2, Math.floor(progress * 3));
            const colour = STAGES[activeStage].colour;
            return (
              <div
                key={packet}
                style={{
                  position: "absolute",
                  left: 32,
                  top,
                  width: 32,
                  height: 32,
                  borderRadius: 8,
                  background: colour,
                  boxShadow: `0 0 34px ${colour}`,
                  transform: "rotate(45deg)",
                  opacity: interpolate(progress, [0, 0.08, 0.9, 1], [0, 1, 1, 0]),
                }}
              />
            );
          })}

          {STAGES.map((stage, index) => {
            const enter = stageEnter(index);
            // Which stage the current packet is inside, if any.
            const packetProgress = (frame % PACKET_PERIOD) / PACKET_PERIOD;
            const lit = Math.min(2, Math.floor(packetProgress * 3)) === index;
            return (
              <div
                key={stage.key}
                style={{
                  position: "relative",
                  marginLeft: 12,
                  marginBottom: index === STAGES.length - 1 ? 0 : 26,
                  padding: "30px 32px 30px 96px",
                  borderRadius: 28,
                  border: `1px solid ${lit ? stage.colour : "rgba(255,255,255,0.12)"}`,
                  background: lit
                    ? `linear-gradient(120deg, ${stage.colour}1f, rgba(255,255,255,0.03))`
                    : "linear-gradient(120deg, rgba(255,255,255,0.06), rgba(255,255,255,0.02))",
                  boxShadow: lit ? `0 0 60px -12px ${stage.colour}` : "none",
                  transform: `translateX(${(1 - enter) * 70}px)`,
                  opacity: enter,
                }}
              >
                {/* the numbered node on the spine */}
                <div
                  style={{
                    position: "absolute",
                    left: 18,
                    top: "50%",
                    marginTop: -22,
                    width: 44,
                    height: 44,
                    borderRadius: "50%",
                    border: `3px solid ${stage.colour}`,
                    background: COLORS.ink,
                    display: "flex",
                    alignItems: "center",
                    justifyContent: "center",
                    fontFamily: FONTS.text,
                    fontSize: 22,
                    fontWeight: 900,
                    color: stage.colour,
                    boxShadow: lit ? `0 0 30px ${stage.colour}` : "none",
                  }}
                >
                  {index + 1}
                </div>
                <div
                  style={{
                    fontFamily: FONTS.display,
                    fontSize: 76,
                    lineHeight: 1,
                    color: lit ? COLORS.white : "rgba(255,255,255,0.86)",
                    letterSpacing: "0.02em",
                    textShadow: lit ? `0 0 40px ${stage.colour}88` : "none",
                  }}
                >
                  {stage.label}
                </div>
                <div
                  style={{
                    fontFamily: FONTS.text,
                    fontSize: 27,
                    fontWeight: 500,
                    color: COLORS.muted,
                    marginTop: 8,
                  }}
                >
                  {stage.detail}
                </div>
              </div>
            );
          })}
        </div>
      </AbsoluteFill>
    </AbsoluteFill>
  );
};
