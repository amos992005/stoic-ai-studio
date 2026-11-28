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
 * Episode 1, scene 2 — the clock: a square wave and a GHz meter.
 *
 * The waveform is genuinely periodic. One cycle is drawn per `CYCLE_FRAMES`,
 * so the trace scrolls at exactly the rate the meter counts, and the meter's
 * readout is derived from the same clock — the two cannot disagree, which is
 * the whole point of the scene.
 */

/** Frames per clock period. Two periods a second reads as "fast". */
const CYCLE_FRAMES = 15;
const WAVE_WIDTH = 940;
const WAVE_HEIGHT = 260;
const TARGET_GHZ = 5.0;

export const Ep01Clock: React.FC = () => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();

  const title = spring({ frame: frame - 1, fps, config: { damping: 200 } });
  const meter = spring({
    frame: frame - 12,
    fps,
    config: { damping: 30, stiffness: 60, mass: 1.4 },
  });
  const ghz = TARGET_GHZ * Math.min(1, meter);

  // Scroll offset in pixels within one cycle: continuous, never resets visibly.
  const scroll = (frame * (WAVE_WIDTH / CYCLE_FRAMES / 2)) % (WAVE_WIDTH / 8);

  // Build one screen of square wave, two full cycles across.
  const points: string[] = [];
  const cycles = 4;
  const stepWidth = WAVE_WIDTH / (cycles * 2);
  for (let i = 0; i <= cycles * 2; i++) {
    const x = i * stepWidth;
    const high = i % 2 === 0;
    const y = high ? 20 : WAVE_HEIGHT - 20;
    points.push(`${x},${y}`);
    if (i < cycles * 2) {
      points.push(`${x + stepWidth},${y}`);
    }
  }

  // The high phase of the wave lights up when the clock is high.
  const clockHigh = Math.floor(frame / (CYCLE_FRAMES / 2)) % 2 === 0;

  return (
    <AbsoluteFill style={{ backgroundColor: COLORS.ink }}>
      <Backdrop mood="violet" intensity={0.75} />
      <AbsoluteFill
        style={{ justifyContent: "center", alignItems: "center" }}
      >
        <GlowOrb size={980} color={COLORS.gold} opacity={0.1}
          style={{ position: "absolute", top: 560 }} />
      </AbsoluteFill>

      <AbsoluteFill style={{ padding: "0 70px 300px", justifyContent: "center" }}>
        <div
          style={{
            fontFamily: FONTS.text,
            fontSize: 26,
            fontWeight: 800,
            letterSpacing: "0.42em",
            color: COLORS.gold,
            opacity: title,
            marginBottom: 18,
          }}
        >
          THE CLOCK CYCLE
        </div>
        <div
          style={{
            fontFamily: FONTS.display,
            fontSize: 96,
            lineHeight: 1,
            color: COLORS.white,
            opacity: title,
            transform: `translateY(${(1 - title) * 24}px)`,
            marginBottom: 46,
          }}
        >
          EVERY TICK, ON TIME
        </div>

        {/* ---- square wave ---- */}
        <div
          style={{
            position: "relative",
            height: WAVE_HEIGHT + 40,
            borderRadius: 26,
            border: `1px solid ${COLORS.faint}`,
            background:
              "linear-gradient(160deg, rgba(255,255,255,0.06), rgba(255,255,255,0.02))",
            overflow: "hidden",
            padding: 20,
          }}
        >
          <svg width={WAVE_WIDTH} height={WAVE_HEIGHT}>
            <defs>
              <filter id="wave-glow" x="-20%" y="-40%" width="140%" height="180%">
                <feGaussianBlur stdDeviation="7" result="b" />
                <feMerge>
                  <feMergeNode in="b" />
                  <feMergeNode in="SourceGraphic" />
                </feMerge>
              </filter>
              {/* The moving window makes the trace read as "scrolling". */}
              <clipPath id="wave-clip">
                <rect x={0} y={0} width={WAVE_WIDTH} height={WAVE_HEIGHT} />
              </clipPath>
            </defs>
            <g clipPath="url(#wave-clip)">
              <g transform={`translate(${-scroll}, 0)`}>
                <polyline
                  points={points.join(" ")}
                  fill="none"
                  stroke={clockHigh ? COLORS.gold : COLORS.mint}
                  strokeWidth={7}
                  strokeLinejoin="miter"
                  filter="url(#wave-glow)"
                />
              </g>
            </g>
          </svg>

          {/* the "now" marker: a vertical line with a dot on the trace */}
          <div
            style={{
              position: "absolute",
              top: 20,
              bottom: 20,
              left: WAVE_WIDTH - 40,
              width: 2,
              background: `linear-gradient(180deg, transparent, ${COLORS.white}88, transparent)`,
            }}
          />
          <div
            style={{
              position: "absolute",
              top: clockHigh ? 52 : WAVE_HEIGHT - 44,
              left: WAVE_WIDTH - 46,
              width: 14,
              height: 14,
              borderRadius: "50%",
              background: clockHigh ? COLORS.gold : COLORS.mint,
              boxShadow: `0 0 26px ${clockHigh ? COLORS.gold : COLORS.mint}`,
            }}
          />
        </div>

        {/* ---- meter ---- */}
        <div
          style={{
            marginTop: 54,
            display: "flex",
            alignItems: "flex-end",
            gap: 18,
          }}
        >
          <div
            style={{
              fontFamily: FONTS.display,
              fontSize: 210,
              lineHeight: 0.85,
              color: COLORS.white,
              fontVariantNumeric: "tabular-nums",
            }}
          >
            {ghz.toFixed(1)}
          </div>
          <div
            style={{
              fontFamily: FONTS.display,
              fontSize: 84,
              lineHeight: 1,
              color: COLORS.gold,
              paddingBottom: 18,
            }}
          >
            GHz
          </div>
        </div>
        <div
          style={{
            fontFamily: FONTS.text,
            fontSize: 30,
            fontWeight: 600,
            color: COLORS.muted,
            marginTop: 6,
            opacity: interpolate(meter, [0.4, 1], [0, 1], {
              extrapolateRight: "clamp",
            }),
          }}
        >
          five billion ticks, every second
        </div>

        {/* bar that fills with the meter */}
        <div
          style={{
            marginTop: 26,
            height: 10,
            borderRadius: 6,
            background: "rgba(255,255,255,0.10)",
            overflow: "hidden",
          }}
        >
          <div
            style={{
              width: `${Math.min(1, meter) * 100}%`,
              height: "100%",
              borderRadius: 6,
              background: `linear-gradient(90deg, ${COLORS.mint}, ${COLORS.gold})`,
              boxShadow: `0 0 24px ${COLORS.gold}`,
            }}
          />
        </div>
      </AbsoluteFill>
    </AbsoluteFill>
  );
};
