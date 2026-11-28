import React from "react";
import { AbsoluteFill, interpolate, spring, useCurrentFrame, useVideoConfig } from "remotion";
import { Backdrop } from "./Backdrop";
import { CircuitTraces } from "./CircuitTraces";
import { GlowOrb } from "./GlowOrb";
import { COLORS, FONTS } from "../theme";

/**
 * One cut of the reel.
 *
 * A shot is a *kind* plus a duration; the composition lays them out and this
 * component draws whichever kind it is given. Keeping every shot in one file
 * is deliberate: they share the entrance (a fast scale-pop from 0.94 with a
 * touch of rotation) and the palette, so eight different pictures still feel
 * like one edit. The moment they live in separate files, each grows its own
 * easing and the reel stops feeling cut to a rhythm.
 *
 * Shot kinds are named in `scripts/candidates.py`; a candidate's `shots` list
 * is the edit. Adding a picture means adding a case here and naming it there.
 */

export type ShotKind =
  | "hook-number"
  | "circuit-zoom"
  | "split-1995-2026"
  | "die-closeup"
  | "clock-wave"
  | "ghz-meter"
  | "pipeline-spine"
  | "stage-fetch"
  | "stage-decode"
  | "stage-execute"
  | "outro-cta";

/** Shared entrance: a hard pop that reads as "cut to", not "fade in". */
const usePop = (delay = 0) => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();
  return spring({
    frame: frame - delay,
    fps,
    config: { damping: 13, stiffness: 260, mass: 0.5 },
  });
};

const Kicker: React.FC<{ children: React.ReactNode; color?: string }> = ({
  children,
  color = COLORS.mint,
}) => (
  <div
    style={{
      fontFamily: FONTS.text,
      fontSize: 24,
      fontWeight: 800,
      letterSpacing: "0.42em",
      color,
      marginBottom: 18,
    }}
  >
    {children}
  </div>
);

const Big: React.FC<{ children: React.ReactNode; size?: number; color?: string }> = ({
  children,
  size = 220,
  color = COLORS.white,
}) => (
  <div
    style={{
      fontFamily: FONTS.display,
      fontSize: size,
      lineHeight: 0.9,
      color,
      fontVariantNumeric: "tabular-nums",
    }}
  >
    {children}
  </div>
);

const Label: React.FC<{ children: React.ReactNode }> = ({ children }) => (
  <div
    style={{
      fontFamily: FONTS.text,
      fontSize: 30,
      fontWeight: 600,
      color: COLORS.muted,
      marginTop: 12,
    }}
  >
    {children}
  </div>
);

/** A square wave that scrolls; one period per `cycle` frames. */
const SquareWave: React.FC<{ width: number; height: number; cycle: number }> = ({
  width,
  height,
  cycle,
}) => {
  const frame = useCurrentFrame();
  const cycles = 4;
  const step = width / (cycles * 2);
  const points: string[] = [];
  for (let i = 0; i <= cycles * 2; i++) {
    const x = i * step;
    const y = i % 2 === 0 ? 22 : height - 22;
    points.push(`${x},${y}`);
    if (i < cycles * 2) points.push(`${x + step},${y}`);
  }
  const scroll = ((frame % cycle) / cycle) * step * 2;
  const high = Math.floor(frame / (cycle / 2)) % 2 === 0;
  return (
    <svg width={width} height={height} style={{ overflow: "hidden" }}>
      <defs>
        <filter id="shot-wave-glow" x="-20%" y="-40%" width="140%" height="180%">
          <feGaussianBlur stdDeviation="8" result="b" />
          <feMerge>
            <feMergeNode in="b" />
            <feMergeNode in="SourceGraphic" />
          </feMerge>
        </filter>
      </defs>
      <g clipPath="url(#shot-wave-clip)">
        <defs>
          <clipPath id="shot-wave-clip">
            <rect x={0} y={0} width={width} height={height} />
          </clipPath>
        </defs>
        <g transform={`translate(${-scroll}, 0)`}>
          {/* Two repeats so the scroll never runs out of trace. */}
          <polyline
            points={points.join(" ")}
            fill="none"
            stroke={high ? COLORS.gold : COLORS.mint}
            strokeWidth={8}
            filter="url(#shot-wave-glow)"
          />
          <polyline
            points={points.join(" ")}
            transform={`translate(${width}, 0)`}
            fill="none"
            stroke={high ? COLORS.gold : COLORS.mint}
            strokeWidth={8}
            filter="url(#shot-wave-glow)"
          />
        </g>
      </g>
    </svg>
  );
};

/** The three pipeline stages, as one compact diagram. */
const Stages: React.FC<{ highlight: number }> = ({ highlight }) => (
  <div style={{ display: "flex", flexDirection: "column", gap: 20, width: 840 }}>
    {[
      { label: "FETCH", detail: "pull the instruction", colour: COLORS.mint },
      { label: "DECODE", detail: "work out what it means", colour: COLORS.gold },
      { label: "EXECUTE", detail: "do it, in one cycle", colour: COLORS.violet },
    ].map((stage, index) => {
      const lit = index === highlight;
      return (
        <div
          key={stage.label}
          style={{
            display: "flex",
            alignItems: "center",
            gap: 26,
            padding: "30px 34px",
            borderRadius: 26,
            border: `2px solid ${lit ? stage.colour : "rgba(255,255,255,0.10)"}`,
            background: lit
              ? `linear-gradient(120deg, ${stage.colour}22, rgba(255,255,255,0.04))`
              : "rgba(255,255,255,0.035)",
            boxShadow: lit ? `0 0 60px -8px ${stage.colour}` : "none",
            transform: `scale(${lit ? 1.02 : 1})`,
          }}
        >
          <div
            style={{
              width: 46,
              height: 46,
              borderRadius: "50%",
              display: "flex",
              alignItems: "center",
              justifyContent: "center",
              background: lit ? stage.colour : "rgba(255,255,255,0.10)",
              color: lit ? COLORS.ink : COLORS.muted,
              fontFamily: FONTS.text,
              fontWeight: 800,
              fontSize: 24,
            }}
          >
            {index + 1}
          </div>
          <div>
            <div style={{ fontFamily: FONTS.display, fontSize: 62, color: COLORS.white }}>
              {stage.label}
            </div>
            <div
              style={{
                fontFamily: FONTS.text,
                fontSize: 24,
                color: COLORS.muted,
                marginTop: 2,
              }}
            >
              {stage.detail}
            </div>
          </div>
        </div>
      );
    })}
  </div>
);

export const Shot: React.FC<{ kind: ShotKind; index: number }> = ({ kind, index }) => {
  const frame = useCurrentFrame();
  const pop = usePop(0);
  const scale = 0.94 + pop * 0.06;
  // Alternating tilt keeps consecutive cards from looking identical.
  const tilt = (1 - pop) * (index % 2 === 0 ? -2.2 : 2.2);

  return (
    <AbsoluteFill style={{ backgroundColor: COLORS.ink }}>
      <Backdrop mood={kind === "outro-cta" ? "gold" : "violet"} intensity={0.85} />
      <CircuitTraces opacity={kind === "circuit-zoom" ? 1 : 0.55} />

      <AbsoluteFill
        style={{
          justifyContent: "center",
          alignItems: "center",
          paddingBottom: 300,
          transform: `scale(${scale}) rotate(${tilt}deg)`,
        }}
      >
        {kind === "hook-number" || kind === "circuit-zoom" ? (
          <>
            <GlowOrb size={880} color={COLORS.mint} opacity={0.16} style={{ position: "absolute" }} />
            <Kicker>{kind === "circuit-zoom" ? "INSIDE THE DIE" : "TECH & ENGINEERING"}</Kicker>
            <div style={{ display: "flex", alignItems: "flex-start", gap: 8 }}>
              <Big size={400}>{Math.round(interpolate(pop, [0, 1], [0, 5]))}</Big>
              <div
                style={{
                  fontFamily: FONTS.display,
                  fontSize: 104,
                  color: COLORS.gold,
                  marginTop: 30,
                  opacity: interpolate(pop, [0.35, 1], [0, 1], { extrapolateRight: "clamp" }),
                }}
              >
                BILLION
              </div>
            </div>
            <Big size={96}>DECISIONS</Big>
            <Label>per second, every second</Label>
          </>
        ) : null}

        {kind === "die-closeup" ? (
          <>
            <Kicker color={COLORS.violet}>SILICON</Kicker>
            <div
              style={{
                width: 620,
                height: 620,
                borderRadius: 28,
                border: `2px solid ${COLORS.mint}66`,
                background:
                  "repeating-linear-gradient(90deg, rgba(94,234,212,0.14) 0 2px, transparent 2px 46px), repeating-linear-gradient(0deg, rgba(139,124,246,0.14) 0 2px, transparent 2px 46px)",
                boxShadow: `0 0 120px -20px ${COLORS.mint}`,
                display: "flex",
                alignItems: "center",
                justifyContent: "center",
              }}
            >
              <Big size={120} color={COLORS.white}>5 GHz</Big>
            </div>
            <Label>one clock, five billion times</Label>
          </>
        ) : null}

        {kind === "split-1995-2026" ? (
          <>
            <Kicker>THEN AND NOW</Kicker>
            <div style={{ display: "flex", gap: 26, alignItems: "stretch" }}>
              {[
                { year: "1995", speed: "100", unit: "MHz", color: COLORS.muted },
                { year: "2026", speed: "5.0", unit: "GHz", color: COLORS.gold },
              ].map((side, i) => (
                <div
                  key={side.year}
                  style={{
                    width: 420,
                    padding: "34px 28px",
                    borderRadius: 26,
                    border: `2px solid ${i === 1 ? COLORS.gold : "rgba(255,255,255,0.12)"}`,
                    background:
                      i === 1 ? "rgba(245,196,107,0.10)" : "rgba(255,255,255,0.035)",
                    textAlign: "center",
                  }}
                >
                  <div
                    style={{
                      fontFamily: FONTS.text,
                      fontSize: 30,
                      fontWeight: 800,
                      letterSpacing: "0.2em",
                      color: COLORS.muted,
                    }}
                  >
                    {side.year}
                  </div>
                  <Big size={150} color={side.color}>{side.speed}</Big>
                  <div style={{ fontFamily: FONTS.display, fontSize: 52, color: COLORS.white }}>
                    {side.unit}
                  </div>
                </div>
              ))}
            </div>
            <Label>same three steps, 50x faster</Label>
          </>
        ) : null}

        {kind === "clock-wave" ? (
          <>
            <Kicker color={COLORS.gold}>THE CLOCK CYCLE</Kicker>
            <Big size={88}>EVERY TICK, ON TIME</Big>
            <div
              style={{
                marginTop: 34,
                padding: 18,
                borderRadius: 24,
                border: `1px solid ${COLORS.faint}`,
                background: "rgba(255,255,255,0.04)",
              }}
            >
              <SquareWave width={880} height={260} cycle={15} />
            </div>
          </>
        ) : null}

        {kind === "ghz-meter" ? (
          <>
            <Kicker color={COLORS.gold}>THE NUMBER</Kicker>
            <div style={{ display: "flex", alignItems: "flex-end", gap: 16 }}>
              <Big size={300}>{interpolate(pop, [0, 1], [0, 5]).toFixed(1)}</Big>
              <div
                style={{
                  fontFamily: FONTS.display,
                  fontSize: 90,
                  color: COLORS.gold,
                  paddingBottom: 26,
                }}
              >
                GHz
              </div>
            </div>
            <div
              style={{
                marginTop: 18,
                width: 760,
                height: 12,
                borderRadius: 8,
                background: "rgba(255,255,255,0.10)",
                overflow: "hidden",
              }}
            >
              <div
                style={{
                  width: `${Math.min(1, pop) * 100}%`,
                  height: "100%",
                  background: `linear-gradient(90deg, ${COLORS.mint}, ${COLORS.gold})`,
                }}
              />
            </div>
            <Label>five billion ticks, every second</Label>
          </>
        ) : null}

        {kind === "pipeline-spine" ? (
          <>
            <Kicker>THE INSTRUCTION CYCLE</Kicker>
            <Big size={78}>THREE STEPS, FOREVER</Big>
            <div style={{ marginTop: 30 }}>
              <Stages highlight={Math.floor(frame / 14) % 3} />
            </div>
          </>
        ) : null}

        {kind === "stage-fetch" || kind === "stage-decode" || kind === "stage-execute" ? (
          <>
            <Kicker color={COLORS.gold}>
              {kind === "stage-fetch"
                ? "STEP ONE"
                : kind === "stage-decode"
                  ? "STEP TWO"
                  : "STEP THREE"}
            </Kicker>
            <Big size={150}>
              {kind === "stage-fetch"
                ? "FETCH"
                : kind === "stage-decode"
                  ? "DECODE"
                  : "EXECUTE"}
            </Big>
            <Label>
              {kind === "stage-fetch"
                ? "pull the instruction from memory"
                : kind === "stage-decode"
                  ? "work out what it means"
                  : "do it, in one clock cycle"}
            </Label>
            <div style={{ marginTop: 34, opacity: 0.9 }}>
              <SquareWave width={720} height={150} cycle={12} />
            </div>
          </>
        ) : null}

        {kind === "outro-cta" ? (
          <>
            <GlowOrb size={1100} color={COLORS.gold} opacity={0.16} style={{ position: "absolute" }} />
            <Kicker color={COLORS.gold}>EPISODE 01 · CPU</Kicker>
            <Big size={118} color={COLORS.white}>FOLLOW FOR</Big>
            <div
              style={{
                fontFamily: FONTS.display,
                fontSize: 118,
                lineHeight: 1,
                color: "transparent",
                backgroundImage: `linear-gradient(96deg, ${COLORS.gold}, ${COLORS.white})`,
                WebkitBackgroundClip: "text",
                backgroundClip: "text",
              }}
            >
              HOW THE WORLD
            </div>
            <Big size={118} color={COLORS.gold}>ACTUALLY WORKS</Big>
          </>
        ) : null}
      </AbsoluteFill>
    </AbsoluteFill>
  );
};
