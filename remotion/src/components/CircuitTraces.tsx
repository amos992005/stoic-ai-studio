import React from "react";
import { AbsoluteFill, interpolate, useCurrentFrame } from "remotion";
import { COLORS } from "../theme";

/**
 * Glowing circuit traces with data pulses running along them.
 *
 * Each trace is an SVG polyline whose `stroke-dasharray` is animated: a long
 * dash gap with a short lit segment produces a pulse travelling along the
 * path, which is exactly how PCB art is animated in motion graphics — no
 * particle system and no canvas, so it rasterises cheaply on the CPU renderer.
 *
 * The layout is deterministic (fixed coordinates, generated once at module
 * scope) so every frame is identical between renders and the render is
 * reproducible.
 */

type Trace = { points: string; length: number; delay: number; speed: number };

/** Build an orthogonal, PCB-looking path from (x, y) toward the centre. */
const makeTrace = (
  startX: number,
  startY: number,
  segments: Array<[number, number]>,
): Trace => {
  let x = startX;
  let y = startY;
  const points: string[] = [`${x},${y}`];
  let length = 0;
  for (const [dx, dy] of segments) {
    x += dx;
    y += dy;
    points.push(`${x},${y}`);
    length += Math.abs(dx) + Math.abs(dy);
  }
  return {
    points: points.join(" "),
    length,
    // Deterministic pseudo-random stagger from the coordinates themselves, so
    // there is no Math.random() in a render (it would differ every frame).
    delay: (Math.abs(startX * 7 + startY * 13) % 90) / 30,
    speed: 0.9 + ((Math.abs(startY) % 7) / 7) * 0.8,
  };
};

const TRACES: Trace[] = [
  makeTrace(-40, 280, [[240, 0], [0, 160], [200, 0], [0, 170], [180, 0]]),
  makeTrace(-40, 620, [[300, 0], [0, -120], [160, 0], [0, 150], [140, 0]]),
  makeTrace(-40, 1180, [[220, 0], [0, -180], [240, 0], [0, -120], [160, 0]]),
  makeTrace(-40, 1560, [[280, 0], [0, -140], [180, 0], [0, -190], [200, 0]]),
  makeTrace(1120, 400, [[-300, 0], [0, 150], [-170, 0], [0, 140], [-150, 0]]),
  makeTrace(1120, 860, [[-240, 0], [0, -170], [-200, 0], [0, 130], [-180, 0]]),
  makeTrace(1120, 1340, [[-280, 0], [0, -150], [-160, 0], [0, -130], [-140, 0]]),
];

/** Vias: little rings at the ends of traces, lit in sequence. */
const VIAS = [
  { x: 500, y: 610, delay: 6 },
  { x: 580, y: 940, delay: 14 },
  { x: 480, y: 1250, delay: 22 },
  { x: 640, y: 221, delay: 10 },
  { x: 620, y: 1350, delay: 18 },
];

export const CircuitTraces: React.FC<{
  opacity?: number;
  color?: string;
  secondary?: string;
}> = ({ opacity = 1, color = COLORS.mint, secondary = COLORS.violet }) => {
  const frame = useCurrentFrame();

  return (
    <AbsoluteFill style={{ opacity }}>
      <svg
        width="1080"
        height="1920"
        viewBox="0 0 1080 1920"
        style={{ position: "absolute", inset: 0 }}
      >
        <defs>
          <filter id="trace-glow" x="-50%" y="-50%" width="200%" height="200%">
            <feGaussianBlur stdDeviation="6" result="blur" />
            <feMerge>
              <feMergeNode in="blur" />
              <feMergeNode in="SourceGraphic" />
            </feMerge>
          </filter>
        </defs>

        {TRACES.map((trace, traceIndex) => {
          const tint = traceIndex % 3 === 0 ? secondary : color;
          // Draw-in: the trace itself grows over the first ~20 frames, so the
          // board appears to be routed rather than simply switched on.
          const drawIn = interpolate(frame, [0, 22], [0, 1], {
            extrapolateRight: "clamp",
          });
          // The travelling pulse: one lit window moving along the path.
          const phase = ((frame - trace.delay * 30) * trace.speed) % (trace.length + 260);
          const head = Math.max(0, phase);
          return (
            <g key={traceIndex}>
              <polyline
                points={trace.points}
                fill="none"
                stroke={tint}
                strokeOpacity={0.16}
                strokeWidth={3}
                strokeLinecap="square"
                pathLength={trace.length}
                strokeDasharray={`${trace.length} ${trace.length}`}
                strokeDashoffset={trace.length * (1 - drawIn)}
              />
              <polyline
                points={trace.points}
                fill="none"
                stroke={tint}
                strokeWidth={5}
                strokeLinecap="round"
                filter="url(#trace-glow)"
                pathLength={trace.length}
                strokeDasharray={`70 ${trace.length}`}
                strokeDashoffset={-head}
                opacity={0.9}
              />
            </g>
          );
        })}

        {VIAS.map((via, index) => {
          // Each via blinks once as the pulse passes it.
          const blink = interpolate(
            (frame + via.delay * 6) % 70,
            [0, 6, 20, 70],
            [0.2, 1, 0.35, 0.2],
          );
          return (
            <g key={index} opacity={blink}>
              <circle cx={via.x} cy={via.y} r={13} fill="none"
                stroke={index % 2 ? COLORS.gold : COLORS.mint} strokeWidth={3} />
              <circle cx={via.x} cy={via.y} r={4}
                fill={index % 2 ? COLORS.gold : COLORS.mint} />
            </g>
          );
        })}
      </svg>
    </AbsoluteFill>
  );
};
