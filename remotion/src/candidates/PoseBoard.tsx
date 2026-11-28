import React from "react";
import { AbsoluteFill } from "remotion";
import type { Box } from "./poses";

/**
 * Draws the pose catalog onto the still, in the place the scenes put it.
 *
 * This is deliberately plain: no gradients, no glow, no motion. It is a
 * *measurement target*. If the type glowed, the scorer's contrast number would
 * include the glow and stop measuring whether the text can be read; if it
 * moved, frame 0 and frame 45 would disagree. The beauty lives in the real
 * composition — this exists so the arena can score a candidate's layout
 * without paying for a video render.
 *
 * Everything is drawn at the coordinate the shots use, flat on the reel's
 * background, so the numbers are comparable between candidates.
 */
export const PoseBoard: React.FC<{
  boxes: readonly Box[];
  /** Draw the faint PCB traces the hardware candidates sit on. */
  skyline?: boolean;
}> = ({ boxes, skyline = false }) => (
  <AbsoluteFill style={{ backgroundColor: "#05060A" }}>
    {skyline ? (
      <svg
        width="1080"
        height="1920"
        viewBox="0 0 1080 1920"
        style={{ position: "absolute", inset: 0 }}
      >
        {[
          "M-20,320 H240 V500 H430 V700 H600",
          "M-20,900 H300 V1100 H520",
          "M1100,420 H820 V620 H640 V820",
          "M1100,1280 H860 V1080 H700",
          "M140,1600 H380 V1440 H560",
        ].map((d, index) => (
          <path
            key={index}
            d={d}
            fill="none"
            stroke="rgba(94,234,212,0.20)"
            strokeWidth={3}
          />
        ))}
      </svg>
    ) : null}

    {boxes.map((box) => (
      <div
        key={box.id}
        style={{
          position: "absolute",
          left: box.x,
          top: box.y,
          width: box.width,
          // Height is enforced, not implied: the scorer reads overflow from
          // the painted result, so the box has to be a hard boundary.
          height: box.height,
          overflow: "hidden",
          display: "flex",
          alignItems: "center",
          justifyContent: box.kind === "caption" ? "flex-start" : "flex-start",
          fontFamily: box.kind === "kicker" ? "Inter" : "Anton",
          fontSize: box.fontSize,
          lineHeight: 1.02,
          fontWeight: box.kind === "kicker" ? 800 : 400,
          letterSpacing: box.kind === "kicker" ? "0.42em" : "-0.01em",
          whiteSpace: "nowrap",
          color: box.colour,
        }}
      >
        {box.text}
      </div>
    ))}
  </AbsoluteFill>
);
