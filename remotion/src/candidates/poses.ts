/**
 * The pose catalog: one definition of every on-screen element's box.
 *
 * Two things need to agree about where text is, and they run in different
 * languages at different times:
 *
 *  - the still renderer draws the boxes (`candidate_boxes.json`, written by
 *    `scripts/arena_select.py --prepare`), so the browser is showing exactly
 *    what is scored;
 *  - the scorer measures those pixels and checks each box against the frame.
 *
 * If the boxes were defined twice they would drift, and the scorer would bless
 * a layout the video does not use. So they are defined once, here, and both
 * sides derive from it. The geometry below is the layout the shots actually
 * render at: headline block above the caption band, captions at 1408-1868 px.
 */

export const FRAME = { width: 1080, height: 1920 } as const;

/** Kept in step with `Ep01CpuClock.tsx` and `KineticCaptions.tsx`. */
export const CAPTION_BAND = { top: 1408, bottom: 1868 } as const;

export type Box = {
  id: string;
  /** What this box is: "headline" is display type, "caption" is the overlay. */
  kind: "headline" | "caption" | "kicker";
  x: number;
  y: number;
  width: number;
  height: number;
  text: string;
  /** Point size, so the scorer can tell a 24 px label from a 100 px word. */
  fontSize: number;
  colour: string;
};

/** Anton at 96 px, three lines, tight leading: what the shots render. */
const HEADLINE = {
  x: 60,
  y: 700,
  width: 960,
  fontSize: 92,
  lineHeight: 96,
};

/**
 * The headline for a candidate, as boxes.
 *
 * One box per line: a single box around three lines would hide a line that
 * overflows horizontally, which is exactly the failure worth catching.
 */
export const headlineBoxes = (lines: readonly string[]): Box[] =>
  lines.map((text, index) => ({
    id: `headline-${index}`,
    kind: "headline",
    x: HEADLINE.x,
    y: HEADLINE.y + index * HEADLINE.lineHeight,
    width: HEADLINE.width,
    height: HEADLINE.lineHeight,
    text,
    fontSize: HEADLINE.fontSize,
    colour: "#FFFFFF",
  }));

/** A kicker above the headline: the series label. */
export const kickerBox = (text: string): Box => ({
  id: "kicker",
  kind: "kicker",
  x: 60,
  y: 560,
  width: 960,
  height: 40,
  text,
  fontSize: 26,
  colour: "#5EEAD4",
});

/**
 * Caption lines for a still, as boxes inside the caption band.
 *
 * The overlay's active word is the widest thing it draws; scoring the *line*
 * it sits on is the honest version of "is the caption legible", because that
 * is what shares the band with it.
 */
export const captionBoxes = (lines: readonly string[]): Box[] =>
  lines.map((text, index) => ({
    id: `caption-${index}`,
    kind: "caption",
    x: 70,
    y: CAPTION_BAND.top + index * 78,
    width: 940,
    height: 78,
    text,
    fontSize: 52,
    // The active word is white on the band; the rest are dimmed.
    colour: index === 0 ? "#FFFFFF" : "rgba(255,255,255,0.86)",
  }));
