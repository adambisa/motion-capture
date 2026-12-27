// @ts-check
// Turns a layer's numbers into a picture: every map it holds, side by side in a grid.

/** @typedef {{ name: string, pixels: Uint8ClampedArray, width: number, height: number, side: number,
 *              mapW: number, mapH: number, count: number }} Mosaic
 *  side: maps per row; mapW, mapH: size of one map without the 1 px gap after it */

export const GAP = 1;

/** Black through orange to paper white, as RGBA bytes for 256 levels. */
const RAMP = new Uint8ClampedArray(256 * 4);
for (let i = 0; i < 256; i++) {
  const t = i / 255;
  const [from, to, k] = t < 0.55 ? [[13, 13, 13], [255, 74, 28], t / 0.55] : [[255, 74, 28], [236, 235, 230], (t - 0.55) / 0.45];
  RAMP.set([...from.map((c, j) => c + (to[j] - c) * k), 255], i * 4);
}
const COLOURS = new Uint32Array(RAMP.buffer);

/** The part of a layer that covers the picture; the rest is grey padding.
 * @typedef {{ count: number, cols: number, rows: number, mapW: number, mapH: number }} Shape */

/**
 * What to subtract from each map, and how far to stretch it. Many filters sit at some
 * steady level all over the picture; what says something is where they leave it. So
 * brightness is distance from the map's own median, scaled by its recent maximum. The
 * floor stops an idle map's noise from being stretched into something meaningful.
 */
export class Exposure {
  static FLOOR = 0.6; // activations run 0..6
  /** @type {Map<string, Float32Array>} */
  #peaks = new Map();

  /** @param {string} name @param {Float32Array} data @param {Shape} shape @returns {{ base: Float32Array, peak: Float32Array }} */
  update(name, data, shape) {
    const { count, cols, rows, mapW, mapH } = shape;
    let peak = this.#peaks.get(name);
    if (!peak || peak.length !== count) {
      peak = new Float32Array(count).fill(Exposure.FLOOR);
      this.#peaks.set(name, peak);
    }
    const base = new Float32Array(count);
    const inside = new Float32Array((mapW - 2) * (mapH - 2));
    for (let c = 0; c < count; c++) {
      let n = 0;
      let low = Infinity;
      let high = 0;
      for (let y = 1; y < mapH - 1; y++) {
        const row = (c * rows + y) * cols;
        for (let x = 1; x < mapW - 1; x++) {
          const value = data[row + x];
          inside[n++] = value;
          if (value < low) low = value;
          if (value > high) high = value;
        }
      }
      base[c] = median(inside);
      const top = Math.max(high - base[c], base[c] - low);
      peak[c] = Math.max(Exposure.FLOOR, top, peak[c] * 0.97);
    }
    return { base, peak };
  }
}

const BINS = 96;
const bins = new Uint32Array(BINS + 1);

/** Median of values in 0..6, to the nearest 1/16: counting is much cheaper than sorting. @param {Float32Array} values */
function median(values) {
  bins.fill(0);
  for (let i = 0; i < values.length; i++) bins[(values[i] * (BINS / 6) + 0.5) | 0]++;
  let seen = 0;
  let bin = 0;
  while ((seen += bins[bin]) * 2 < values.length) bin++;
  return (bin / BINS) * 6;
}

/**
 * Draw every map, mirrored to match the selfie view. The outermost cells stay black:
 * there the filters hang over the picture's edge and react to that, not to anything in it.
 * @param {string} name @param {Float32Array} data @param {Shape} shape
 * @param {{ base: Float32Array, peak: Float32Array }} exposure @returns {Mosaic}
 */
export function mosaic(name, data, shape, { base, peak }) {
  const { count, cols, rows, mapW, mapH } = shape;
  const side = Math.ceil(Math.sqrt(count));
  const width = side * (mapW + GAP) - GAP;
  const height = Math.ceil(count / side) * (mapH + GAP) - GAP;
  const pixels = new Uint8ClampedArray(width * height * 4);
  const whole = new Uint32Array(pixels.buffer); // one number per RGBA pixel: far quicker to write
  whole.fill(COLOURS[0]);
  for (let c = 0; c < count; c++) {
    const left = (c % side) * (mapW + GAP);
    const top = Math.floor(c / side) * (mapH + GAP);
    const scale = 255 / peak[c];
    for (let y = 1; y < mapH - 1; y++) {
      for (let x = 1; x < mapW - 1; x++) {
        const value = data[(c * rows + y) * cols + (mapW - 1 - x)];
        const level = Math.min(255, Math.round(Math.abs(value - base[c]) * scale));
        whole[(top + y) * width + left + x] = COLOURS[level];
      }
    }
  }
  return { name, pixels, width, height, side, mapW, mapH, count };
}
