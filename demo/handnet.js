// @ts-check
// HandNet's input and output, ported from motion/hands.py. Pure functions, so
// tests can hold them against the Python version (see handnet.test.js).

/** @typedef {{ cx: number, cy: number, w: number, h: number, score: number }} Hand  fractions of the frame, 0..1 */

export const KEEP = 0.25; // score to keep following a hand
export const SPAWN = 0.5; // score to start a new one
const STRIDE = 4;
const MAX_HANDS = 6;

/**
 * RGBA pixels to RGB planes scaled to -1..1, as the network was trained.
 * @param {Uint8ClampedArray | Uint8Array} rgba @param {number} pixels @returns {Float32Array}
 */
export function toInput(rgba, pixels) {
  const out = new Float32Array(pixels * 3);
  for (let i = 0; i < pixels; i++) {
    out[i] = rgba[i * 4] / 127.5 - 1;
    out[pixels + i] = rgba[i * 4 + 1] / 127.5 - 1;
    out[pixels * 2 + i] = rgba[i * 4 + 2] / 127.5 - 1;
  }
  return out;
}

/**
 * CenterNet decoding: every local maximum of the heatmap is a hand centre.
 * @param {Float32Array} raw  5 planes: heat logit, log w/4, log h/4, offset x, offset y
 * @param {number} cols @param {number} rows
 * @param {number} usedW @param {number} usedH  size of the frame inside the letterboxed input, px
 * @returns {{ hands: Hand[], heat: Float32Array }}
 */
export function decode(raw, cols, rows, usedW, usedH) {
  const n = cols * rows;
  const heat = new Float32Array(n);
  for (let i = 0; i < n; i++) heat[i] = 1 / (1 + Math.exp(-raw[i]));

  /** @type {Hand[]} */
  const hands = [];
  for (let y = 0; y < rows; y++) {
    for (let x = 0; x < cols; x++) {
      const i = y * cols + x;
      if (heat[i] < KEEP || !isPeak(heat, cols, rows, x, y)) continue;
      const cx = (x + raw[3 * n + i]) * STRIDE;
      const cy = (y + raw[4 * n + i]) * STRIDE;
      const w = Math.exp(raw[n + i]) * STRIDE;
      const h = Math.exp(raw[2 * n + i]) * STRIDE;
      const x0 = Math.max(0, cx - w / 2) / usedW;
      const y0 = Math.max(0, cy - h / 2) / usedH;
      const x1 = Math.min(usedW, cx + w / 2) / usedW;
      const y1 = Math.min(usedH, cy + h / 2) / usedH;
      if (x1 <= x0 || y1 <= y0) continue;
      hands.push({ cx: (x0 + x1) / 2, cy: (y0 + y1) / 2, w: x1 - x0, h: y1 - y0, score: heat[i] });
    }
  }
  hands.sort((a, b) => b.score - a.score);
  return { hands: hands.slice(0, MAX_HANDS), heat };
}

/** @param {Float32Array} heat @param {number} cols @param {number} rows @param {number} x @param {number} y */
function isPeak(heat, cols, rows, x, y) {
  const value = heat[y * cols + x];
  for (let j = Math.max(0, y - 1); j <= Math.min(rows - 1, y + 1); j++) {
    for (let i = Math.max(0, x - 1); i <= Math.min(cols - 1, x + 1); i++) {
      if (heat[j * cols + i] > value) return false;
    }
  }
  return true;
}
