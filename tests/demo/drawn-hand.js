// @ts-check
// A cartoon hand, so tests have a hand to find without anyone's photo in the repo.

/** @param {number} width @param {number} height @param {[number, number, number][]} hands  x, y, scale @returns {Uint8ClampedArray} RGBA */
export function drawHands(width, height, hands) {
  const out = new Uint8ClampedArray(width * height * 4);
  // Each part is a capsule: x0, y0, x1, y1, radius, in a hand about 1 unit tall.
  const parts = [
    [-0.06, 0.12, 0.06, 0.12, 0.2], [0, 0.2, 0, 0.75, 0.12],
    [-0.17, 0, -0.24, -0.34, 0.05], [-0.06, -0.04, -0.08, -0.46, 0.053],
    [0.06, -0.04, 0.08, -0.43, 0.052], [0.17, 0.02, 0.23, -0.27, 0.044],
    [-0.2, 0.18, -0.4, -0.02, 0.055],
  ];
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const o = (y * width + x) * 4;
      let colour = [58 + (x * 30) / width, 66 + (y * 24) / height, 78];
      for (const [hx, hy, scale] of hands) {
        const px = (x - hx) / scale;
        const py = (y - hy) / scale;
        let depth = -1;
        for (const [x0, y0, x1, y1, r] of parts) {
          const dx = x1 - x0;
          const dy = y1 - y0;
          const t = Math.max(0, Math.min(1, ((px - x0) * dx + (py - y0) * dy) / (dx * dx + dy * dy)));
          depth = Math.max(depth, 1 - Math.hypot(px - x0 - t * dx, py - y0 - t * dy) / r);
        }
        if (depth > 0) {
          const light = 0.62 + 0.38 * Math.min(1, depth * 1.6);
          colour = [226 * light, 172 * light, 144 * light];
        }
      }
      out.set([...colour, 255], o);
    }
  }
  return out;
}
