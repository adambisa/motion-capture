// @ts-check
// Two drawn hands on a loop, so the network has something real to work on before
// (or without) the camera. Nothing is faked: it sees these pixels like any others.

/** Palm, forearm, four fingers and a thumb: x0, y0, x1, y1, radius. */
const PARTS = [
  [-0.06, 0.12, 0.06, 0.12, 0.2], [0, 0.2, 0, 1.6, 0.12],
  [-0.17, 0, -0.24, -0.34, 0.05], [-0.06, -0.04, -0.08, -0.46, 0.053],
  [0.06, -0.04, 0.08, -0.43, 0.052], [0.17, 0.02, 0.23, -0.27, 0.044],
  [-0.2, 0.18, -0.4, -0.02, 0.055],
];
/** Thick and dark to thin and light, so each part looks round. @type {[number, string][]} */
const SHADES = Array.from({ length: 10 }, (_, i) => {
  const light = 0.42 + 0.58 * Math.sqrt(i / 9);
  return [Math.sqrt(1 - (i / 10) ** 2), `rgb(${226 * light} ${172 * light} ${144 * light})`];
});

export const drawn = document.createElement('canvas');
drawn.width = 640;
drawn.height = 480;
const ctx = /** @type {CanvasRenderingContext2D} */ (drawn.getContext('2d'));

/** @param {number} seconds */
export function drawHands(seconds) {
  const back = ctx.createLinearGradient(0, 0, 640, 480);
  back.addColorStop(0, '#3a424e');
  back.addColorStop(1, '#585a4e');
  ctx.fillStyle = back;
  ctx.fillRect(0, 0, 640, 480);
  hand(185 + 55 * Math.sin(seconds * 0.8), 235 + 45 * Math.sin(seconds * 1.3), 185, 1, 0.16 * Math.sin(seconds * 1.7));
  hand(455 + 50 * Math.cos(seconds * 0.7), 245 + 40 * Math.cos(seconds * 1.1), 170, -1, 0.14 * Math.cos(seconds * 1.4));
}

/** @param {number} x @param {number} y @param {number} size @param {1 | -1} side @param {number} tilt */
function hand(x, y, size, side, tilt) {
  ctx.save();
  ctx.translate(x, y);
  ctx.rotate(tilt);
  ctx.scale(size * side, size);
  ctx.lineCap = 'round';
  for (const [thickness, colour] of SHADES) {
    ctx.strokeStyle = colour;
    for (const [x0, y0, x1, y1, r] of PARTS) {
      ctx.lineWidth = 2 * r * thickness;
      ctx.beginPath();
      ctx.moveTo(x0, y0);
      ctx.lineTo(x1, y1);
      ctx.stroke();
    }
  }
  ctx.restore();
}
