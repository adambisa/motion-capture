import assert from 'node:assert/strict';
import { test } from 'node:test';
import { Exposure, mosaic } from '../../demo/layers.js';

const shape = { count: 2, cols: 8, rows: 8, mapW: 8, mapH: 6 };

/** Map 0 sits at a steady 3 with one spot at 6; map 1 is steady with a hair of noise. */
function layer() {
  const data = new Float32Array(2 * 64).fill(3);
  data[2 * 8 + 1] = 6; // x 1, y 2
  data[64 + 2 * 8 + 1] = 3.05;
  return data;
}

test('brightness shows where a map leaves its usual level, mirrored', () => {
  const data = layer();
  const m = mosaic('t', data, shape, new Exposure().update('t', data, shape));
  const red = (x, y) => m.pixels[(y * m.width + x) * 4];
  assert.deepEqual([m.width, m.height, m.side], [17, 6, 2]);
  assert.equal(red(6, 2), 236); // the spot, mirrored from x 1 to x 6: paper white
  assert.equal(red(1, 2), 13); // the steady level: black
  assert.ok(red(9 + 6, 2) < 60, 'noise in a quiet map stays dark');
});
