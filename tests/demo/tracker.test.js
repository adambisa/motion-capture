import assert from 'node:assert/strict';
import { test } from 'node:test';
import { HandTracker } from '../../demo/tracker.js';

const STEP = 1 / 30;
const hand = (x, score = 0.9) => ({ x, y: 0.5, w: 0.1, h: 0.1, score });

/** Feed one detection list per frame. */
function run(frames) {
  const tracker = new HandTracker();
  frames.forEach((seen, i) => {
    tracker.update(seen, 1 + i * STEP);
    tracker.advance(STEP, 1 + i * STEP);
  });
  return tracker;
}

test('a single false detection is never shown', () => {
  assert.equal(run([[hand(0.5)]]).shown.length, 0);
  assert.equal(run([[hand(0.5)], [], []]).shown.length, 0);
});

test('a weak detection cannot start a track but can keep one', () => {
  assert.equal(run(Array(5).fill([hand(0.5, 0.3)])).tracks.length, 0);
  assert.equal(run([...Array(5).fill([hand(0.5)]), ...Array(40).fill([hand(0.5, 0.3)])]).shown.length, 1);
});

test('a moving hand keeps its ID and place through a short miss', () => {
  const path = Array.from({ length: 48 }, (_, i) => (i >= 40 && i < 45 ? [] : [hand(0.2 + i * 0.01)]));
  const { shown } = run(path);
  assert.deepEqual(shown.map((t) => t.id), [1]);
  assert.ok(Math.abs(shown[0].x - 0.67) < 0.04, `x ${shown[0].x}`);
});

test('two hands passing at different heights keep their own IDs', () => {
  const frames = Array.from({ length: 40 }, (_, i) => [
    { ...hand(0.2 + i * 0.015), y: 0.3 }, { ...hand(0.8 - i * 0.015), y: 0.7 }]);
  const byId = Object.fromEntries(run(frames).shown.map((t) => [t.id, t.y]));
  assert.ok(Math.abs(byId[1] - 0.3) < 0.02 && Math.abs(byId[2] - 0.7) < 0.02);
});

test('a hand that leaves is forgotten', () => {
  assert.equal(run([...Array(20).fill([hand(0.5)]), ...Array(25).fill([])]).tracks.length, 0);
});
