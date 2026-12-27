// The browser port must find the same hands as motion/hands.py. The expected boxes
// are what HandDetector.detect returned for the same drawn pictures.
import assert from 'node:assert/strict';
import { fileURLToPath } from 'node:url';
import { test } from 'node:test';
import * as ort from 'onnxruntime-web';
import { decode, toInput } from '../../demo/handnet.js';
import { drawHands } from './drawn-hand.js';

ort.env.wasm.numThreads = 1;

const cases = [
  {
    name: 'two hands, landscape', model: 'hand.onnx', width: 256, height: 192,
    hands: [[70, 90, 80], [190, 95, 70]],
    python: [{ box: [155, 63, 62, 64], score: 0.7057 }, { box: [31, 50, 63, 80], score: 0.5225 }],
  },
  {
    name: 'one hand, portrait', model: 'hand_portrait.onnx', width: 192, height: 256,
    hands: [[96, 120, 100]],
    python: [{ box: [55, 73, 78, 98], score: 0.3803 }, { box: [34, 58, 95, 105], score: 0.2742 }],
  },
];

for (const { name, model, width, height, hands, python } of cases) {
  test(name, async () => {
    const path = fileURLToPath(new URL(`../../demo/model/${model}`, import.meta.url));
    const session = await ort.InferenceSession.create(path, { executionProviders: ['wasm'] });
    const input = toInput(drawHands(width, height, hands), width * height);
    const output = await session.run({
      [session.inputNames[0]]: new ort.Tensor('float32', input, [1, 3, height, width]),
    });
    const raw = output.out.data;
    const found = decode(raw, width / 4, height / 4, width, height).hands;
    assert.equal(found.length, python.length);
    found.forEach((hand, i) => {
      const { box: [x, y, w, h], score } = python[i];
      assert.ok(Math.abs(hand.score - score) < 0.002, `score ${hand.score} vs ${score}`);
      // Python rounds each edge to a whole pixel.
      assert.ok(Math.abs((hand.cx - hand.w / 2) * width - x) <= 0.6);
      assert.ok(Math.abs((hand.cy - hand.h / 2) * height - y) <= 0.6);
      assert.ok(Math.abs((hand.cx + hand.w / 2) * width - (x + w)) <= 0.6);
      assert.ok(Math.abs((hand.cy + hand.h / 2) * height - (y + h)) <= 0.6);
    });
  });
}
