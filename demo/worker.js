// @ts-check
// Runs HandNet off the main thread, so a slow frame never freezes the page.
import { decode, toInput } from './handnet.js';
import { Exposure, mosaic } from './layers.js';

/** @typedef {{ pixels: ArrayBuffer, width: number, height: number, usedW: number, usedH: number }} Frame */
/** @typedef {{ hands: import('./handnet.js').Hand[], layers: import('./layers.js').Mosaic[], ms: number }} Found */

const LAYERS = ['stem', 's1', 's2', 's3', 's4', 'up16', 'up8', 'up4'];

const vendor = new URL('./vendor/', import.meta.url).href;
const models = new URL('./model/', import.meta.url).href;
/** @type {Promise<typeof import('onnxruntime-web')>} */
const engine = import(`${vendor}ort.wasm.min.mjs`).then((ort) => {
  ort.env.wasm.wasmPaths = vendor;
  ort.env.wasm.numThreads = 1; // more threads need special headers on the whole site
  return ort;
});

/** One network per orientation, loaded when first needed. @type {Map<string, Promise<import('onnxruntime-web').InferenceSession>>} */
const sessions = new Map();

/** @param {boolean} portrait */
async function sessionFor(portrait) {
  const ort = await engine;
  const name = portrait ? 'hand_portrait.onnx' : 'hand.onnx';
  let session = sessions.get(name);
  if (!session) {
    session = ort.InferenceSession.create(models + name, { executionProviders: ['wasm'] });
    sessions.set(name, session);
  }
  return session;
}

const exposure = new Exposure();

// Listen straight away and await the engine inside: a message that arrives before
// there is a listener is lost.
addEventListener('message', async (/** @type {MessageEvent<Frame>} */ { data: frame }) => {
  const { width, height, usedW, usedH } = frame;
  const ort = await engine;
  const session = await sessionFor(height > width);
  const input = toInput(new Uint8ClampedArray(frame.pixels), width * height);
  const began = performance.now();
  const output = await session.run({ image: new ort.Tensor('float32', input, [1, 3, height, width]) });
  const ms = performance.now() - began;

  const raw = /** @type {Float32Array} */ (output.out.data);
  const { hands, heat } = decode(raw, width / 4, height / 4, usedW, usedH);
  /** @param {number} count @param {number} rows @param {number} cols */
  const shapeOf = (count, rows, cols) => {
    const stride = width / cols;
    return { count, cols, rows, mapW: Math.ceil(usedW / stride), mapH: Math.ceil(usedH / stride) };
  };
  const layers = LAYERS.map((name) => {
    const [, count, rows, cols] = output[name].dims;
    const data = /** @type {Float32Array} */ (output[name].data);
    const shape = shapeOf(count, rows, cols);
    return mosaic(name, data, shape, exposure.update(name, data, shape));
  });
  // The answer is a probability already, so it keeps its true brightness.
  layers.push(mosaic('heat', heat, shapeOf(1, height / 4, width / 4),
    { base: new Float32Array([0]), peak: new Float32Array([1]) }));
  /** @type {Found} */
  const found = { hands, layers, ms };
  postMessage(found, { transfer: layers.map((l) => l.pixels.buffer) });
});

// A rejected load inside the listener is a promise nobody awaits: turn it into a real
// worker error so the page can say what broke.
addEventListener('unhandledrejection', (event) => {
  setTimeout(() => {
    throw event.reason;
  });
});
