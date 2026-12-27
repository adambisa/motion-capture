// @ts-check
// The page: feeds pictures to the network and draws what comes back.
import { drawHands, drawn } from './drawn.js';
import { GAP } from './layers.js';
import { HandTracker } from './tracker.js';

/** @typedef {import('./worker.js').Found} Found */
/** @typedef {import('./layers.js').Mosaic} Mosaic */

/** What each layer is, in order. `size` is how big its sheet is drawn: finer maps, bigger sheet. */
const STAGES = [
  { name: 'input', short: 'Picture', size: 1, title: 'The picture', text: 'What goes in: the camera frame, shrunk so its long side is 256 pixels.' },
  { name: 'stem', short: 'Edges', size: 0.95, title: 'First layer: 16 maps', text: 'Each map is one small 3 by 3 filter slid over the picture. At this depth they can only react to simple things such as edges and colour.' },
  { name: 's1', short: '1/4', size: 0.85, title: 'Quarter size: 48 maps', text: 'Filters working on the first layer’s output instead of on pixels, so they can combine edges into small patterns.' },
  { name: 's2', short: '1/8', size: 0.7, title: 'Eighth size: 128 maps', text: 'Less detail, more meaning. Each point now draws on a patch of the picture around it.' },
  { name: 's3', short: '1/16', size: 0.56, title: 'Sixteenth size: 256 maps', text: 'Coarser again. Look for maps that light up only where a hand is.' },
  { name: 's4', short: '1/32', size: 0.44, title: 'The bottom: 384 maps', text: 'The picture is only 8 cells wide here. The network knows most about what is there and least about exactly where.' },
  { name: 'up16', short: '1/16', size: 0.56, title: 'Climbing back: 32 maps', text: 'What it knows is scaled up and added to the finer layer from the way down, to recover position.' },
  { name: 'up8', short: '1/8', size: 0.7, title: 'Sharper: 32 maps', text: 'The same step again, at twice the detail.' },
  { name: 'up4', short: '1/4', size: 0.85, title: 'Last layer: 32 maps', text: 'Everything needed for the answer, at quarter size.' },
  { name: 'heat', short: 'Answer', size: 0.85, title: 'The answer: hand centres', text: 'How sure the network is that a hand is centred at each spot. Every bright peak becomes a box, and the tracker gives it an ID.' },
];
const COLOURS = ['#ff4a1c', '#6fb1ff', '#ffd23f', '#5ed6a0'];

/**
 * @template {HTMLElement} T
 * @param {string} id @param {new () => T} type @returns {T}
 */
function el(id, type) {
  const node = document.getElementById(id);
  if (!(node instanceof type)) throw new Error(`#${id} missing`);
  return node;
}

/** @param {HTMLCanvasElement} canvas @param {CanvasRenderingContext2DSettings} [settings] */
function context(canvas, settings) {
  const ctx = canvas.getContext('2d', settings);
  if (!ctx) throw new Error('2D canvas is not available');
  return ctx;
}

const ui = {
  camera: el('camera', HTMLButtonElement),
  message: el('message', HTMLSpanElement),
  view: el('view', HTMLCanvasElement),
  caption: el('caption', HTMLParagraphElement),
  maps: el('maps', HTMLDivElement),
  mosaic: el('mosaic', HTMLCanvasElement),
  marker: el('marker', HTMLSpanElement),
  name: el('layer-name', HTMLHeadingElement),
  text: el('layer-text', HTMLParagraphElement),
  stack: el('stack', HTMLElement),
};
const viewCtx = context(ui.view);
const mosaicCtx = context(ui.mosaic);
const crop = document.createElement('canvas');
const cropCtx = context(crop, { willReadFrequently: true });

const video = document.createElement('video');
video.playsInline = true;
video.muted = true;

const tracker = new HandTracker();
/** @type {MediaStream | null} */
let stream = null;
/** @type {Found | null} */
let found = null;
let workerBusy = false;
let workerBroken = false;
let selected = 's1';
/** A map pinned over the camera, by its number in the selected layer. @type {number | null} */
let pinned = null;
let lastTick = 0;
let answers = 0; // per second, smoothed
let answeredAt = 0;

// ---- the network -----------------------------------------------------------

const worker = new Worker(new URL('./worker.js', import.meta.url), { type: 'module' });
worker.onerror = (event) => {
  console.error(event);
  workerBroken = true;
  ui.message.textContent = 'The network could not load. Reload the page to try again.';
};
worker.onmessage = (/** @type {MessageEvent<Found>} */ { data }) => {
  const now = performance.now() / 1000;
  if (!found) say();
  else answers += (1 / (now - answeredAt) - answers) * 0.1;
  answeredAt = now;
  found = data;
  workerBusy = false;
  const aspect = ui.view.width / ui.view.height;
  tracker.update(data.hands.map((h) => ({
    x: (1 - h.cx) * aspect, y: h.cy, w: h.w * aspect, h: h.h, score: h.score, // mirrored, like a mirror
  })), now);
  drawLayers(data.layers);
};

/** The picture being looked at now, and its size. */
function source() {
  return stream && video.videoWidth
    ? { image: video, width: video.videoWidth, height: video.videoHeight }
    : { image: drawn, width: drawn.width, height: drawn.height };
}

/** Send the current picture to the worker, letterboxed top-left on grey as in training. */
function ask() {
  if (workerBusy || workerBroken) return;
  const { image, width: w, height: h } = source();
  const [width, height] = h > w ? [192, 256] : [256, 192];
  const ratio = Math.min(width / w, height / h);
  const usedW = Math.round(w * ratio);
  const usedH = Math.round(h * ratio);
  if (crop.width !== width || crop.height !== height) {
    crop.width = width;
    crop.height = height;
  }
  cropCtx.fillStyle = 'rgb(114 114 114)';
  cropCtx.fillRect(0, 0, width, height);
  cropCtx.imageSmoothingQuality = 'high';
  cropCtx.drawImage(image, 0, 0, usedW, usedH);
  const pixels = cropCtx.getImageData(0, 0, width, height).data.buffer;
  workerBusy = true;
  worker.postMessage({ pixels, width, height, usedW, usedH }, [pixels]);
}

// ---- camera ----------------------------------------------------------------

async function startCamera() {
  ui.camera.disabled = true;
  ui.message.textContent = 'Waiting for the camera…';
  try {
    const camera = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 960 }, facingMode: 'user' },
      audio: false,
    });
    video.srcObject = camera;
    await video.play();
    camera.getVideoTracks()[0].addEventListener('ended', () => stopCamera('The camera was disconnected.'));
    stream = camera;
  } catch (error) {
    console.error(error);
    stopCamera('No camera, or permission was denied. Allow camera access and try again.');
    return;
  }
  tracker.reset();
  ui.camera.disabled = false;
  ui.camera.textContent = 'Stop camera';
  say();
}

/** @param {string} [note] */
function stopCamera(note) {
  stream?.getTracks().forEach((t) => t.stop());
  stream = null;
  video.srcObject = null;
  tracker.reset();
  ui.camera.disabled = false;
  ui.camera.textContent = 'Use my camera';
  say(note);
}

/** @param {string} [note] */
function say(note) {
  ui.message.textContent = note ?? (stream ? 'Hold up a hand.' : 'Drawn hands. Real network.');
}

// ---- the camera picture ----------------------------------------------------

/** @param {number} ms */
function tick(ms) {
  requestAnimationFrame(tick);
  const now = performance.now() / 1000;
  const dt = Math.min((ms - lastTick) / 1000, 0.05);
  lastTick = ms;
  if (!stream) drawHands(ms / 1000);
  ask();
  tracker.advance(dt, now);
  drawView(now);
}

/** @param {number} now */
function drawView(now) {
  const { image, width, height } = source();
  if (ui.view.width !== width || ui.view.height !== height) {
    ui.view.width = width;
    ui.view.height = height;
    ui.view.style.setProperty('--ratio', String(width / height));
  }
  viewCtx.save();
  viewCtx.scale(-1, 1);
  viewCtx.drawImage(image, -width, 0, width, height);
  viewCtx.restore();
  if (pinned !== null) drawPinned(width, height);

  const px = width / Math.max(1, ui.view.clientWidth); // canvas pixels per screen pixel
  viewCtx.font = `700 ${13 * px}px 'Sometype Mono', monospace`;
  viewCtx.textBaseline = 'middle';
  viewCtx.lineJoin = 'round';
  for (const t of tracker.shown) {
    const guessing = now - t.seenAt > 0.12; // missed lately: this box is the tracker's prediction
    viewCtx.strokeStyle = viewCtx.fillStyle = COLOURS[(t.id - 1) % COLOURS.length];
    viewCtx.lineWidth = 2 * px;
    viewCtx.beginPath();
    for (const [x, y] of t.trail) viewCtx.lineTo(x * height, y * height);
    viewCtx.stroke();
    const left = (t.x - t.w / 2) * height;
    const top = (t.y - t.h / 2) * height;
    viewCtx.setLineDash(guessing ? [6 * px, 5 * px] : []);
    viewCtx.strokeRect(left, top, t.w * height, t.h * height);
    viewCtx.setLineDash([]);
    const label = `Hand ${t.id}  ${guessing ? 'predicted' : `${Math.round(t.score * 100)}%`}`;
    const tall = 22 * px;
    const labelY = Math.max(0, top - tall);
    viewCtx.fillRect(left - px, labelY, viewCtx.measureText(label).width + 14 * px, tall);
    viewCtx.fillStyle = '#0d0d0d';
    viewCtx.fillText(label, left + 6 * px, labelY + tall / 2);
  }
  if (found) {
    const n = tracker.shown.length;
    ui.caption.textContent =
      `${n} hand${n === 1 ? '' : 's'} tracked. ${found.ms.toFixed(0)} ms per frame, ${Math.round(answers)} frames a second.`;
  }
}

/** Lay one map over the picture, to show what that filter reacts to. @param {number} width @param {number} height */
function drawPinned(width, height) {
  const m = found?.layers.find((l) => l.name === selected);
  if (!m || pinned === null) return;
  const x = (pinned % m.side) * (m.mapW + GAP);
  const y = Math.floor(pinned / m.side) * (m.mapH + GAP);
  viewCtx.fillStyle = 'rgb(13 13 13 / 0.55)';
  viewCtx.fillRect(0, 0, width, height);
  viewCtx.globalCompositeOperation = 'screen';
  viewCtx.drawImage(ui.mosaic, x, y, m.mapW, m.mapH, 0, 0, width, height);
  viewCtx.globalCompositeOperation = 'source-over';
}

// ---- the layers ------------------------------------------------------------

/** @type {Map<string, CanvasRenderingContext2D>} */
const sheets = new Map();
for (const stage of STAGES) {
  const button = document.createElement('button');
  button.type = 'button';
  button.dataset.name = stage.name;
  button.setAttribute('aria-label', stage.title);
  button.style.setProperty('--size', String(stage.size));
  const canvas = document.createElement('canvas');
  const label = document.createElement('span');
  label.textContent = stage.short;
  button.append(canvas, label);
  button.addEventListener('click', () => select(stage.name));
  ui.stack.append(button);
  sheets.set(stage.name, context(canvas));
}

/** @param {string} name */
function select(name) {
  selected = name;
  pin(null);
  const stage = STAGES.find((s) => s.name === name);
  if (!stage) throw new Error(`no layer called ${name}`);
  ui.name.textContent = stage.title;
  ui.text.textContent = stage.text;
  for (const button of ui.stack.querySelectorAll('button')) {
    button.setAttribute('aria-current', String(button.dataset.name === name));
  }
  if (found) drawLayers(found.layers);
}

/** @param {CanvasRenderingContext2D} ctx @param {CanvasImageSource} image @param {number} width @param {number} height */
function copy(ctx, image, width, height) {
  if (ctx.canvas.width !== width || ctx.canvas.height !== height) {
    ctx.canvas.width = width;
    ctx.canvas.height = height;
  }
  ctx.drawImage(image, 0, 0, width, height);
}

/** @param {Mosaic[]} layers */
function drawLayers(layers) {
  for (const layer of layers) {
    const ctx = sheets.get(layer.name);
    if (!ctx) throw new Error(`no sheet for ${layer.name}`);
    if (ctx.canvas.width !== layer.width || ctx.canvas.height !== layer.height) {
      ctx.canvas.width = layer.width;
      ctx.canvas.height = layer.height;
    }
    ctx.putImageData(new ImageData(/** @type {Uint8ClampedArray<ArrayBuffer>} */ (layer.pixels), layer.width, layer.height), 0, 0);
  }
  const picture = sheets.get('input');
  if (picture) {
    const { image, width, height } = source();
    const scale = 256 / Math.max(width, height);
    const w = Math.round(width * scale);
    copyMirrored(picture, image, w, Math.round(height * scale));
  }
  const chosen = sheets.get(selected);
  if (!chosen) return;
  copy(mosaicCtx, chosen.canvas, chosen.canvas.width, chosen.canvas.height);
  ui.maps.style.setProperty('--ratio', String(chosen.canvas.width / chosen.canvas.height));
}

/** @param {CanvasRenderingContext2D} ctx @param {CanvasImageSource} image @param {number} width @param {number} height */
function copyMirrored(ctx, image, width, height) {
  if (ctx.canvas.width !== width || ctx.canvas.height !== height) {
    ctx.canvas.width = width; // also resets the transform
    ctx.canvas.height = height;
  }
  ctx.setTransform(-1, 0, 0, 1, width, 0);
  ctx.drawImage(image, 0, 0, width, height);
}

/** @param {number | null} index */
function pin(index) {
  pinned = index;
  const m = found?.layers.find((l) => l.name === selected);
  ui.marker.hidden = index === null || !m;
  if (index === null || !m) return;
  ui.marker.style.left = `${(((index % m.side) * (m.mapW + GAP)) / m.width) * 100}%`;
  ui.marker.style.top = `${((Math.floor(index / m.side) * (m.mapH + GAP)) / m.height) * 100}%`;
  ui.marker.style.width = `${(m.mapW / m.width) * 100}%`;
  ui.marker.style.height = `${(m.mapH / m.height) * 100}%`;
}

/** @param {PointerEvent} event */
function pinUnder(event) {
  const m = found?.layers.find((l) => l.name === selected);
  if (!m) return;
  const box = ui.mosaic.getBoundingClientRect();
  const col = Math.floor(((event.clientX - box.left) / box.width) * m.side);
  const row = Math.floor(((event.clientY - box.top) / box.height) * Math.ceil(m.count / m.side));
  const index = row * m.side + col;
  pin(col >= 0 && col < m.side && row >= 0 && index < m.count ? index : null);
}

// ---- wiring ----------------------------------------------------------------

ui.camera.addEventListener('click', () => (stream ? stopCamera() : void startCamera()));
ui.maps.addEventListener('pointermove', pinUnder);
ui.maps.addEventListener('pointerdown', pinUnder);
ui.maps.addEventListener('pointerleave', (event) => {
  if (event.pointerType === 'mouse') pin(null); // a tapped map stays until the next tap
});
select(selected);
requestAnimationFrame(tick);
