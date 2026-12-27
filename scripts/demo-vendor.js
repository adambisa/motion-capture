// Copies ONNX Runtime Web, which runs the network, into demo/vendor (not in Git), so
// the demo/ folder is a complete static site.
import { copyFileSync, mkdirSync } from 'node:fs';

const from = new URL('../node_modules/onnxruntime-web/dist/', import.meta.url);
const to = new URL('../demo/vendor/', import.meta.url);
mkdirSync(to, { recursive: true });
for (const name of ['ort.wasm.min.mjs', 'ort-wasm-simd-threaded.mjs', 'ort-wasm-simd-threaded.wasm']) {
  copyFileSync(new URL(name, from), new URL(name, to));
}
