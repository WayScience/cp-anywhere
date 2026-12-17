// Check browser-target typed arrays and byte interoperability with Python/Rust.
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { inflateSync } from 'node:zlib';
import * as wasm from '../../crates/cp_anywhere_wasm/pkg/cp_anywhere.js';

const read = (path) => readFile(new URL(path, import.meta.url));
await wasm.default({
  module_or_path: await read('../../crates/cp_anywhere_wasm/pkg/cp_anywhere_bg.wasm'),
});
const cases = JSON.parse(await read(
  '../../crates/cp_anywhere/tests/fixtures/apr/particle_cases.json',
));
for (const test of cases) {
  const bytes = wasm.encodeApr(
    Uint32Array.from(test.shape), Uint16Array.from(test.samples), test.tolerance,
  );
  assert.ok(bytes instanceof Uint8Array);
  assert.equal(Buffer.from(bytes).toString('hex'), test.hex, test.name);
  const input = new Uint8Array(Buffer.from(test.hex, 'hex'));
  assert.deepEqual(JSON.parse(wasm.inspectApr(input)), {
    shape: test.shape,
    tolerance: test.tolerance,
    particle_count: test.particle_count,
  });
  const restored = wasm.decodeApr(input);
  assert.ok(restored instanceof Uint16Array);
  assert.deepEqual([...restored], test.decoded, test.name);
  const labels = wasm.segmentApr(input, test.threshold);
  assert.ok(labels instanceof Uint32Array);
  assert.deepEqual([...labels], test.labels, test.name);
  assert.throws(() => wasm.decodeApr(input.slice(0, -1)), /truncated/);
  assert.throws(() => wasm.segmentApr(input, -1), /threshold/);
  assert.throws(() => wasm.segmentApr(input, 1.25), /threshold/);
  assert.throws(() => wasm.segmentApr(input, 65536), /threshold/);
}
const request = {
  image_id: 'field', rows: 3, cols: 4, format: 'apr', apr_tolerance: 1,
  channels: [{name: 'DNA', dtype: 'uint16'}],
  scopes: [{name: 'Nuclei', ids: [1, 2]}],
};
const pixels = Uint16Array.of(0, 0, 4, 0, 0, 1001, 1002, 0, 0, 1000, 1001, 9000);
const bytes = new Uint8Array(pixels.buffer);
const labels = Uint32Array.of(0, 0, 0, 0, 0, 1, 1, 0, 0, 1, 0, 2);
const crops = wasm.exportObjectCrops(JSON.stringify(request), bytes, labels);
const summary = JSON.parse(crops.summaryJson);
assert.equal(summary.image_column, 'image_apr');
assert.equal(summary.channels, 'DNA');
assert.deepEqual(summary.rows, [
  {scope: 'Nuclei', object_id: 1, row_min: 1, row_max: 2, col_min: 1, col_max: 2, area_pixels: 3},
  {scope: 'Nuclei', object_id: 2, row_min: 2, row_max: 2, col_min: 3, col_max: 3, area_pixels: 1},
]);
assert.deepEqual([...wasm.decodeApr(crops.imageBlob(0))], [1001, 1001, 1001, 1001]);
assert.deepEqual(crops.imageBlob(0), wasm.encodeApr(Uint32Array.of(2, 2), Uint16Array.of(1001, 1002, 1000, 1001), 1));
assert.deepEqual([...wasm.decodeApr(crops.imageBlob(1))], [9000]);
assert.deepEqual([...inflateSync(crops.maskBlob(0))], [7]);
assert.deepEqual([...inflateSync(crops.maskBlob(1))], [1]);
crops.free();
for (const apr_tolerance of [-1, 1.5, 65536]) {
  assert.throws(() => wasm.exportObjectCrops(JSON.stringify({...request, apr_tolerance}), bytes, labels), /invalid request/);
}
assert.throws(() => wasm.exportObjectCrops(JSON.stringify({...request, format: 'jpeg'}), bytes, labels), /apr_tolerance/);
console.log(`CPA-APR parity: ${cases.length} codec cases and 2 object crops`);
