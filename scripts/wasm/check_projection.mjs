// Check that the WebAssembly projection gives the same bits as Python and Rust.
// Replays crates/cp_anywhere/tests/fixtures/projection/projection_cases.json,
// whose expected values were written by the shared Rust kernel through Python.
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import * as wasm from '../../crates/cp_anywhere_wasm/pkg/cp_anywhere.js';

const read = (path) => readFile(new URL(path, import.meta.url));
await wasm.default({
  module_or_path: await read('../../crates/cp_anywhere_wasm/pkg/cp_anywhere_bg.wasm'),
});
const cases = JSON.parse(await read(
  '../../crates/cp_anywhere/tests/fixtures/projection/projection_cases.json',
));
const bytes = (array) => Buffer.from(array.buffer, array.byteOffset, array.byteLength);

for (const test of cases) {
  const request = test.request;
  const data = Float64Array.from(test.data, (v) => (v === null ? NaN : v));
  const fit = wasm.projectFeatures(
    data, test.cols, request.method ?? 'umap', request.n_neighbors ?? 15,
    request.min_dist ?? 0.1, request.n_epochs ?? 0, request.seed ?? 0,
  );
  const expected = Float64Array.from(test.coordinates);
  assert.ok(fit.coordinates instanceof Float64Array, test.name);
  assert.equal(Buffer.compare(bytes(fit.coordinates), bytes(expected)), 0, `${test.name}: coordinates`);
  assert.deepEqual([...fit.kept], test.kept, `${test.name}: kept`);
  assert.deepEqual([...fit.ranked], test.ranked, `${test.name}: ranked`);
  assert.equal(fit.epochs ?? null, test.epochs, `${test.name}: epochs`);
  assert.equal(fit.neighbors ?? null, test.neighbors, `${test.name}: neighbors`);
  const same = (got, want) => Buffer.compare(bytes(got), bytes(Float64Array.from(want))) === 0;
  assert.ok(same(fit.explained, test.explained ?? []), `${test.name}: explained`);
  assert.ok(same(fit.curve, test.curve ?? []), `${test.name}: curve`);
  // Ranking an existing layout agrees with the ranking made inside the projection.
  assert.deepEqual([...wasm.rankFeatures(data, test.cols, fit.coordinates)], test.ranked, `${test.name}: rankFeatures`);
  fit.free();
}

const table = Float64Array.from({ length: 24 }, (_, i) => (i * 7) % 11);
const refuses = (call, pattern) => assert.throws(call, pattern);
refuses(() => wasm.projectFeatures(table, 4, 'tsne', 15, 0.1, 0, 0), /method must be/);
refuses(() => wasm.projectFeatures(table, 5, 'umap', 15, 0.1, 0, 0), /do not divide/);
refuses(() => wasm.projectFeatures(table, 4, 'umap', 15.5, 0.1, 0, 0), /nNeighbors/);
refuses(() => wasm.projectFeatures(table, 4, 'umap', 15, 0.1, -1, 0), /nEpochs/);
refuses(() => wasm.projectFeatures(table, 4, 'umap', 15, 0.1, 0, 2 ** 32), /seed/);
refuses(() => wasm.projectFeatures(table, 4, 'umap', 15, 2.0, 0, 0), /min_dist/);
refuses(() => wasm.projectFeatures(table, 0, 'umap', 15, 0.1, 0, 0), /columns/);
refuses(() => wasm.projectFeatures(new Float64Array(8), 4, 'pca', 15, 0.1, 0, 0), /at least 3 objects/);
refuses(() => wasm.projectFeatures(new Float64Array(40).fill(1), 4, 'pca', 15, 0.1, 0, 0), /at least two features/);
refuses(() => wasm.rankFeatures(table, 4, new Float64Array(3)), /coords/);
console.log(`WASM projection bit parity: ${cases.length} cases`);
