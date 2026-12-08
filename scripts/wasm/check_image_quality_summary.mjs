// Compare the compiled WASM experiment summary with pinned CellProfiler post_run.
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';

const artifacts = resolve(process.argv[2] ?? 'crates/cp_anywhere_wasm/pkg');
const wasm = await import(pathToFileURL(`${artifacts}/cp_anywhere.js`));
await wasm.default({ module_or_path: await readFile(`${artifacts}/cp_anywhere_bg.wasm`) });
const fixture = (name) => new URL(`../../fixtures/cppipe/image_quality/${name}`, import.meta.url);
const { cases } = JSON.parse(await readFile(fixture('quality_summary.json'), 'utf8'));
const nonfinite = { NaN, '+Infinity': Infinity, '-Infinity': -Infinity };
const decode = (x) => typeof x === 'number' ? x : nonfinite[x.nonfinite];
const summarize = (names, lengths, values) => JSON.parse(wasm.summarizeImageQualityThresholds(
  names, Uint32Array.from(lengths), Float64Array.from(values),
));

function compare(columns, experiment, label, rtol = 0, atol = 1e-14) {
  const series = Object.values(columns);
  const actual = summarize(Object.keys(columns), series.map((x) => x.length), series.flat().map(decode));
  assert.deepEqual(Object.keys(actual).sort(), Object.keys(experiment).sort(), label);
  for (const [key, expected] of Object.entries(experiment)) {
    if (typeof expected === 'number') {
      assert.equal(typeof actual[key], 'number', `${label}/${key}`);
      assert.ok(Math.abs(actual[key] - expected) <= atol + rtol * Math.abs(expected),
        `${label}/${key}: ${actual[key]} != ${expected}`);
    } else {
      assert.deepEqual(actual[key], expected, `${label}/${key}`);
    }
  }
}

for (const [label, { columns, experiment }] of Object.entries(cases)) {
  compare(columns, experiment, label);
}

// Sample the actual per-image columns emitted by the imported pipeline, then
// aggregate them through the same public WASM boundary used above.
const shape = [40, 44];
const descriptors = ['DNA', 'Actin'].map((name) => ({ name, shape, dtype: 'float32' }));
const pixels = [];
for (const { name } of descriptors) {
  const npy = await readFile(fixture(`quality_thresholds.${name}.npy`));
  assert.equal(npy[6], 1); // These fixtures use little-endian float32 NPY v1.
  const data = 10 + npy.readUInt16LE(8);
  assert.equal(npy.length - data, 4 * shape[0] * shape[1]);
  for (let offset = data; offset < npy.length; offset += 4) pixels.push(npy.readFloatLE(offset));
}
const pipeline = await readFile(fixture('quality_thresholds_all.cppipe'), 'utf8');
const measured = {};
for (const factor of [0.5, 0.25, 1, 0.75]) {
  const field = JSON.parse(wasm.run_cppipe(pipeline, JSON.stringify(descriptors),
    Float64Array.from(pixels, (v) => Math.fround(v * Math.fround(factor)))));
  for (const [key, value] of Object.entries(field.measurements.features.Image)) {
    if (key.startsWith('ImageQuality_Threshold')) (measured[key] ??= []).push(value);
  }
}
compare(measured, cases.real_images.experiment, 'cppipe', 1e-9, 1e-10);

const col = 'ImageQuality_ThresholdKapur_DNA';
assert.deepEqual(summarize([], [], []), {});
assert.deepEqual(Object.values(summarize([col], [0], [])), Array(3).fill({ nonfinite: 'NaN' }));
assert.throws(() => summarize([col, col], [1, 1], [0.1, 0.2]), /duplicate threshold column/);
assert.throws(() => summarize([col], [], [0.1]), /one length per threshold column/);
assert.throws(() => summarize([col], [2], [0.1]), /lengths do not match/);
assert.throws(() => summarize([col], [0], [0.1]), /lengths do not match/);
assert.throws(() => summarize(['ImageQuality_TotalIntensity_DNA'], [1], [0.1]), /not a per-image/);
console.log('CellProfiler post_run experiment threshold summaries match WASM.');
