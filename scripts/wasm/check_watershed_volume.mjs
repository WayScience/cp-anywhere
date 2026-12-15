// Replay labels captured by CellProfiler 4.2.8 with the built WASM module.
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';

const pkg = resolve(process.argv[2] ?? 'crates/cp_anywhere_wasm/pkg');
const wasm = await import(pathToFileURL(`${pkg}/cp_anywhere.js`));
await wasm.default({ module_or_path: await readFile(`${pkg}/cp_anywhere_bg.wasm`) });
const fixture = new URL('../../crates/cp_anywhere/tests/data/watershed_volume.json', import.meta.url);
const cases = JSON.parse(await readFile(fixture, 'utf8'));
const pipeline = await readFile(new URL('watershed_volume.cppipe', fixture), 'utf8');
let pipelineCases = 0;
for (const [i, c] of cases.entries()) {
  if (c.connectivity === 2 && c.compactness === 0.25 && c.watershed_line && c.mask !== null) {
    const descriptors = [['Surface', 'float32'], ['Seeds', 'uint16'], ['Mask', 'bool']]
      .map(([name, dtype]) => ({name, shape: c.shape, dtype}));
    const result = JSON.parse(wasm.run_cppipe(pipeline, JSON.stringify(descriptors),
      Float64Array.from([...c.surface, ...c.markers, ...c.mask])));
    assert.deepEqual(result.watershed.Cells, c.labels);
    assert.deepEqual(result.object_shapes.Cells, c.shape);
    assert.equal(result.measurements.features.Image.Count_Cells, c.count);
    for (const [name, expected] of Object.entries({...c.centers, ...c.features})) {
      const actual = result.measurements.features.Cells[name];
      assert.equal(actual.length, expected.length);
      expected.forEach((value, row) => {
        assert.ok(Math.abs(actual[row] - value) <= 1e-7 + 1e-6 * Math.abs(value),
          `Pipeline case ${i}, ${name}[${row}]: ${actual[row]} != ${value}`);
      });
    }
    pipelineCases += 1;
  }
  const labels = wasm.markerWatershed(
    Float64Array.from(c.surface), Uint32Array.from(c.markers), Uint32Array.from(c.shape),
    c.mask === null ? undefined : Uint8Array.from(c.mask),
    c.connectivity, c.compactness, c.watershed_line,
  );
  assert.deepEqual(labels, Uint32Array.from(c.labels), `CellProfiler 3D oracle case ${i}`);
  const measured = JSON.parse(wasm.measure(
    Uint32Array.from(c.shape), ['Surface'], Float64Array.from(c.surface),
    ['Cells'], labels, undefined, 'volume', ['object_intensity'],
  )).features.Cells;
  assert.deepEqual(Object.keys(measured).sort(), Object.keys(c.features).sort());
  for (const [name, expected] of Object.entries(c.features)) {
    assert.equal(measured[name].length, expected.length);
    for (const [row, value] of expected.entries()) {
      assert.ok(Math.abs(measured[name][row] - value) <= 1e-7 + 1e-6 * Math.abs(value),
        `Case ${i}, ${name}[${row}]: ${measured[name][row]} != ${value}`);
    }
  }
}
assert.equal(pipelineCases, 3);
const distancePipeline = await readFile(new URL('watershed_distance_volume.cppipe', fixture), 'utf8');
const distanceCases = JSON.parse(await readFile(new URL('watershed_distance_volume.json', fixture), 'utf8'));
for (const c of distanceCases) {
  const pixels = Float64Array.from(c.surface);
  const label = `${c.name}, footprint ${c.footprint}, downsample ${c.downsample}`;
  assert.deepEqual(wasm.distanceWatershed(pixels, Uint32Array.from(c.shape), c.footprint, c.downsample, c.dtype === 'float32'),
    Uint32Array.from(c.labels), label);
  const descriptors = [{name: 'Surface', shape: c.shape, dtype: c.dtype}];
  const text = distancePipeline.replace('Footprint:8', `Footprint:${c.footprint}`)
    .replace('Downsample:1', `Downsample:${c.downsample}`);
  const result = JSON.parse(wasm.run_cppipe(text, JSON.stringify(descriptors), pixels));
  assert.deepEqual(result.watershed.Cells, c.pipeline_labels ?? c.labels, label);
  assert.equal(result.measurements.features.Image.Count_Cells, c.pipeline_count ?? c.count, label);
}
console.log(`WASM matched ${distanceCases.length} direct and imported Distance Watershed cases.`);
console.log(`WASM matched ${cases.length} direct Watershed cases and ${pipelineCases} imported pipeline cases.`);

const advanced = JSON.parse(await readFile(new URL('watershed_advanced_volume.json', fixture), 'utf8'));
for (const c of advanced.cases) {
  const {shape, images} = advanced.datasets[c.dataset];
  const descriptors = [
    ['Surface', 'float32'], ['Seeds', 'uint16'], ['Mask', 'bool'],
    ['ReferenceFloat', 'float32'], ['ReferenceUint16', 'uint16'], ['ReferenceBool', 'bool'],
  ]
    .filter(([name]) => Object.hasOwn(images, name))
    .map(([name, dtype]) => ({name, shape, dtype}));
  const pixels = Float64Array.from(descriptors.flatMap(({name}) => images[name]));
  const result = JSON.parse(wasm.run_cppipe(c.pipeline, JSON.stringify(descriptors), pixels));
  assert.deepEqual(result.watershed.Cells, c.labels, c.name);
  assert.deepEqual(result.object_shapes.Cells, shape, c.name);
  assert.equal(result.measurements.features.Image.Count_Cells, c.count, c.name);
}
console.log(`WASM matched ${advanced.cases.length} advanced Watershed pipelines.`);
