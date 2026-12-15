// Run the original CellProfiler area-occupied pipeline in the WASM executor.
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';

const pkg = resolve(process.argv[2] ?? 'crates/cp_anywhere_wasm/pkg');
const wasm = await import(pathToFileURL(`${pkg}/cp_anywhere.js`));
await wasm.default({ module_or_path: await readFile(`${pkg}/cp_anywhere_bg.wasm`) });
const fixture = new URL('../../fixtures/cppipe/area_occupied_volume/', import.meta.url);
let checked = 0;
for (const suffix of ['', '_calibrated']) {
  const pipeline = await readFile(new URL(`area${suffix}.cppipe`, fixture), 'utf8');
  const cases = JSON.parse(await readFile(new URL(`oracle${suffix}.json`, fixture), 'utf8'));
  const tolerance = suffix ? 1e-10 : 1e-7;
  for (const c of cases) {
    const descriptors = JSON.stringify([
      { name: 'Binary', shape: c.shape, dtype: 'bool' },
      { name: 'Cells', shape: c.shape, dtype: 'uint32', role: 'objects' },
    ]);
    const pixels = Float64Array.from([...c.labels.map((v) => Number(v !== 0)), ...c.labels]);
    const columns = JSON.parse(wasm.run_cppipe(pipeline, descriptors, pixels)).measurements.features.Image;
    assert.deepEqual(Object.keys(columns).sort(), Object.keys(c.features).sort());
    for (const [name, expected] of Object.entries(c.features)) {
      assert.ok(Number.isFinite(columns[name]), `${c.name} ${name} must be finite`);
      assert.ok(Math.abs(columns[name] - expected) <= tolerance * (1 + Math.abs(expected)),
        `${c.name}${suffix} ${name}: ${columns[name]} != ${expected}`);
    }
    checked += 1;
  }
}
console.log(`WASM MeasureImageAreaOccupied matches ${checked} CellProfiler volume cases.`);
