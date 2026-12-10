// Compare the compiled WASM whole-cell checks and comparison with the shared fixture.
// Expected values come from the NumPy specification; the end-to-end case comes from
// the native core, so this holds WASM to the same numbers as Rust and Python.
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';

const artifacts = resolve(process.argv[2] ?? 'crates/cp_anywhere_wasm/pkg');
const wasm = await import(pathToFileURL(`${artifacts}/cp_anywhere.js`));
await wasm.default({ module_or_path: await readFile(`${artifacts}/cp_anywhere_bg.wasm`) });
const fixture = JSON.parse(await readFile(
  new URL('../../fixtures/cell_compare/cell_compare.json', import.meta.url), 'utf8'));

const RTOL = 1e-9;
const ATOL = 1e-12;
function same(actual, expected, path) {
  if (Array.isArray(expected)) {
    assert.ok(Array.isArray(actual), `${path}: not an array`);
    assert.equal(actual.length, expected.length, `${path}: length`);
    expected.forEach((item, i) => same(actual[i], item, `${path}[${i}]`));
  } else if (expected !== null && typeof expected === 'object') {
    assert.deepEqual(Object.keys(actual).sort(), Object.keys(expected).sort(), `${path}: keys`);
    for (const [key, value] of Object.entries(expected)) same(actual[key], value, `${path}.${key}`);
  } else if (typeof expected === 'number') {
    assert.equal(typeof actual, 'number', `${path}: not a number`);
    assert.ok(Math.abs(actual - expected) <= ATOL + RTOL * Math.abs(expected),
      `${path}: ${actual} != ${expected}`);
  } else {
    assert.equal(actual, expected, path);
  }
}

for (const c of fixture.field_checks) {
  const actual = JSON.parse(wasm.cellFieldChecks(
    Uint32Array.from(c.cells), Uint32Array.from(c.nuclei), Float64Array.from(c.image),
    c.rows, c.cols, c.reach_px, c.spacing));
  same(actual, c.expected, `field_checks/${c.name}`);
}
for (const c of fixture.reference_matches) {
  const actual = JSON.parse(wasm.cellReferenceMatches(
    Uint32Array.from(c.predicted), Uint32Array.from(c.reference), c.rows, c.cols));
  same(actual, c.expected, `reference_matches/${c.name}`);
}
for (const c of fixture.assemble) {
  same(JSON.parse(wasm.assembleCellComparison(JSON.stringify(c.request))), c.expected,
    `assemble/${c.name}`);
}
same(JSON.parse(wasm.compareCellCandidates(JSON.stringify(fixture.compare.request))),
  fixture.compare.expected, 'compare');
same(JSON.parse(wasm.compareCellCandidates(JSON.stringify(fixture.compare_fixed_nuclei.request))),
  fixture.compare_fixed_nuclei.expected, 'compare_fixed_nuclei');
assert.throws(() => wasm.assembleCellComparison('{}'));
assert.throws(() => wasm.compareCellCandidates('{}'));
console.log('WASM whole-cell checks and comparison match the shared fixture.');
