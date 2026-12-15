// Hold the compiled WASM object-crop export to the shared fixture.
// Boxes, areas and masks must equal the NumPy specification. The image bytes must
// equal the bytes the native core wrote, so Rust, Python and WASM give one answer.
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { readFile } from 'node:fs/promises';
import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import { inflateSync } from 'node:zlib';

const artifacts = resolve(process.argv[2] ?? 'crates/cp_anywhere_wasm/pkg');
const wasm = await import(pathToFileURL(`${artifacts}/cp_anywhere.js`));
await wasm.default({ module_or_path: await readFile(`${artifacts}/cp_anywhere_bg.wasm`) });
const fixture = JSON.parse(await readFile(
  new URL('../../fixtures/object_export/object_export.json', import.meta.url), 'utf8'));

const sha256 = (bytes) => createHash('sha256').update(bytes).digest('hex');
const bytesOf = (b64) => new Uint8Array(Buffer.from(b64, 'base64'));
const labelsOf = (b64) => {
  const raw = bytesOf(b64);
  return new Uint32Array(raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength));
};

let rows = 0;
for (const c of fixture.cases) {
  const table = wasm.exportObjectCrops(JSON.stringify(c.request), bytesOf(c.pixels_b64), labelsOf(c.labels_b64));
  const summary = JSON.parse(table.summaryJson);
  assert.equal(summary.image_id, c.request.image_id, `${c.name}: image_id`);
  assert.equal(summary.image_column, c.image_column, `${c.name}: image column`);
  assert.equal(summary.channels, c.channels, `${c.name}: channels`);
  assert.equal(table.rowCount, c.rows.length, `${c.name}: row count`);
  assert.equal(summary.rows.length, c.rows.length, `${c.name}: summary rows`);
  c.rows.forEach((want, i) => {
    const got = summary.rows[i];
    for (const key of ['scope', 'object_id', 'row_min', 'row_max', 'col_min', 'col_max', 'area_pixels']) {
      assert.equal(got[key], want[key], `${c.name}[${i}].${key}`);
    }
    const mask = table.maskBlob(i);
    assert.equal(Buffer.from(inflateSync(mask)).toString('hex'), want.mask_packed_hex, `${c.name}[${i}]: mask`);
    assert.equal(sha256(mask), want.mask_sha256, `${c.name}[${i}]: mask bytes`);
    const image = table.imageBlob(i);
    assert.equal(image.length, want.image_bytes, `${c.name}[${i}]: image length`);
    assert.equal(sha256(image), want.image_sha256, `${c.name}[${i}]: image bytes`);
    rows += 1;
  });
  assert.throws(() => table.imageBlob(c.rows.length), /out of range/);
  table.free();
}
for (const c of fixture.refusals) {
  assert.throws(
    () => wasm.exportObjectCrops(JSON.stringify(c.request), bytesOf(c.pixels_b64), labelsOf(c.labels_b64)),
    (error) => String(error).includes(c.error_contains),
    c.name);
}
assert.throws(() => wasm.exportObjectCrops('{}', new Uint8Array(0), new Uint32Array(0)));
console.log(`WASM object crops match the shared fixture (${rows} rows, ${fixture.refusals.length} refusals).`);
