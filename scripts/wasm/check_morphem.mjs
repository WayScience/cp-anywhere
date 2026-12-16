// Hold the compiled WASM MorphEm embedder to the pinned torch-oracle
// fixture: the same crops the native Rust kernel already parities produce
// the same 384-dim embeddings through the browser entry, so wasm, Python
// and the oracle give one answer within the fixture's cross-engine gate.
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';

const artifacts = resolve(process.argv[2] ?? 'crates/cp_anywhere_wasm/pkg');
const wasm = await import(pathToFileURL(`${artifacts}/cp_anywhere.js`));
await wasm.default({ module_or_path: await readFile(`${artifacts}/cp_anywhere_bg.wasm`) });
if (typeof wasm.measureMorphem !== 'function') {
  throw new Error('the wasm package was not built with the morphem-model feature');
}
const fixture = JSON.parse(await readFile(
  new URL('../../crates/cp_anywhere/tests/morphem_fixtures/morphem_oracle.json',
    import.meta.url), 'utf8'));
const graph = new Uint8Array(
  Buffer.from(await readFile(resolve(process.argv[3] ?? process.env.MORPHEM_ONNX
    ?? 'morphem-vit-s.onnx'))));
const { absolute_tolerance: gateAbs, relative_tolerance: gateRel } =
  fixture.settings.onnx_vs_torch;
const seed = fixture.settings.noise.seed;

const bytesOf = (b64) => new Uint8Array(Buffer.from(b64, 'base64'));
let checked = 0;
for (const c of fixture.cases) {
  const [rows, cols] = c.crop_shape;
  const cropBytes = bytesOf(c.crop_base64);
  const crop = new Uint16Array(
    cropBytes.buffer.slice(cropBytes.byteOffset,
      cropBytes.byteOffset + cropBytes.byteLength));
  const images = new Float64Array(crop.length);
  crop.forEach((value, i) => { images[i] = value; });
  const expectedBytes = bytesOf(c.expected_base64);
  const expected = new Float32Array(
    expectedBytes.buffer.slice(expectedBytes.byteOffset,
      expectedBytes.byteOffset + expectedBytes.byteLength));
  const payload = JSON.parse(wasm.measureMorphem(
    [rows, cols],
    ['DNA'],
    images,
    ['Cells'],
    new Uint32Array(crop.length).fill(1),
    graph,
    rows,
    seed,
    'wasm-parity',
  ));
  assert.equal(payload.image_id, 'wasm-parity', `${c.name}: image_id`);
  assert.deepEqual(payload.object_ids.Cells, [1], `${c.name}: object id`);
  for (let dim = 0; dim < fixture.settings.embedding_dim; dim += 1) {
    const column = payload.features.Cells[
      `MorphEm_Feature${String(dim).padStart(3, '0')}_DNA`
    ];
    const got = column[0];
    const want = expected[dim];
    assert.ok(
      Math.abs(got - want) <= gateAbs + gateRel * Math.abs(want),
      `${c.name}[${dim}]: got ${got}, want ${want}`);
  }
  checked += 1;
}
console.log(`WASM MorphEm matches the pinned oracle fixture (${checked} cases).`);
