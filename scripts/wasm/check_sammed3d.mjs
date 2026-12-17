// Hold the compiled WASM SAM-Med3D embedder to the pinned oracle fixture:
// the same volumes the native Rust kernel already parities produce the same
// prompt-conditioned token embeddings and IoU logits through the browser
// entry, so wasm, Python and the oracle give one answer within the
// fixture's cross-engine gate.
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';

const artifacts = resolve(process.argv[2] ?? 'crates/cp_anywhere_wasm/pkg');
const wasm = await import(pathToFileURL(`${artifacts}/cp_anywhere.js`));
await wasm.default({ module_or_path: await readFile(`${artifacts}/cp_anywhere_bg.wasm`) });
if (typeof wasm.measureSamMed3D !== 'function') {
  throw new Error('the wasm package was not built with the sammed3d-model feature');
}
const fixturePath = resolve(
  process.env.SAMMED3D_FIXTURE
    ?? new URL('../../crates/cp_anywhere/tests/sammed3d_fixtures/sammed3d_oracle.json',
      import.meta.url).pathname);
const fixture = JSON.parse(await readFile(fixturePath, 'utf8'));
const graph = new Uint8Array(
  Buffer.from(await readFile(resolve(process.argv[3] ?? process.env.SAMMED3D_ONNX
    ?? 'sam-med3d-turbo.onnx'))));
const { absolute_tolerance: gateAbs, relative_tolerance: gateRel } =
  fixture.settings.onnx_vs_torch;
const seed = fixture.settings.noise.seed;

const bytesOf = (b64) => new Uint8Array(Buffer.from(b64, 'base64'));
const f32Of = (b64) => {
  const bytes = bytesOf(b64);
  return new Float32Array(
    bytes.buffer.slice(bytes.byteOffset,
      bytes.byteOffset + bytes.byteLength));
};
let checked = 0;
for (const c of fixture.cases) {
  const [planes, rows, cols] = c.volume_shape;
  const volumeBytes = bytesOf(c.volume_base64);
  const volumeU16 = new Uint16Array(
    volumeBytes.buffer.slice(volumeBytes.byteOffset,
      volumeBytes.byteOffset + volumeBytes.byteLength));
  const volumes = new Float64Array(volumeU16.length);
  volumeU16.forEach((value, i) => { volumes[i] = value; });
  const labelBytes = bytesOf(c.labels_base64);
  const labels = new Uint32Array(
    labelBytes.buffer.slice(labelBytes.byteOffset,
      labelBytes.byteOffset + labelBytes.byteLength));
  const payload = JSON.parse(wasm.measureSamMed3D(
    [planes, rows, cols],
    ['DAPI'],
    volumes,
    ['Nuclei'],
    labels,
    graph,
    c.crop_size,
    seed,
    'wasm-parity',
  ));
  assert.equal(payload.image_id, 'wasm-parity', `${c.name}: image_id`);
  const ids = payload.object_ids.Nuclei;
  for (const objectRecord of c.objects) {
    const objectIndex = ids.findIndex((id) => id === objectRecord.object_id);
    assert.ok(objectIndex >= 0, `${c.name}: object ${objectRecord.object_id}`);
    const tokenValues = fixture.settings.token_count * fixture.settings.token_embedding_dim;
    const expectedTokens = f32Of(objectRecord.token_embeddings_base64);
    const tokenColumns = Array.from(
      { length: tokenValues },
      (_, position) =>
        payload.features.Nuclei[`SAM3D_Feature${String(position).padStart(4, '0')}_DAPI`],
    );
    const gotTokens = tokenColumns.map((column) => column[objectIndex]);
    for (let position = 0; position < tokenValues; position += 1) {
      const got = gotTokens[position];
      const want = expectedTokens[position];
      assert.ok(
        Math.abs(got - want) <= gateAbs + gateRel * Math.abs(want),
        `${c.name}[${position}]: got ${got}, want ${want}`);
    }
    const expectedIou = f32Of(objectRecord.iou_logits_base64);
    for (let offset = 0; offset < expectedIou.length; offset += 1) {
      const column =
        payload.features.Nuclei[`SAM3D_IoULogit${offset}_DAPI`];
      const got = column[objectIndex];
      const want = expectedIou[offset];
      assert.ok(
        Math.abs(got - want) <= gateAbs + gateRel * Math.abs(want),
        `${c.name} iou[${offset}]: got ${got}, want ${want}`);
    }
  }
  checked += 1;
}
console.log(`WASM SAM-Med3D matches the pinned oracle fixture (${checked} cases).`);
