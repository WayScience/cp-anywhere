// Check the WebAssembly model registry against Python and Rust: the same
// manifests are refused with the same codes, and segmentation reproduces real
// Cellpose masks. Model files are read as bytes by this script and handed over,
// the way a browser hands over files the user picked; nothing is fetched.
//
// Set CELLPOSE_BYOM_DIR to an exported model folder (model.json + model.onnx,
// see scripts/cellpose/export_model.py) to also run a model the build never
// saw. CELLPOSE_REQUIRE_BYOM=1 makes a missing folder a failure.
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import * as wasm from '../../crates/cp_anywhere_wasm/pkg/cp_anywhere.js';
import { matchesOracle, npy } from './support/npy.mjs';

const here = (path) => fileURLToPath(new URL(path, import.meta.url));
const root = here('../../');
const fixtures = join(root, 'crates/cp_anywhere/tests');
await wasm.default({
  module_or_path: await readFile(here('../../crates/cp_anywhere_wasm/pkg/cp_anywhere_bg.wasm')),
});

const code = (error) => {
  const match = /^\[([a-z_]+)\] /.exec(String(error));
  assert.ok(match, `error does not start with a [code]: ${error}`);
  return match[1];
};
const refusedWith = (expected, call, label) => {
  try {
    call();
  } catch (error) {
    assert.equal(code(error), expected, `${label}: ${error}`);
    return;
  }
  assert.fail(`${label}: expected [${expected}]`);
};
const manifestWith = (base, edit) => JSON.stringify(edit(structuredClone(JSON.parse(base))));

const network = new Uint8Array(await readFile(join(root, 'src/cp_anywhere/data/cellpose/nucleitorch_0.onnx')));
const shared = JSON.parse(await readFile(join(fixtures, 'fixtures/models/registry_cases.json')));
const baseManifest = manifestWith(shared.register[0].manifest, (m) => ({ ...m, id: 'testlab/nuclei-copy' }));

// ------------------------------------------------------------ the built-in
const registry = new wasm.ModelRegistry(0, 0, 0);
const builtin = JSON.parse(registry.registerBuiltinNuclei(network));
assert.equal(builtin.id, 'nuclei');
assert.equal(builtin.digest, 'a4b93f89f74f2c2898132214ccfe9037fed8d5cfb37efa3b4040f86fbd61fae0');
assert.equal(builtin.identity, `nuclei@sha256:${builtin.digest}`);
assert.equal(builtin.capability.runtime, 'wasm32');
assert.equal(builtin.capability.status, 'supported');
assert.equal(builtin.capability.scientific_quality, 'not_assessed');
const changed = network.slice();
changed[1000] ^= 1;
refusedWith('digest_mismatch', () => new wasm.ModelRegistry(0, 0, 0).registerBuiltinNuclei(changed), 'changed built-in');

// ------------------------------------------- a user copy of the same network
registry.stageArtifact('network', network);
const copy = JSON.parse(registry.register(baseManifest));
assert.equal(copy.id, 'testlab/nuclei-copy');
assert.equal(copy.digest, builtin.digest);
assert.deepEqual(JSON.parse(registry.modelsJson()).map((m) => m.id), ['nuclei', 'testlab/nuclei-copy']);
assert.equal(JSON.parse(registry.getJson('testlab/nuclei-copy', `sha256:${copy.digest}`)).id, copy.id);

// A stale staged file must not leak into the next registration.
registry.stageArtifact('network', network);
refusedWith('reserved_id', () => registry.register(manifestWith(baseManifest, (m) => ({ ...m, id: 'cyto3' }))), 'reserved');
refusedWith('missing_artifact', () => registry.register(baseManifest), 'staged bytes are released after a failure');

// ------------------------------------------------------------- shared cases
const modes = {
  good: [['network', network]],
  none: [],
  extra: [['network', network], ['weights', new Uint8Array([120])]],
  changed: [['network', changed]],
};
for (const test of shared.register) {
  const fresh = new wasm.ModelRegistry(0, 0, 0);
  for (const [name, bytes] of modes[test.artifact]) fresh.stageArtifact(name, bytes);
  refusedWith(test.code, () => fresh.register(test.manifest), test.name);
  assert.equal(fresh.modelsJson(), '[]', test.name);
}
for (const test of shared.segment) {
  const { rows, cols, fill, secondary, length_delta: delta = 0 } = test.image;
  const length = rows * cols + delta;
  const primary = new Float32Array(length).fill(fill === 'nan' ? NaN : 0.25);
  const second = secondary ? new Float32Array(length).fill(0.5) : undefined;
  refusedWith(test.code, () => registry.segment(JSON.stringify(test.settings), primary, second, rows, cols), test.name);
}

// ------------------------------------------------- real Cellpose masks
const run = (id, settings, primary, secondary, rows, cols, digest) => {
  const result = registry.segment(JSON.stringify({ model: id, digest, ...settings }), primary, secondary, rows, cols);
  const out = { labels: result.labels, count: result.objectCount, rows: result.rows, cols: result.cols, effective: JSON.parse(result.effective) };
  result.free();
  return out;
};

const probes = JSON.parse(await readFile(join(fixtures, 'cellpose_fixtures/details.json'))).probes;
for (const [name, probe] of Object.entries(probes)) {
  const image = await npy(join(fixtures, `cellpose_fixtures/probe_${name}_image.npy`));
  const oracle = await npy(join(fixtures, `cellpose_fixtures/probe_${name}_oracle_masks.npy`));
  const [rows, cols] = image.shape;
  for (const id of ['nuclei', 'testlab/nuclei-copy']) {
    const result = run(id, { diameter: probe.diameter }, image.data, undefined, rows, cols);
    assert.ok(result.labels instanceof Uint32Array);
    assert.deepEqual([result.rows, result.cols], [rows, cols]);
    matchesOracle(`${id} ${name}`, result.labels, oracle.data, probe.stages, probe.oracle_labels, {
      rescaled: probe.diameter !== 17,
    });
    assert.equal(result.effective.model_digest, builtin.digest);
    assert.equal(result.effective.diameter, probe.diameter);
  }
}

const twin = await npy(join(fixtures, 'cellpose_fixtures/probe_twin_blobs_image.npy'));
const effective = run('nuclei', { diameter: 34, flow_threshold: null, min_size: 30, niter: 123 }, twin.data, undefined, 64, 64).effective;
assert.deepEqual([effective.diameter, effective.rescale, effective.niter, effective.min_size], [34, 0.5, 123, 30]);
assert.equal(effective.flow_threshold, null);
const kept = run('nuclei', {}, twin.data, undefined, 64, 64).effective;
assert.deepEqual([kept.diameter, kept.niter, kept.channels.secondary], [17, 200, 'zero_filled']);

// Reference check reports agreement with labels the caller trusts.
const twinOracle = await npy(join(fixtures, 'cellpose_fixtures/probe_twin_blobs_oracle_masks.npy'));
const agree = JSON.parse(registry.checkReference(
  JSON.stringify({ model: 'nuclei' }), twin.data, undefined, 64, 64, Uint32Array.from(twinOracle.data),
));
assert.equal(agree.exact, true);
const wrong = Uint32Array.from(twinOracle.data);
wrong.fill(0, 0, 2048);
const disagree = JSON.parse(registry.checkReference(JSON.stringify({ model: 'nuclei' }), twin.data, undefined, 64, 64, wrong));
assert.equal(disagree.exact, false);
assert.ok(disagree.foreground_iou < 1);

// ----------------------------------------- a second plane, as Cellpose feeds it
registry.stageArtifact('network', network);
registry.register(manifestWith(baseManifest, (m) => ({
  ...m, id: 'testlab/nuclei-optional', channels: { count: 2, secondary: 'optional' },
})));
const twoPlane = JSON.parse(await readFile(join(fixtures, 'cellpose_fixtures/two_plane/details.json'))).cases;
for (const [name, test] of Object.entries(twoPlane)) {
  const base = join(fixtures, `cellpose_fixtures/two_plane/case_${name}`);
  const primary = await npy(`${base}_primary.npy`);
  const secondary = await npy(`${base}_secondary.npy`);
  const oracle = await npy(`${base}_oracle_masks.npy`);
  const [rows, cols] = primary.shape;
  const both = run('testlab/nuclei-optional', { diameter: test.diameter }, primary.data, secondary.data, rows, cols);
  matchesOracle(name, both.labels, oracle.data, test.stages, test.oracle_labels);
  assert.equal(both.effective.channels.secondary, 'image');
  const alone = run('testlab/nuclei-optional', { diameter: test.diameter }, primary.data, undefined, rows, cols);
  assert.notDeepEqual([...alone.labels], [...both.labels], `${name}: the second plane must matter`);
}

// ------------------------------------------- a model this build never saw
const folder = process.env.CELLPOSE_BYOM_DIR;
if (folder) {
  const manifest = await readFile(join(folder, 'model.json'), 'utf8');
  const file = JSON.parse(manifest).artifacts.network.file;
  const fresh = new wasm.ModelRegistry(0, 0, 0);
  assert.equal(fresh.modelsJson(), '[]');
  fresh.stageArtifact('network', new Uint8Array(await readFile(join(folder, file))));
  const info = JSON.parse(fresh.register(manifest));
  assert.equal(info.target, 'cells');
  const details = JSON.parse(await readFile(join(fixtures, 'cellpose_fixtures/byom_cyto3/details.json')));
  assert.equal(info.id, details.manifest.id);
  for (const [name, test] of Object.entries(details.cases)) {
    const base = join(fixtures, `cellpose_fixtures/byom_cyto3/case_${name}`);
    const primary = await npy(`${base}_primary.npy`);
    const secondary = test.has_secondary ? await npy(`${base}_secondary.npy`) : undefined;
    const oracle = await npy(`${base}_oracle_masks.npy`);
    const [rows, cols] = primary.shape;
    const result = fresh.segment(
      JSON.stringify({ model: info.id, digest: info.digest, diameter: test.diameter }),
      primary.data, secondary?.data, rows, cols,
    );
    matchesOracle(`byom ${name}`, result.labels, oracle.data, test.stages, test.oracle_labels);
    result.free();
  }
  console.log(`WASM BYOM: ${info.identity} reproduces real Cellpose on ${Object.keys(details.cases).length} cases`);
} else {
  assert.ok(!process.env.CELLPOSE_REQUIRE_BYOM, 'CELLPOSE_REQUIRE_BYOM is set but CELLPOSE_BYOM_DIR is not');
  console.log('WASM BYOM: skipped (set CELLPOSE_BYOM_DIR to an exported model folder)');
}

// ---------------------------------------------------------------- limits
const small = new wasm.ModelRegistry(1, 100, 0);
small.stageArtifact('network', network);
small.register(baseManifest);
small.stageArtifact('network', network);
refusedWith('resource_limit', () => small.register(manifestWith(baseManifest, (m) => ({ ...m, id: 'testlab/other' }))), 'model limit');
refusedWith('resource_limit', () => small.segment(JSON.stringify({ model: 'testlab/nuclei-copy' }), new Float32Array(121), undefined, 11, 11), 'pixel limit');
console.log(`WASM model registry: ${shared.register.length} register cases, ${shared.segment.length} segment cases, ${Object.keys(probes).length} probes, ${Object.keys(twoPlane).length} two-plane cases`);
