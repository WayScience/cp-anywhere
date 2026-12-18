// Check model registration and segmentation in real Chromium, the way a browser
// user would do it: pick model files with a file input, register them in a Web
// Worker, segment there, and compare with real Cellpose masks. The page makes
// no request for any model, works offline, and keeps the page responsive.
//
// Run after building the web package (scripts/wasm/build_package.py):
//   node examples/browser-vite/check-models.mjs
// Set CELLPOSE_BYOM_DIR to an exported model folder (model.json + model.onnx;
// see scripts/cellpose/export_model.py) to also run a model this build never
// saw. CELLPOSE_REQUIRE_BYOM=1 makes a missing folder a failure. Set CHROME_PATH
// to use an installed Chrome instead of Playwright's Chromium.
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright';
import { matchesOracle, npy } from '../../scripts/wasm/support/npy.mjs';

const at = (path) => fileURLToPath(new URL(path, import.meta.url));
const pkg = at('../../crates/cp_anywhere_wasm/pkg');
const tests = at('../../crates/cp_anywhere/tests');
const network = await readFile(at('../../src/cp_anywhere/data/cellpose/nucleitorch_0.onnx'));
const shared = JSON.parse(await readFile(join(tests, 'fixtures/models/registry_cases.json')));
const probes = JSON.parse(await readFile(join(tests, 'cellpose_fixtures/details.json'))).probes;
const twoPlane = JSON.parse(await readFile(join(tests, 'cellpose_fixtures/two_plane/details.json'))).cases;

const page_html = `<!doctype html><title>Model registry check</title>
<input id="files" type="file" multiple>
<script type="module">
  const worker = new Worker('/worker.js', { type: 'module' });
  const waiting = new Map();
  let next = 0;
  worker.onmessage = ({ data }) => {
    if (data.id === -1) throw new Error('the worker did not start: ' + data.error);
    const [resolve, reject] = waiting.get(data.id);
    waiting.delete(data.id);
    if (data.ok) resolve(data.result); else reject(new Error(data.error));
  };
  worker.onerror = (event) => { for (const [, reject] of waiting.values()) reject(new Error(event.message)); };
  const call = (op, payload, transfer = []) => new Promise((resolve, reject) => {
    const id = next++;
    waiting.set(id, [resolve, reject]);
    worker.postMessage({ id, op, ...payload }, transfer);
  });
  // The files the user picked, read as bytes in the page. Nothing is uploaded.
  const picked = async () => Object.fromEntries(
    await Promise.all([...document.getElementById('files').files].map(async (f) => [f.name, await f.arrayBuffer()])));
  // Ticks show whether the page stays responsive while the worker runs.
  const gaps = [];
  let last = performance.now();
  setInterval(() => { const now = performance.now(); gaps.push(now - last); last = now; }, 20);
  globalThis.cp = { call, picked, gaps: () => gaps.splice(0) };
  await call('ready', {});
  globalThis.ready = true;
</script>`;
const worker_js = `import init, * as wasm from '/cp_anywhere.js';
// The handler is installed first, so a message sent while the module loads waits here.
const state = { registry: null };
const ready = init().then(() => { state.registry = new wasm.ModelRegistry(0, 0, 0); });
ready.catch((error) => postMessage({ id: -1, ok: false, error: String(error) }));
const operations = {
  ready: () => true,
  // A fresh registry, so a refusal is tested on its own and not against earlier models.
  reset: () => { state.registry.free(); state.registry = new wasm.ModelRegistry(0, 0, 0); return true; },
  registerBuiltin: (registry, { onnx }) => registry.registerBuiltinNuclei(new Uint8Array(onnx)),
  register: (registry, { manifest, artifacts }) => {
    for (const [name, bytes] of Object.entries(artifacts)) registry.stageArtifact(name, new Uint8Array(bytes));
    return registry.register(manifest);
  },
  segment: (registry, { settings, primary, secondary, rows, cols }) => {
    const result = registry.segment(settings, primary, secondary ?? undefined, rows, cols);
    const out = { labels: Array.from(result.labels), count: result.objectCount, effective: result.effective };
    result.free();
    return out;
  },
};
onmessage = async ({ data }) => {
  try {
    await ready;
    postMessage({ id: data.id, ok: true, result: await operations[data.op](state.registry, data) });
  } catch (error) {
    postMessage({ id: data.id, ok: false, error: String(error) });
  }
};`;

const assets = {
  '/': { contentType: 'text/html', body: page_html },
  '/worker.js': { contentType: 'text/javascript', body: worker_js },
  '/cp_anywhere.js': { contentType: 'text/javascript', body: await readFile(join(pkg, 'cp_anywhere.js')) },
  '/cp_anywhere_bg.wasm': { contentType: 'application/wasm', body: await readFile(join(pkg, 'cp_anywhere_bg.wasm')) },
};
const requested = [];
const refused = (error) => /^\[([a-z_]+)\] /.exec(error.message.replace(/^Error: /, ''))?.[1];

const browser = await chromium.launch(process.env.CHROME_PATH ? { executablePath: process.env.CHROME_PATH } : {});
try {
  const context = await browser.newContext();
  const page = await context.newPage();
  page.on('pageerror', (error) => assert.fail(`page error: ${error.message}`));
  await page.route('http://cpa.test/**', async (route) => {
    const path = new URL(route.request().url()).pathname;
    requested.push(path);
    await route.fulfill(assets[path] ?? { status: 404 });
  });
  await page.goto('http://cpa.test/');
  await page.waitForFunction(() => globalThis.ready === true, null, { timeout: 120000 });
  await context.setOffline(true); // from here on, nothing may need a network

  const pick = (files) => page.setInputFiles('#files', files.map(([name, buffer]) => ({ name, mimeType: 'application/octet-stream', buffer })));
  const evaluate = (fn, arg) => page.evaluate(fn, arg);

  // ----------------------------------------------- the built-in, from a picked file
  await pick([['nucleitorch_0.onnx', network]]);
  const builtin = JSON.parse(await evaluate(async () => {
    const files = await globalThis.cp.picked();
    return globalThis.cp.call('registerBuiltin', { onnx: files['nucleitorch_0.onnx'] });
  }));
  assert.equal(builtin.digest, 'a4b93f89f74f2c2898132214ccfe9037fed8d5cfb37efa3b4040f86fbd61fae0');
  assert.equal(builtin.capability.runtime, 'wasm32');

  // ------------------------------------- a user copy, manifest and network picked
  const base = JSON.parse(shared.register[0].manifest);
  const userManifest = (id, secondary = 'unused') => JSON.stringify({ ...base, id, channels: { count: 2, secondary } });
  await pick([['model.json', Buffer.from(userManifest('testlab/nuclei-copy'))], ['model.onnx', network]]);
  const copy = JSON.parse(await evaluate(async () => {
    const files = await globalThis.cp.picked();
    const manifest = new TextDecoder().decode(files['model.json']);
    return globalThis.cp.call('register', { manifest, artifacts: { network: files['model.onnx'] } });
  }));
  assert.equal(copy.id, 'testlab/nuclei-copy');
  assert.equal(copy.digest, builtin.digest);

  const segment = (settings, primary, secondary, rows, cols) => evaluate(
    ({ settings, primary, secondary, rows, cols }) => globalThis.cp.call('segment', {
      settings: JSON.stringify(settings), primary: Float32Array.from(primary),
      secondary: secondary ? Float32Array.from(secondary) : null, rows, cols,
    }), { settings, primary: Array.from(primary), secondary: secondary ? Array.from(secondary) : null, rows, cols });

  // ---------------------------------------------------- real Cellpose masks
  let slowest = 0;
  for (const [name, probe] of Object.entries(probes)) {
    const image = await npy(join(tests, `cellpose_fixtures/probe_${name}_image.npy`));
    const oracle = await npy(join(tests, `cellpose_fixtures/probe_${name}_oracle_masks.npy`));
    const [rows, cols] = image.shape;
    for (const id of ['nuclei', 'testlab/nuclei-copy']) {
      await evaluate(() => globalThis.cp.gaps());
      const result = await segment({ model: id, diameter: probe.diameter }, image.data, null, rows, cols);
      const gaps = await evaluate(() => globalThis.cp.gaps());
      slowest = Math.max(slowest, ...gaps);
      matchesOracle(`${id} ${name}`, Uint32Array.from(result.labels), oracle.data, probe.stages, probe.oracle_labels, {
        rescaled: probe.diameter !== 17,
      });
      assert.equal(JSON.parse(result.effective).model_digest, builtin.digest);
    }
  }
  // The page kept running while the worker segmented (a blocked page shows one
  // long gap as large as the whole run).
  assert.ok(slowest < 750, `the page was blocked for ${Math.round(slowest)} ms while segmenting`);

  // --------------------------------------------- a second plane, as Cellpose feeds it
  await pick([['model.json', Buffer.from(userManifest('testlab/nuclei-optional', 'optional'))], ['model.onnx', network]]);
  await evaluate(async () => {
    const files = await globalThis.cp.picked();
    const manifest = new TextDecoder().decode(files['model.json']);
    return globalThis.cp.call('register', { manifest, artifacts: { network: files['model.onnx'] } });
  });
  for (const [name, test] of Object.entries(twoPlane)) {
    const dir = join(tests, `cellpose_fixtures/two_plane/case_${name}`);
    const primary = await npy(`${dir}_primary.npy`);
    const secondary = await npy(`${dir}_secondary.npy`);
    const oracle = await npy(`${dir}_oracle_masks.npy`);
    const [rows, cols] = primary.shape;
    const result = await segment({ model: 'testlab/nuclei-optional', diameter: test.diameter }, primary.data, secondary.data, rows, cols);
    matchesOracle(name, Uint32Array.from(result.labels), oracle.data, test.stages, test.oracle_labels);
  }

  // ------------------------------------------ the same refusals as Python and Rust
  const modes = { good: ['model.onnx'], none: [], extra: ['model.onnx', 'extra.bin'], changed: ['changed.onnx'] };
  const changed = Buffer.from(network);
  changed[1000] ^= 1;
  const sources = { 'model.onnx': network, 'extra.bin': Buffer.from('x'), 'changed.onnx': changed };
  for (const test of shared.register) {
    const names = modes[test.artifact];
    await pick(names.map((name) => [name, sources[name]]));
    const outcome = await evaluate(async ({ manifest, names }) => {
      await globalThis.cp.call('reset', {});
      const files = await globalThis.cp.picked();
      const artifacts = {};
      for (const name of names) artifacts[name === 'model.onnx' || name === 'changed.onnx' ? 'network' : 'weights'] = files[name];
      try { await globalThis.cp.call('register', { manifest, artifacts }); return 'registered'; } catch (error) { return error.message; }
    }, { manifest: test.manifest, names });
    assert.equal(refused(new Error(outcome)), test.code, `${test.name}: ${outcome}`);
  }

  // ------------------------------------------------ a model this build never saw
  const folder = process.env.CELLPOSE_BYOM_DIR;
  if (folder) {
    const manifest = await readFile(join(folder, 'model.json'));
    const file = JSON.parse(manifest).artifacts.network.file;
    await pick([['model.json', manifest], [file, await readFile(join(folder, file))]]);
    const info = JSON.parse(await evaluate(async (file) => {
      await globalThis.cp.call('reset', {});
      const files = await globalThis.cp.picked();
      return globalThis.cp.call('register', { manifest: new TextDecoder().decode(files['model.json']), artifacts: { network: files[file] } });
    }, file));
    const details = JSON.parse(await readFile(join(tests, 'cellpose_fixtures/byom_cyto3/details.json')));
    assert.equal(info.id, details.manifest.id);
    for (const [name, test] of Object.entries(details.cases)) {
      const dir = join(tests, `cellpose_fixtures/byom_cyto3/case_${name}`);
      const primary = await npy(`${dir}_primary.npy`);
      const secondary = test.has_secondary ? await npy(`${dir}_secondary.npy`) : null;
      const oracle = await npy(`${dir}_oracle_masks.npy`);
      const [rows, cols] = primary.shape;
      const result = await segment({ model: info.id, digest: info.digest, diameter: test.diameter }, primary.data, secondary?.data, rows, cols);
      matchesOracle(`byom ${name}`, Uint32Array.from(result.labels), oracle.data, test.stages, test.oracle_labels);
    }
    console.log(`Chromium BYOM: ${info.identity} reproduces real Cellpose on ${Object.keys(details.cases).length} cases`);
  } else {
    assert.ok(!process.env.CELLPOSE_REQUIRE_BYOM, 'CELLPOSE_REQUIRE_BYOM is set but CELLPOSE_BYOM_DIR is not');
    console.log('Chromium BYOM: skipped (set CELLPOSE_BYOM_DIR to an exported model folder)');
  }

  // The page asked only for its own files: no model was fetched or sent anywhere.
  const unexpected = requested.filter((path) => !['/', '/worker.js', '/cp_anywhere.js', '/cp_anywhere_bg.wasm'].includes(path));
  assert.deepEqual(unexpected, [], 'the page requested something besides its own files');
  console.log(`Chromium model registry: ${Object.keys(probes).length} probes, ${Object.keys(twoPlane).length} two-plane cases, ${shared.register.length} refusals; slowest page gap ${Math.round(slowest)} ms; ${requested.length} requests, all for the page's own files`);
} finally {
  await browser.close();
}
