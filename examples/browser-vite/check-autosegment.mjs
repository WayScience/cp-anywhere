// Run after building the web package and installing the native Python build.
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { readFile } from 'node:fs/promises';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { isDeepStrictEqual } from 'node:util';
import { chromium } from 'playwright';

const root = new URL('../../', import.meta.url);
const js = new URL('crates/cp_anywhere_wasm/pkg/cp_anywhere.js', root);
const wasm = new URL('crates/cp_anywhere_wasm/pkg/cp_anywhere_bg.wasm', root);
const python = spawnSync('uv', ['run', '--no-sync', 'python', '-c', `
import json, random, runpy, sys, tempfile, os
import numpy as np
from pathlib import Path
from cp_anywhere import _native
from cp_anywhere.autosegment import CLASSICAL_PARAMETER_SPACE, apply_classical, auto_classical, search_classical
tests = runpy.run_path('tests/quality/test_search_classical.py')
reference = tests['reference_request']()
gated, _ = tests['gated_request']()
heuristic = dict(reference, fields=[{k:v for k,v in f.items() if k != 'reference'} for f in reference['fields']])
blocked = dict(gated, quality=dict(gated['quality'], minimum_accepted=3))
# Replay a downsampled real DAPI crop. It is not a whole-cell accuracy test:
# Distance - N only needs nuclei, and both input planes contain the same signal.
crop = np.load('reference/vendor/s_biad1323/dapi_level1_crop.npy')[::2, ::2]
pixels = (crop.astype(np.float64) / np.iinfo(crop.dtype).max).ravel().tolist()
real = {
    'fields': [{'id': 'S-BIAD1323', 'rows': crop.shape[0], 'cols': crop.shape[1],
                'nuclei': pixels, 'cells': pixels, 'typical_diameter_px': 10}],
    'primary_candidates': [{'unclump_method': 'intensity', 'watershed_method': 'intensity', 'typical_diameter_px': 10,
                            'threshold_correction_factor': factor} for factor in (0.9, 1.1)],
    'cell_candidates': [{'method': 'distance_n', 'distance_to_dilate': 2}],
    'quality': dict(gated['quality'], minimum_accepted=1),
}
requests = [(req, search_classical(req)) for req in (reference, heuristic, gated, blocked, real)]
assert requests[-1][1]['status'] == 'selected'
auto_tests = runpy.run_path('tests/quality/test_auto_classical_parity.py')
documents = runpy.run_path('tests/quality/test_autosegment_documents.py')
has_models = all(hasattr(_native, name) for name in ('stardist_segment', 'instanseg_segment', 'cellpose_segment', 'splinedist_segment'))
if not has_models:
    assert not os.environ.get('AUTOSEGMENT_REQUIRE_PRETRAINED'), 'the Python extension needs every pretrained-model feature'
    print('pretrained pipelines skipped: the Python extension has no model features', file=sys.stderr, flush=True)
automatic, replays, exports, configs = [], [], [], []
modes = ['unsized', 'estimated', 'explicit', 'reference', 'raw', 'mixed', 'u8', 'blocked', 'seeded', 'seeded_reference', 'seeded_shrink']
if has_models:
    modes.append('pretrained')
for mode in modes:
    auto_tests['test_auto_matches_python_workflow'](mode)
    req, oracle = auto_tests['case'](mode)
    expected = auto_classical(req)
    automatic.append((mode, json.dumps(req, allow_nan=False), expected))
    if mode.startswith('seeded') and expected['configuration'] is not None:
        with tempfile.TemporaryDirectory() as folder:
            oracle.write_cppipe(Path(folder) / 'out.cppipe')
            oracle.save(Path(folder) / 'config.json')
            payload = documents['config_for'](oracle)
            del payload['cppipe_settings']
            exports.append((mode, json.dumps(expected['configuration']), (Path(folder) / 'out.cppipe').read_bytes().decode(),
                            json.dumps(payload), (Path(folder) / 'config.json').read_text()))
    if expected['configuration'] is None:
        continue
    if mode == 'explicit':
        req['fields'] = [dict(req['fields'][0], id='new-field')]
        req['pixel_size_um'] = 0.4
    replay = {
        'fields': req['fields'],
        'configuration': expected['configuration'],
        'pixel_size_um': req['pixel_size_um'],
    }
    masks = apply_classical(replay)
    for key, outcome in oracle.segment(auto_tests['images_from_request']({**replay, 'channels': req.get('channels')}), pixel_size_um=replay['pixel_size_um']).items():
        assert masks[key]['stats'] == outcome.stats
        for role in ('nuclei', 'cells', 'cytoplasm'):
            assert masks[key][role] == getattr(outcome, role).ravel().tolist()
    replays.append((mode, json.dumps(replay, allow_nan=False), masks))
for name, seed in [('carry', (1 << 64) - 1), ('borrow', -(1 << 20480)), ('zero-crossing', -2)]:
    req, oracle = auto_tests['case']('unsized', seed=seed)
    auto_tests['assert_workflow_matches'](req, oracle)
    expected = auto_classical(req)
    magnitude = abs(seed)
    req['seed'] = {'negative': seed < 0, 'words': [(magnitude >> i) & 0xffffffff for i in range(0, magnitude.bit_length(), 32)]}
    automatic.append((name, json.dumps(req, allow_nan=False), expected))
limit_req, limit_oracle = auto_tests['case']('unsized', max_seconds=1e6)
automatic.append(('runtime limit', json.dumps(limit_req, allow_nan=False), auto_classical(limit_req)))
ladder_req, ladder_oracle = auto_tests['case']('reference')
ladder_overrides = {'nuclei_threshold_correction_factor': 0.9, 'cells_log_transform': True}
ladder_reference = {f['id']: {role: np.asarray(labels).reshape(f['rows'], f['cols']) for role, labels in f['reference'].items()} for f in ladder_req['fields']}
ladders = [(json.dumps({'fields': ladder_req['fields'], 'configuration': auto_classical(ladder_req)['configuration'],
                        'nuclei_size_range_px': [0.6, 1.5], 'threshold_overrides': ladder_overrides}),
            ladder_oracle.capability_ladder(auto_tests['images_from_request'](ladder_req), ladder_reference,
                                            nuclei_size_range_px=(0.6, 1.5), threshold_overrides=ladder_overrides))]
plan_tests = runpy.run_path('tests/quality/test_plan_parity.py')
plans = []
for options in [{}, {'targets': ['nuclei', 'cells'], 'trials': 3, 'seed': 7}, {'constraints': {'prefer_classical': True}, 'pixel_size_um': 0.5, 'typical_diameter_um': 6.0}]:
    plan_images, plan_profile = plan_tests['_images'](), plan_tests['_profile']()
    plan_expected = plan_tests['sp'].auto_segment(plan_images, plan_tests['_channels'](), quality_profile=plan_profile, **options)
    document = json.loads(plan_expected.to_json())
    document['provenance']['recorded'] = plan_tests['_RECORDED']
    document['objects'] = {i: {t: np.asarray(a).ravel().tolist() for t, a in per.items()} for i, per in plan_expected.objects.items()}
    wire = dict(options)
    if 'seed' in wire:
        wire['seed'] = {'negative': False, 'words': [wire['seed']]}
    plans.append((json.dumps(plan_tests['_request'](plan_images, plan_profile, **wire), allow_nan=False), document))
samples = []
for seed in [*range(64), (1 << 64) + 5, 1 << 20480]:
    numeric, categorical = random.Random(seed), random.Random(seed)
    expected = {
        key: categorical.choice(values) if isinstance(values[0], (bool, str)) else numeric.uniform(*values)
        for key, values in sorted(CLASSICAL_PARAMETER_SPACE.items())
    }
    words = [(seed >> i) & 0xffffffff for i in range(0, seed.bit_length(), 32)]
    samples.append((words, expected))
print(json.dumps({'requests': requests, 'automatic': automatic, 'replays': replays, 'exports': exports, 'ladders': ladders, 'plans': plans, 'space': CLASSICAL_PARAMETER_SPACE, 'samples': samples}, allow_nan=False))
`], { cwd: root, encoding: 'utf8', timeout: 180000, maxBuffer: 256 * 1024 * 1024 });
assert.equal(python.status, 0, python.stderr || String(python.error));
const { requests, automatic, replays, exports, ladders, plans, space, samples } = JSON.parse(python.stdout);
const dataDir = fileURLToPath(new URL('src/cp_anywhere/data/', root));
const modelFiles = {
  stardist: 'stardist/2D_versatile_fluo.onnx',
  instanseg_fcn: 'instanseg/instanseg_fcn.onnx',
  instanseg_classifier: 'instanseg/instanseg_pixel_classifier.onnx',
  cellpose: 'cellpose/nucleitorch_0.onnx',
  splinedist: 'splinedist/splinedist.onnx',
  splinedist_phi: 'splinedist/phi_basis.npy',
};
const assets = {
  '/': { contentType: 'text/html', body: '<title>AutoSegment parity</title>' },
  '/cp_anywhere.js': { contentType: 'text/javascript', body: await readFile(js) },
  '/cp_anywhere_bg.wasm': { contentType: 'application/wasm', body: await readFile(wasm) },
};
for (const [name, file] of Object.entries(modelFiles)) {
  assets[`/models/${name}`] = { contentType: 'application/octet-stream', body: await readFile(join(dataDir, file)) };
}

const usesModels = mode => mode === 'pretrained';
const browser = await chromium.launch({ timeout: 20000 });
try {
  const page = await browser.newPage();
  await page.route('http://cpa.test/**', async route => {
    const path = new URL(route.request().url()).pathname;
    await route.fulfill(assets[path] ?? { status: 404 });
  });
  await page.goto('http://cpa.test/', { timeout: 10000 });
  await page.evaluate(async () => {
    const module = await import('/cp_anywhere.js');
    await module.default();
    globalThis.autosegment = module;
  });
  const actual = await page.evaluate(({ payloads, space, seeds }) => ({
    results: payloads.map(value => JSON.parse(globalThis.autosegment.searchClassical(JSON.stringify(value)))),
    draws: seeds.map(words => JSON.parse(globalThis.autosegment.sampleAutoSegmentParameters(JSON.stringify(space), Uint32Array.from(words)))),
  }), { payloads: requests.map(([req]) => req), space, seeds: samples.map(([words]) => words) });
  assert.deepEqual(actual.results, requests.map(([, expected]) => expected));
  assert.deepEqual(actual.draws, samples.map(([, expected]) => expected));
  for (const [method, cases] of [['autoClassical', automatic], ['applyClassical', replays]]) {
    for (const [mode, request, expected] of cases) {
      const result = await page.evaluate(async ([name, req, names]) => {
        // Pretrained pipelines need the pinned ONNX bytes; others ignore them.
        const models = [];
        for (const model of names) {
          models.push(new Uint8Array(await (await fetch(`/models/${model}`)).arrayBuffer()));
        }
        return JSON.parse(globalThis.autosegment[name](req, ...models));
      }, [method, request, usesModels(mode) ? Object.keys(modelFiles) : []]);
      const untimed = value => ({ ...value, evaluations: value.evaluations?.map(({ runtime_seconds, ...row }) => row) });
      if (!isDeepStrictEqual(untimed(result), untimed(expected))) {
        const keys = Object.keys(expected).filter(key => !isDeepStrictEqual(result[key], expected[key]));
        throw new Error(`${method} (${mode}): mismatch in ${keys.join(', ')}`);
      }
    }
  }
  for (const [mode, configuration, expectedCppipe, payload, expectedConfig] of exports) {
    const actual = await page.evaluate(([configuration, payload]) => ({
      cppipe: globalThis.autosegment.exportCppipe(configuration),
      config: globalThis.autosegment.segmentationConfigJsonFor(payload, configuration),
    }), [configuration, payload]);
    assert.equal(actual.cppipe, expectedCppipe, `exportCppipe (${mode})`);
    assert.equal(actual.config, expectedConfig, `segmentationConfigJsonFor (${mode})`);
  }
  for (const [payload, expected] of ladders) {
    const actual = await page.evaluate(payload => JSON.parse(globalThis.autosegment.capabilityLadder(payload)), payload);
    assert.deepEqual(actual, expected, 'capabilityLadder');
  }
  for (const [payload, expected] of plans) {
    const actual = await page.evaluate(payload => JSON.parse(globalThis.autosegment.planClassical(payload)), payload);
    assert.deepEqual(actual, expected, 'planClassical');
  }
  console.log(`${plans.length} channel-role plans match Python in Chromium`);
  console.log(`${ladders.length} capability ladder matches Python in Chromium`);
  console.log(`${exports.length} seeded .cppipe exports and config documents match Python byte for byte in Chromium`);
  console.log(`${requests.length} Chromium searches match Python; ${samples.length} seeded draws match Python random.Random`);
  console.log(`${automatic.length} automatic classical runs and ${replays.length} replays match Python in Chromium`);
} finally {
  await browser.close();
}
