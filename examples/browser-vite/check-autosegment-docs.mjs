// Run after `python scripts/wasm/build_package.py` and the native Python build
// (`maturin develop`). Checks that the shared-Rust review, report, and
// segmentation-config documents are byte-identical to Python's in Chromium.
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { readFile } from 'node:fs/promises';
import { chromium } from 'playwright';

const root = new URL('../../', import.meta.url);
const js = new URL('crates/cp_anywhere_wasm/pkg/cp_anywhere.js', root);
const wasm = new URL('crates/cp_anywhere_wasm/pkg/cp_anywhere_bg.wasm', root);
// Python writes the expected text with the real AutoSegmentResult.save,
// save_review and report on real `autosegment.auto` results. It also builds
// the JSON the browser receives, so floats such as 1.0 keep their marker.
const python = spawnSync('uv', ['run', '--no-sync', 'python', '-c', `
import json, dataclasses, tempfile, pathlib
from cp_anywhere import autosegment
from tests.quality.test_autosegment_documents import MODELS, MODES, FixedNow, case, config_for, evidence_for
tmp = pathlib.Path(tempfile.mkdtemp())
def text(method):
    path = tmp / 'out'
    method(path)
    return path.read_text()
results = {mode: case(mode)[1] for mode in MODES}
configs = []
for mode, result in results.items():
    configs.append({'name': mode, 'payload': json.dumps(config_for(result)), 'expected': text(result.save)})
for model in MODELS:
    result = dataclasses.replace(results['estimated'], selected_pipeline_name=model)
    assert '"model"' in text(result.save)
    configs.append({'name': model, 'payload': json.dumps(config_for(result)), 'expected': text(result.save)})
reports = []
for mode, result in results.items():
    reports.append({
        'name': mode,
        'mode': result.review.review_mode,
        'status': result.review.status,
        'evidence': json.dumps(evidence_for(result)),
        'review': text(result.save_review),
        'expected': text(result.report),
    })
# A review chain with caller-supplied timestamps, and the report after it.
result = dataclasses.replace(results['explicit'], review=autosegment.ReviewState('required', 'awaiting_approval'))
autosegment.datetime = FixedNow
ops = [
    {'action': 'override', 'timestamp': '2026-01-02T03:04:05+00:00', 'selected': 'classical', 'reviewer': 'ann', 'reason': 'clearer \\u00e9 <edges>'},
    {'action': 'reject', 'timestamp': '2026-01-02T03:05:00+00:00', 'reason': 'no'},
    {'action': 'accept', 'timestamp': '2026-01-03T00:00:00Z', 'reviewer': None},
]
FixedNow.stamps = [op['timestamp'] for op in ops]
steps = []
for op in ops:
    getattr(result.review, op['action'])(**{k: v for k, v in op.items() if k not in ('action', 'timestamp')})
    steps.append({'op': json.dumps(op), 'expected': text(result.save_review)})
chain = {
    'initial': text(dataclasses.replace(result, review=autosegment.ReviewState('required', 'awaiting_approval')).save_review),
    'steps': steps,
    'evidence': json.dumps(evidence_for(result)),
    'expected_report': text(result.report),
}
disabled = autosegment.ReviewState('disabled', 'not_reviewed')
try:
    disabled.accept()
except ValueError as error:
    disabled_error = str(error)
print(json.dumps({'configs': configs, 'reports': reports, 'chain': chain, 'disabled_error': disabled_error}))
`], { cwd: root, encoding: 'utf8', timeout: 60000, maxBuffer: 16 * 1024 * 1024 });
assert.equal(python.status, 0, python.stderr || String(python.error));
const { configs, reports, chain, disabled_error: disabledError } = JSON.parse(python.stdout);
const assets = {
  '/': { contentType: 'text/html', body: '<title>AutoSegment documents</title>' },
  '/cp_anywhere.js': { contentType: 'text/javascript', body: await readFile(js) },
  '/cp_anywhere_bg.wasm': { contentType: 'application/wasm', body: await readFile(wasm) },
};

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
    globalThis.docs = module;
  });
  const actual = await page.evaluate(({ configs, reports, chain }) => {
    const docs = globalThis.docs;
    const steps = [];
    let review = docs.newReview('required', 'awaiting_approval');
    const initial = review;
    for (const step of chain.steps) {
      review = docs.reviewApply(review, step.op);
      steps.push(review);
    }
    let disabled = '';
    try {
      docs.reviewApply(docs.newReview('disabled', 'not_reviewed'), '{"action":"accept","timestamp":"t"}');
    } catch (error) {
      disabled = String(error);
    }
    let badMode = '';
    try {
      docs.newReview('maybe', 'x');
    } catch (error) {
      badMode = String(error);
    }
    return {
      configs: configs.map(item => docs.segmentationConfigJson(item.payload)),
      news: reports.map(item => docs.newReview(item.mode, item.status)),
      reports: reports.map(item => docs.renderReport(item.evidence, item.review)),
      initial,
      steps,
      chainReport: docs.renderReport(chain.evidence, review),
      disabled,
      badMode,
    };
  }, { configs, reports, chain });
  configs.forEach((item, index) =>
    assert.equal(actual.configs[index], item.expected, `segmentation-config.json (${item.name})`));
  reports.forEach((item, index) => {
    assert.equal(actual.news[index], item.review, `newReview (${item.name})`);
    assert.equal(actual.reports[index], item.expected, `report (${item.name})`);
  });
  assert.equal(actual.initial, chain.initial, 'newReview (chain)');
  chain.steps.forEach((step, index) =>
    assert.equal(actual.steps[index], step.expected, `review after decision ${index + 1}`));
  assert.equal(actual.chainReport, chain.expected_report, 'report after the review chain');
  assert.equal(actual.disabled, disabledError, 'disabled review error');
  assert.match(actual.badMode, /review mode/);
  console.log(`${configs.length} segmentation configs, ${reports.length} reports, and a ${chain.steps.length}-step review match Python byte for byte in Chromium`);
} finally {
  await browser.close();
}
