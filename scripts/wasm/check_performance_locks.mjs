// Check that the WebAssembly granularity and colocalization give the same bits as
// the locked outputs from before they were made faster. Rust and Python replay
// the same file: crates/cp_anywhere/tests/fixtures/performance_locks/locks.json
// (written by generate_locks.py). The inputs are rebuilt here from the same
// integer recipe, so no pixel files are stored.
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import * as wasm from '../../crates/cp_anywhere_wasm/pkg/cp_anywhere.js';

const read = (path) => readFile(new URL(path, import.meta.url));
await wasm.default({
  module_or_path: await read('../../crates/cp_anywhere_wasm/pkg/cp_anywhere_bg.wasm'),
});
const locks = JSON.parse(await read(
  '../../crates/cp_anywhere/tests/fixtures/performance_locks/locks.json',
));

const MASK64 = (1n << 64n) - 1n;
const MAX_U16 = 65535n;
const BLOBS = 6;

// splitmix64, the same stream as `Stream` in generate_locks.py and performance_locks.rs.
class Stream {
  constructor(seed) { this.state = BigInt(seed) & MASK64; }
  next() {
    this.state = (this.state + 0x9E3779B97F4A7C15n) & MASK64;
    let z = this.state;
    z = ((z ^ (z >> 30n)) * 0xBF58476D1CE4E5B9n) & MASK64;
    z = ((z ^ (z >> 27n)) * 0x94D049BB133111EBn) & MASK64;
    return z ^ (z >> 31n);
  }
  below(n) { return this.next() % BigInt(n); }
}

function image(rows, cols, seed) {
  const stream = new Stream(seed);
  const blobs = [];
  for (let i = 0; i < BLOBS; i += 1) {
    blobs.push([
      stream.below(rows),
      stream.below(cols),
      3000n + stream.below(40000),
      20n + stream.below(Math.max(rows, cols) * 4),
    ]);
  }
  const pixels = new Array(rows * cols);
  for (let r = 0; r < rows; r += 1) {
    for (let c = 0; c < cols; c += 1) {
      let value = 0n;
      for (const [br, bc, peak, radius2] of blobs) {
        const dr = BigInt(r) - br;
        const dc = BigInt(c) - bc;
        const candidate = peak - (dr * dr + dc * dc) * (peak / radius2);
        if (candidate > value) value = candidate;
      }
      value += stream.below(1500);
      if (value < 0n) value = 0n;
      if (value > MAX_U16) value = MAX_U16;
      pixels[r * cols + c] = Number(value) / 65535;
    }
  }
  return pixels;
}

function labels(rows, cols, step, radius) {
  const perRow = Math.ceil(cols / step);
  const out = new Array(rows * cols);
  for (let r = 0; r < rows; r += 1) {
    for (let c = 0; c < cols; c += 1) {
      const gr = Math.floor(r / step);
      const gc = Math.floor(c / step);
      const cr = gr * step + Math.floor(step / 2);
      const cc = gc * step + Math.floor(step / 2);
      const inside = (r - cr) ** 2 + (c - cc) ** 2 <= radius * radius;
      out[r * cols + c] = inside ? gr * perRow + gc + 1 : 0;
    }
  }
  return out;
}

const view = new DataView(new ArrayBuffer(8));
const lockedValue = (hex) => {
  view.setBigUint64(0, BigInt(`0x${hex}`));
  return view.getFloat64(0);
};
const decode = (value) => {
  if (value !== null && typeof value === 'object') {
    return { NaN: NaN, '+Infinity': Infinity, '-Infinity': -Infinity }[value.nonfinite];
  }
  return value === null ? NaN : value;
};
const bitsOf = (value) => {
  view.setFloat64(0, value);
  return view.getBigUint64(0);
};
const same = (actual, hex, what) => {
  const got = decode(actual);
  const want = lockedValue(hex);
  const equal = (Number.isNaN(got) && Number.isNaN(want)) || bitsOf(got) === bitsOf(want);
  assert.ok(equal, `${what}: got ${got}, locked ${want}`);
};
const sameAll = (actual, hexes, what) => {
  assert.equal(actual.length, hexes.length, `${what}: length`);
  actual.forEach((value, index) => same(value, hexes[index], `${what}[${index}]`));
};

for (const test of locks.granularity) {
  const { rows, cols } = test;
  const request = {
    pixels: image(rows, cols, test.seed),
    float32: test.float32,
    rows,
    cols,
    objects: { Nuclei: labels(rows, cols, 12, 3), Cells: labels(rows, cols, 12, 5) },
    subsample_size: test.subsample_size,
    image_sample_size: test.image_sample_size,
    element_size: test.element_size,
    granular_spectrum_length: test.granular_spectrum_length,
  };
  const result = JSON.parse(wasm.measureGranularityJson(JSON.stringify(request)));
  const tag = `granularity seed ${test.seed}`;
  sameAll(result.image, test.image, `${tag} image`);
  for (const [name, scales] of Object.entries(test.objects)) {
    assert.equal(result.objects[name].length, scales.length, `${tag} ${name}: scales`);
    scales.forEach((hexes, scale) => sameAll(result.objects[name][scale], hexes, `${tag} ${name} scale ${scale}`));
  }
}

const holes = { B: [10, 30, 8, 40], D: [40, 60, 20, 50] };
for (const test of locks.colocalization) {
  const { rows, cols } = test;
  const masks = {};
  for (const name of test.masks) {
    const [r0, r1, c0, c1] = holes[name];
    masks[name] = Array.from({ length: rows * cols }, (_, i) => {
      const r = Math.floor(i / cols);
      const c = i % cols;
      return !(r >= r0 && r < r1 && c >= c0 && c < c1);
    });
  }
  const request = {
    images: test.images.map((name, index) => ({ name, pixels: image(rows, cols, 100 + index) })),
    float32: test.float32,
    rows,
    cols,
    masks: test.masks.length ? masks : null,
    labels: labels(rows, cols, 16, 6),
    threshold_percent: test.threshold_percent,
    do_rwc: test.do_rwc,
    do_costes: test.do_costes,
    wants_image_measurements: true,
    wants_object_measurements: true,
  };
  const result = JSON.parse(wasm.measureColocalizationJson(JSON.stringify(request)));
  const tag = `colocalization ${test.name}`;
  assert.deepEqual(Object.keys(result.image).sort(), Object.keys(test.image).sort(), `${tag}: image keys`);
  for (const [key, hex] of Object.entries(test.image)) same(result.image[key], hex, `${tag} image ${key}`);
  assert.deepEqual(Object.keys(result.objects).sort(), Object.keys(test.objects).sort(), `${tag}: object keys`);
  for (const [key, hexes] of Object.entries(test.objects)) sameAll(result.objects[key], hexes, `${tag} objects ${key}`);
}

console.log(
  `WASM performance locks: ${locks.granularity.length} granularity and ${locks.colocalization.length} colocalization cases are bit-identical`,
);
