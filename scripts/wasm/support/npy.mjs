// A minimal NPY reader for test fixtures (C order; f4, u1 and u2).
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';

export async function npy(path) {
  const bytes = await readFile(path);
  assert.equal(bytes.subarray(1, 6).toString(), 'NUMPY', path);
  const version = bytes[6];
  const headerLength = version === 1 ? bytes.readUInt16LE(8) : bytes.readUInt32LE(8);
  const headerStart = version === 1 ? 10 : 12;
  const start = headerStart + headerLength;
  const header = bytes.subarray(headerStart, start).toString();
  const shape = header.match(/\(([^)]*)\)/)[1].split(',').filter((v) => v.trim()).map(Number);
  const type = header.match(/'descr':\s*'([^']+)'/)[1];
  const body = bytes.buffer.slice(bytes.byteOffset + start, bytes.byteOffset + bytes.length);
  const Kind = { '<f4': Float32Array, '<u2': Uint16Array, '|u1': Uint8Array }[type];
  assert.ok(Kind, `${path}: unsupported dtype ${type}`);
  return { shape, data: new Kind(body) };
}

// The same rule as the Rust and Python tests: labels match a real Cellpose mask
// exactly, unless a documented noise source applies. The oracle's flow check
// removing masks lets one borderline mask flip (count within one, under 5% of
// pixels). A rescaled run (diameter != diam_mean) resizes with a bilinear that
// differs from OpenCV's fixed-point rounding by ~3e-5 per flow value, bounded at
// 8 pixels with the same count.
export function matchesOracle(name, labels, oracle, stages, expectedCount, { rescaled = false } = {}) {
  let mismatched = 0;
  for (let i = 0; i < labels.length; i += 1) if (labels[i] !== oracle[i]) mismatched += 1;
  const count = labels.reduce((a, b) => Math.max(a, b), 0);
  const removed = (stages.preflowqc ?? 0) - (stages.postremove ?? 0);
  if (removed > 0) {
    assert.ok(Math.abs(count - expectedCount) <= 1, `${name}: count ${count} vs ${expectedCount}`);
    assert.ok(mismatched <= labels.length / 20, `${name}: ${mismatched} mismatched pixels`);
  } else if (rescaled) {
    assert.equal(count, expectedCount, `${name}: object count`);
    assert.ok(mismatched <= 8, `${name}: ${mismatched} mismatched pixels, above the documented 8`);
  } else {
    assert.equal(mismatched, 0, `${name}: labels must match exactly`);
    assert.equal(count, expectedCount, `${name}: object count`);
  }
}
