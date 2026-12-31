import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { METHODS, makeFilter } from '../js/core/filters.js';
import { World, CONDITIONS, forwardRange, wrap } from '../js/core/world.js';

const read = (p) => JSON.parse(readFileSync(new URL(p, import.meta.url)));
const model = read('../data/model.json'), runs = read('./python-runs.json');
const tolerance = (m) => (m === 'ml_adaptive' ? 2e-5 : 1e-9);

for (const run of runs) {
  for (const method of METHODS) {
    test(`${method} matches Python on ${run.scenario}`, () => {
      const f = makeFilter(method, model, run.initial), c = run.measurements, want = run.expected[method];
      let worst = 0;
      for (let i = 0; i < c.v.length; i++) {
        f.step({ v: c.v[i], w: c.w[i], encoder: c.encoder[i], gyro: c.gyro[i], us: c.us[i] ?? NaN, usOk: !!c.usOk[i], cx: c.cx[i] ?? NaN, cy: c.cy[i] ?? NaN, camOk: !!c.camOk[i], features: c.features[i] });
        worst = Math.max(worst, Math.abs(f.pose[0] - want.pose[i][0]), Math.abs(f.pose[1] - want.pose[i][1]), Math.abs(wrap(f.pose[2] - want.pose[i][2])));
        if (f.P) worst = Math.max(worst, Math.abs(f.P[0] - want.cov[i][0]), Math.abs(f.P[1] - want.cov[i][1]), Math.abs(f.P[6] - want.cov[i][2]));
      }
      assert.ok(worst < tolerance(method), `largest difference ${worst}`);
    });
  }
}

test('the browser simulator reproduces the study conditions', () => {
  const n = 40000, w = new World(5, [3, 3, 0]), c = CONDITIONS.normal;
  let enc = 0, gyro = 0, cam = 0;
  for (let i = 0; i < n; i++) {
    w.pose = [3, 3, 0]; w.bias = 0; w.scale = 0;
    const m = w.step(0.3, 0, { ...c, slip: 0, drift: 0, light: [1, 1], occlusion: [0, 0] });
    enc += (m.encoder - w.truth.v * 0.05) ** 2; gyro += (m.gyro - w.truth.w) ** 2; cam += (m.cx - w.pose[0]) ** 2;
  }
  assert.ok(Math.abs(Math.sqrt(enc / n) - 0.005) < 2e-4);
  assert.ok(Math.abs(Math.sqrt(gyro / n) - 0.005) < 2e-4);
  assert.ok(Math.abs(Math.sqrt(cam / n) - 0.02) < 6e-4);
});

test('range geometry matches known walls', () => {
  assert.equal(forwardRange(3, 3, 0).r, 3);
  assert.equal(forwardRange(1, 3, 0).reason, 'range');
  assert.equal(forwardRange(3, 3, 50 * Math.PI / 180).reason, 'incidence');
  assert.equal(forwardRange(5, 5, Math.PI / 4).reason, 'corner');
});
