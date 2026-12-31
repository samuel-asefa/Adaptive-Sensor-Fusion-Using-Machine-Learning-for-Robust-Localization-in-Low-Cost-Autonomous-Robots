import test from 'node:test';
import assert from 'node:assert/strict';
import { existsSync, readFileSync, statSync } from 'node:fs';
import { LabSim } from '../js/core/lab-sim.js';
import { METHODS } from '../js/core/filters.js';

const root = new URL('../', import.meta.url), text = (p) => readFileSync(new URL(p, root), 'utf8');
const results = JSON.parse(text('data/results.json')), model = JSON.parse(text('data/model.json')), home = text('index.html');

test('numbers written into the page match the results', () => {
  const found = [...home.matchAll(/data-r="([a-z_]+)\.([a-z_]+)">([\d.]+)</g)];
  assert.ok(found.length >= 4);
  for (const [, scenario, method, value] of found) assert.equal(value, results.table[scenario][method].mean.toFixed(1), `${scenario} ${method}`);
  assert.ok(home.includes(`${results.trials} runs each`));
});

test('claims in the copy still hold', () => {
  const { swap, trust, loop, pairs } = results;
  const [old, now] = [swap.severe.ml_adaptive, swap.severe.filter_trained];
  assert.ok((old.none - old.imu) / (old.none - now.none) > 0.5, 'gyro setting explains most of the difference');
  assert.ok(Math.max(...trust.filter_trained.camera_sigma_cm.map((p) => Math.abs(p.median - p.true))) < 1.3, 'camera rule recovered to about a centimetre');
  assert.ok(trust.filter_trained.sonar_false > 5 * trust.filter_trained.sonar_clean, 'false echoes are discounted');
  assert.ok(results.table.severe.ml_adaptive.mean > results.table.severe.ekf.mean, 'first network is worse than none');
  assert.equal(pairs.camera_failure.filter_trained_minus_ekf.clear, false, 'no clear winner without a camera');
  for (const m of METHODS) if (m !== 'filter_trained') assert.ok(loop.results.gyro[m].crashed > loop.results.gyro.filter_trained.crashed);
  assert.equal(model.steered.layers.reduce((n, l) => n + l.bias.length + l.weight.length * l.weight[0].length, 0), 1012);
});

test('every local file the pages use exists', () => {
  for (const page of ['index.html', 'lab/index.html']) {
    const base = new URL(page, root);
    for (const [, path] of text(page).matchAll(/(?:href|src|content)="([^"#:]+\.[a-z0-9]+|\.\.?\/|lab\/)"/g)) {
      const target = new URL(path, base);
      assert.ok(existsSync(target), `${page} -> ${path}`);
      if (statSync(target).isDirectory()) assert.ok(existsSync(new URL('index.html', target)));
    }
  }
});

test('the lab is repeatable and matches the published steering study', () => {
  const calm = { noise: 'normal', slip: false, drift: false, echo: false, light: 1 };
  const drive = (method, seed) => { const s = new LabSim(model, seed); for (let k = 0; k < 2400 && !s.crashed; k++) s.step(k < 100 ? calm : { ...calm, drift: true }, { method }); return s; };
  assert.deepEqual(drive('ekf', 500003).world.pose, drive('ekf', 500003).world.pose);
  const crashed = (m) => Array.from({ length: 20 }, (_, i) => drive(m, 500000 + i)).filter((s) => s.crashed).length;
  assert.ok(crashed('ekf') >= 14); assert.ok(crashed('filter_trained') <= 5);
});
