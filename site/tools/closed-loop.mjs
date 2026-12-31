import { readFileSync, writeFileSync } from 'node:fs';
import { LabSim } from '../js/core/lab-sim.js';
import { METHODS } from '../js/core/filters.js';

const RUNS = Number(process.argv[2] || 200), SECONDS = 120, SEED = 500000, SETTLE = 100;
const root = new URL('../../', import.meta.url), model = JSON.parse(readFileSync(new URL('site/data/model.json', root)));
const calm = { noise: 'normal', slip: false, drift: false, echo: false, light: 1 };
const CASES = { nothing: {}, gyro: { drift: true }, noise: { noise: 'severe' }, three: { drift: true, slip: true, echo: true }, dark: { light: 0 } };
const out = {};
for (const [name, change] of Object.entries(CASES)) {
  out[name] = {};
  for (const method of METHODS) {
    const crashes = [];
    for (let i = 0; i < RUNS; i++) {
      const sim = new LabSim(model, SEED + i);
      for (let k = 0; k < SECONDS * 20 && !sim.crashed; k++) sim.step(k < SETTLE ? calm : { ...calm, ...change }, { method });
      if (sim.crashed) crashes.push(Number(sim.crashed.t.toFixed(2)));
    }
    crashes.sort((a, b) => a - b);
    out[name][method] = { crashed: crashes.length, median_crash_s: crashes.length ? crashes[crashes.length >> 1] : null };
  }
  console.log(name.padEnd(8), METHODS.map((m) => `${m} ${out[name][m].crashed}/${RUNS}`).join('  '));
}
const payload = { runs: RUNS, seconds: SECONDS, first_seed: SEED, fault_starts_at_s: SETTLE / 20, conditions: CASES, results: out };
writeFileSync(new URL('results/filter_study/closed_loop.json', root), JSON.stringify(payload, null, 1));
