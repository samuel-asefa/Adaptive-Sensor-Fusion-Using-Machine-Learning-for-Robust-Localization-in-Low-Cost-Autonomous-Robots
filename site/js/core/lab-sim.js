import { World, CONDITIONS, DT, ARENA, clamp, wrap } from './world.js';
import { METHODS, makeFilter } from './filters.js';

export const ROUTE = (() => {
  const p = [], n = 480;
  for (let i = 0; i < n; i++) { const t = i / n * 2 * Math.PI; p.push([3 + 2.05 * Math.sin(t), 3 + 1.25 * Math.sin(2 * t)]); }
  return p;
})();
const START = [3, 3, Math.atan2(2 * 1.25, 2.05)];

export function conditionsFrom({ noise = 'normal', slip = false, drift = false, echo = false, light = 1 }) {
  const c = CONDITIONS[noise];
  return { ...c, slip: slip ? 0.25 : c.slip, drift: drift ? 1 : c.drift, reflect: echo ? 0.6 : c.reflect, light: [c.light[0] * light, c.light[1] * light] };
}

export class LabSim {
  constructor(model, seed) { this.model = model; this.reset(seed); }

  reset(seed) {
    this.seed = seed;
    this.world = new World(seed, START);
    this.filters = Object.fromEntries(METHODS.map((m) => [m, makeFilter(m, this.model, this.world.initial)]));
    this.t = 0; this.index = 0; this.v = 0; this.w = 0; this.travel = 0; this.turned = 0; this.crashed = null;
    this.error = Object.fromEntries(METHODS.map((m) => [m, 0])); this.sum = { ...this.error }; this.steps = 0; this.last = null;
  }

  follow(pose) {
    const n = ROUTE.length, d = (i) => Math.hypot(ROUTE[i % n][0] - pose[0], ROUTE[i % n][1] - pose[1]);
    let best = this.index, near = Infinity;
    for (let k = -6; k < 50; k++) { const i = (this.index + k + n) % n, q = d(i) + Math.max(0, k) * 0.0015; if (q < near) { near = q; best = i; } }
    this.index = best;
    let i = best, ahead = 0; while (ahead < 0.34) { const a = ROUTE[i % n], b = ROUTE[(i + 1) % n]; ahead += Math.hypot(b[0] - a[0], b[1] - a[1]); i += 1; }
    const q = ROUTE[i % n], alpha = wrap(Math.atan2(q[1] - pose[1], q[0] - pose[0]) - pose[2]), l = Math.max(0.25, Math.hypot(q[0] - pose[0], q[1] - pose[1])), bend = 2 * Math.sin(alpha) / l;
    const v = clamp(0.55 / Math.max(Math.abs(bend), 0.01), 0.18, 0.34);
    return [Math.abs(alpha) > 1.2 ? 0.12 : v, clamp(v * bend, -0.7, 0.7)];
  }

  step(faults, driver) {
    if (this.crashed) return null;
    let v, w;
    if (driver.manual) {
      this.v += clamp(driver.v - this.v, -0.04, 0.03); this.w += clamp(driver.w - this.w, -0.08, 0.08); v = this.v; w = this.w;
      const p = this.world.pose, look = 0.3 * Math.sign(v || 1), x = p[0] + Math.cos(p[2]) * look, y = p[1] + Math.sin(p[2]) * look;
      if (Math.min(x, y, ARENA - x, ARENA - y) < 0.12) v = this.v = 0;
    } else { const f = driver.method === 'truth' ? this.world.pose : this.filters[driver.method].pose; [v, w] = this.follow(f); this.v = v; this.w = w; }
    const before = this.world.pose, m = this.world.step(v, w, conditionsFrom(faults)), now = this.world.pose;
    for (const k of METHODS) this.filters[k].step(m);
    this.t += DT; this.steps += 1; this.travel += this.world.truth.v * DT; this.turned += wrap(now[2] - before[2]);
    for (const k of METHODS) { const p = this.filters[k].pose; this.error[k] = Math.hypot(p[0] - now[0], p[1] - now[1]); this.sum[k] += this.error[k] ** 2; }
    this.last = m;
    if (Math.min(now[0], now[1], ARENA - now[0], ARENA - now[1]) < 0.21) this.crashed = { t: this.t, off: driver.manual ? 0 : this.error[driver.method] || 0, method: driver.method };
    return m;
  }

  rms(k) { return this.steps ? Math.sqrt(this.sum[k] / this.steps) : 0; }
}
