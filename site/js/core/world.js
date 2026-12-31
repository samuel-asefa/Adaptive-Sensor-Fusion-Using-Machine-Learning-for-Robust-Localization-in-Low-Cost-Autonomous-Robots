export const DT = 0.05;
export const ARENA = 6;
export const RANGE = { min: 0.02, max: 4, incidence: 40 * Math.PI / 180, corner: 0.1 };
export const ACTUATOR = { tau: 1, v: 0.03, w: 0.05 };
export const CAMERA = { base: 0.02, poor: 0.2, max: 150, min: 10 };
export const CONDITIONS = {
  normal: { slip: 0.02, encoder: 0.005, drift: 0, reflect: 0.03, light: [0.8, 1], occlusion: [0, 0.1] },
  moderate: { slip: 0.08, encoder: 0.01, drift: 0.1, reflect: 0.12, light: [0.5, 0.85], occlusion: [0.05, 0.3] },
  severe: { slip: 0.2, encoder: 0.02, drift: 0.35, reflect: 0.25, light: [0.1, 0.55], occlusion: [0.15, 0.75] },
};

export const wrap = (a) => { const t = 2 * Math.PI; return ((a + Math.PI) % t + t) % t - Math.PI; };
export const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
export const lerp = (a, b, k) => a + (b - a) * k;

export function integrate(pose, ds, dth) {
  const phi = pose[2] + 0.5 * dth;
  return [pose[0] + ds * Math.cos(phi), pose[1] + ds * Math.sin(phi), wrap(pose[2] + dth)];
}

export function forwardRange(px, py, th) {
  if (!(px > 0 && px < ARENA && py > 0 && py < ARENA)) return { valid: false, r: NaN, jac: [NaN, NaN, NaN], reason: 'outside' };
  const c = Math.cos(th), s = Math.sin(th), e = 1e-12;
  const tx = c > e ? (ARENA - px) / c : c < -e ? -px / c : Infinity;
  const ty = s > e ? (ARENA - py) / s : s < -e ? -py / s : Infinity;
  const onX = tx <= ty, r = onX ? tx : ty;
  const jac = onX ? [-1 / c, 0, r * s / c] : [0, -1 / s, -r * c / s];
  const incidence = Math.acos(Math.min(1, Math.abs(onX ? c : s)));
  const reason = Math.abs(tx - ty) < RANGE.corner ? 'corner' : incidence > RANGE.incidence ? 'incidence' : r < RANGE.min || r > RANGE.max ? 'range' : 'ok';
  return { valid: reason === 'ok', r, jac, incidence, reason };
}

export function random(seed) {
  let a = seed >>> 0, spare = null;
  const next = () => { a = (a + 0x6D2B79F5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  const normal = () => {
    if (spare !== null) { const v = spare; spare = null; return v; }
    let u = 0; while (u < 1e-12) u = next();
    const m = Math.sqrt(-2 * Math.log(u)), n = 2 * Math.PI * next();
    spare = m * Math.sin(n); return m * Math.cos(n);
  };
  return { next, normal, range: (lo, hi) => lo + (hi - lo) * next() };
}

export class World {
  constructor(seed, pose) {
    this.rng = random(seed);
    this.pose = pose.slice();
    this.rho = Math.exp(-DT / ACTUATOR.tau);
    this.ev = this.rng.normal() * ACTUATOR.v;
    this.ew = this.rng.normal() * ACTUATOR.w;
    this.scale = this.rng.normal() * 0.02;
    this.bias = this.rng.normal() * 0.001;
    this.slip = 0;
    this.k = 0;
    const n = this.rng.normal;
    this.initial = [pose[0] + n() * 0.05, pose[1] + n() * 0.05, wrap(pose[2] + n() * 0.035)];
  }

  step(vCmd, wCmd, c) {
    const g = this.rng, n = g.normal, q = Math.sqrt(1 - this.rho ** 2);
    this.ev = this.rho * this.ev + q * ACTUATOR.v * n();
    this.ew = this.rho * this.ew + q * ACTUATOR.w * n();
    const v = vCmd + this.ev, w = wCmd + this.ew;
    this.pose = integrate(this.pose, v * DT, w * DT);
    this.k += 1;

    this.slip = g.next() < c.slip ? g.range(0.05, 0.3) : this.slip * 0.8;
    const encoder = (1 + this.scale) * (1 - this.slip) * v * DT + c.encoder * n();

    this.drifting = g.next() < c.drift;
    this.bias = clamp(this.bias + (this.drifting ? 0.005 : 0.0005) * n(), -0.5, 0.5);
    const gyro = w + this.bias + 0.005 * n();

    const geo = forwardRange(...this.pose), bounce = g.next() < c.reflect ? g.range(0.1, 0.6) * (g.next() < 0.5 ? 1 : -1) : 0;
    let us = geo.r + 0.03 * n() + bounce, usOk = geo.valid;
    if (!usOk || us < RANGE.min || us > RANGE.max) { us = NaN; usOk = false; }

    const light = g.range(...c.light), occlusion = g.range(...c.occlusion);
    const features = Math.floor(CAMERA.max * light * (1 - occlusion));
    const sigma = CAMERA.base + (CAMERA.poor - CAMERA.base) * (1 - Math.min(1, features / CAMERA.max));
    const nx = n(), ny = n(), camOk = features >= CAMERA.min;
    this.truth = { v, w, light, bounce, slip: this.slip, range: geo, sigma };
    return {
      t: this.k * DT, v: vCmd, w: wCmd, encoder, gyro, us, usOk,
      cx: camOk ? this.pose[0] + sigma * nx : NaN, cy: camOk ? this.pose[1] + sigma * ny : NaN, camOk, features,
    };
  }
}
