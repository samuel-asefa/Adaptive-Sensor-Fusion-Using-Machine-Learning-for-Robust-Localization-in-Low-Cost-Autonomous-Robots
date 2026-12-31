import { DT, CAMERA, forwardRange, integrate, wrap, clamp } from './world.js';

const N = 5, WINDOW = 20;

export class DeadReckoning {
  constructor(initial) { this.pose = initial.slice(); this.P = null; }
  step(m) { this.pose = integrate(this.pose, m.encoder, m.gyro * DT); }
}

export class EKF {
  constructor(noise, initial) {
    this.noise = noise;
    this.x = Float64Array.of(initial[0], initial[1], initial[2], 0, 0);
    this.P = new Float64Array(N * N);
    const a = noise.actuator;
    [noise.initial_position_std_m, noise.initial_position_std_m, noise.initial_heading_std_rad, a.sigma_v, a.sigma_omega].forEach((s, i) => { this.P[i * N + i] = s * s; });
    this.rho = Math.exp(-DT / a.tau_s);
    this.q = [(1 - this.rho ** 2) * a.sigma_v ** 2, (1 - this.rho ** 2) * a.sigma_omega ** 2];
    this.base = [noise.r_encoder_m2, noise.r_imu_rad2_per_s2, noise.r_ultrasonic_m2, noise.r_camera_m2_per_axis];
    this.scales = [1, 1, 1, 1];
  }
  get pose() { return [this.x[0], this.x[1], this.x[2]]; }

  predict(vCmd, wCmd) {
    const { x, P, rho } = this, ev = rho * x[3], ew = rho * x[4], d = (vCmd + ev) * DT, w = wCmd + ew;
    const phi = x[2] + 0.5 * w * DT, c = Math.cos(phi), s = Math.sin(phi);
    const F = Float64Array.of(
      1, 0, -d * s, rho * DT * c, -d * s * 0.5 * rho * DT,
      0, 1, d * c, rho * DT * s, d * c * 0.5 * rho * DT,
      0, 0, 1, 0, rho * DT,
      0, 0, 0, rho, 0,
      0, 0, 0, 0, rho);
    const g0 = [DT * c, DT * s, 0, 1, 0], g1 = [-d * s * 0.5 * DT, d * c * 0.5 * DT, DT, 0, 1];
    const FP = new Float64Array(25), out = new Float64Array(25);
    for (let i = 0; i < N; i++) for (let j = 0; j < N; j++) { let v = 0; for (let k = 0; k < N; k++) v += F[i * N + k] * P[k * N + j]; FP[i * N + j] = v; }
    for (let i = 0; i < N; i++) for (let j = 0; j < N; j++) { let v = 0; for (let k = 0; k < N; k++) v += FP[i * N + k] * F[j * N + k]; out[i * N + j] = v + g0[i] * g0[j] * this.q[0] + g1[i] * g1[j] * this.q[1]; }
    out[0] += this.noise.q_position_floor_m2; out[6] += this.noise.q_position_floor_m2; out[12] += this.noise.q_heading_floor_rad2;
    this.P = out;
    x[0] += d * c; x[1] += d * s; x[2] = wrap(x[2] + w * DT); x[3] = ev; x[4] = ew;
    this.v = vCmd; this.w = wCmd;
  }

  R(sensor) { return this.base[sensor] * this.scales[sensor]; }

  scalar(z, h, H, r) {
    const { P, x } = this, PH = new Float64Array(N);
    for (let i = 0; i < N; i++) for (let j = 0; j < N; j++) PH[i] += P[i * N + j] * H[j];
    let S = r; for (let i = 0; i < N; i++) S += H[i] * PH[i];
    const y = z - h;
    for (let i = 0; i < N; i++) x[i] += PH[i] * y / S;
    for (let i = 0; i < N; i++) for (let j = 0; j < N; j++) P[i * N + j] -= PH[i] * PH[j] / S;
    for (let i = 0; i < N; i++) for (let j = 0; j < i; j++) P[i * N + j] = P[j * N + i] = 0.5 * (P[i * N + j] + P[j * N + i]);
    x[2] = wrap(x[2]);
  }

  before() {}
  adapt(sensor) { return [this.R(sensor), this.R(sensor)]; }

  step(m) {
    const { x } = this;
    this.predict(m.v, m.w);
    this.before(m);
    let y = m.encoder - (m.v + x[3]) * DT;
    this.scalar(m.encoder, (m.v + x[3]) * DT, [0, 0, 0, DT, 0], this.adapt(0, [y], [this.P[18] * DT * DT])[0]);
    y = m.gyro - (m.w + x[4]);
    this.scalar(m.gyro, m.w + x[4], [0, 0, 0, 0, 1], this.adapt(1, [y], [this.P[24]])[0]);
    this.used = { us: false, cam: false };
    if (m.usOk) {
      const g = forwardRange(x[0], x[1], x[2]);
      if (g.valid) {
        let h = 0; for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) h += g.jac[i] * this.P[i * N + j] * g.jac[j];
        this.scalar(m.us, g.r, [...g.jac, 0, 0], this.adapt(2, [m.us - g.r], [h])[0]);
        this.used.us = true;
      }
    }
    if (m.camOk) {
      const [rx, ry] = this.adapt(3, [m.cx - x[0], m.cy - x[1]], [this.P[0], this.P[6]]);
      this.scalar(m.cx, x[0], [1, 0, 0, 0, 0], rx);
      this.scalar(m.cy, x[1], [0, 1, 0, 0, 0], ry);
      this.used.cam = true;
    }
  }
}

export class AdaptiveEKF extends EKF {
  constructor(noise, initial) { super(noise, initial); this.state = this.base.map((b, i) => (i === 3 ? [b, b] : [b])); }
  adapt(sensor, y, hph) {
    const b = this.base[sensor];
    this.state[sensor] = this.state[sensor].map((r, i) => clamp(0.92 * r + 0.08 * (y[i] ** 2 - hph[i]), 0.2 * b, 20 * b));
    this.scales[sensor] = this.state[sensor].reduce((a, v) => a + v, 0) / this.state[sensor].length / b;
    return this.state[sensor];
  }
}

export class Features {
  constructor(norm) { this.norm = norm; this.enc = []; this.imu = []; }
  compute(m, x, P) {
    const e = m.encoder - m.v * DT, g = m.gyro - m.w, ms = (a) => a.reduce((s, v) => s + v * v, 0) / a.length;
    this.enc.push(e); this.imu.push(g);
    if (this.enc.length > WINDOW) { this.enc.shift(); this.imu.shift(); }
    let us = 0, usable = 0;
    if (m.usOk) { const r = forwardRange(x[0], x[1], x[2]); if (r.valid) { us = Math.abs(m.us - r.r); usable = 1; } }
    return [
      Math.abs(e), Math.abs(g), us, m.camOk ? Math.abs(m.cx - x[0]) : 0, m.camOk ? Math.abs(m.cy - x[1]) : 0, m.camOk ? 1 : 0,
      Math.abs(m.v), Math.sqrt(Math.max(P[0] + P[6], 0)), clamp(m.features / CAMERA.max, 0, 1), usable, ms(this.enc), ms(this.imu),
    ];
  }
  normalize(raw) { const { mean, scale, clip } = this.norm; return raw.map((v, i) => clamp((v - mean[i]) / scale[i], -clip, clip)); }
}

export function forward(layers, input) {
  let h = input;
  layers.forEach(({ weight, bias }, k) => {
    h = weight.map((row, i) => { let s = bias[i]; for (let j = 0; j < row.length; j++) s += row[j] * h[j]; return k < layers.length - 1 ? Math.max(0, s) : s; });
  });
  return h;
}

export class NetworkEKF extends EKF {
  constructor(noise, initial, net, norm) { super(noise, initial); this.net = net; this.features = new Features(norm); }
  before(m) {
    const out = forward(this.net.layers, this.features.normalize(this.features.compute(m, this.x, this.P)));
    this.scales = this.net.kind === 'grade'
      ? out.map((v) => Math.min(1 / Math.max(1 / (1 + Math.exp(-v)), 1e-3), 50))
      : out.map((v) => Math.exp(clamp(v, this.net.min, this.net.max)));
  }
}

export class TunedEKF extends EKF {
  constructor(noise, initial, scales) { super(noise, initial); this.scales = scales.slice(); }
}

export const METHODS = ['dead_reckoning', 'ekf', 'adaptive_ekf', 'ml_adaptive', 'ekf_tuned', 'filter_trained'];

export function makeFilter(method, model, initial) {
  const { noise, normalizer } = model;
  if (method === 'dead_reckoning') return new DeadReckoning(initial);
  if (method === 'ekf') return new EKF(noise, initial);
  if (method === 'adaptive_ekf') return new AdaptiveEKF(noise, initial);
  if (method === 'ml_adaptive') return new NetworkEKF(noise, initial, model.graded, normalizer);
  if (method === 'ekf_tuned') return new TunedEKF(noise, initial, model.tuned);
  if (method === 'filter_trained') return new NetworkEKF(noise, initial, model.steered, normalizer);
  throw new Error(`unknown method ${method}`);
}
