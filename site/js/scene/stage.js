import * as T from '../../vendor/three.min.js';
import { clamp, lerp } from '../core/world.js';

export const U = 24;
export const DEG = Math.PI / 180;
export const at = (x, y, up = 0) => new T.Vector3((x - 3) * U, up * U, -(y - 3) * U);
export const calm = matchMedia('(prefers-reduced-motion: reduce)').matches;

function studio(renderer) {
  const s = new T.Scene();
  s.background = new T.Color(0x8a9391);
  const panel = (w, h, x, y, z, v, c = 0xffffff) => {
    const m = new T.Mesh(new T.PlaneGeometry(w, h), new T.MeshBasicMaterial({ color: new T.Color(c).multiplyScalar(v), side: T.DoubleSide }));
    m.position.set(x, y, z); m.lookAt(0, 0, 0); s.add(m);
  };
  panel(9, 5, 0, 8, -3, 7);
  panel(4, 7, -9, 4, 3, 3.4, 0xf1f6ff);
  panel(4, 7, 9, 3, 1, 2.6, 0xfff2e0);
  panel(12, 2, 0, 1.5, 10, 1.5);
  const floor = new T.Mesh(new T.PlaneGeometry(40, 40), new T.MeshBasicMaterial({ color: 0x64706b }));
  floor.rotation.x = -Math.PI / 2; floor.position.y = -2; s.add(floor);
  const pm = new T.PMREMGenerator(renderer), rt = pm.fromScene(s, 0.035);
  pm.dispose();
  return rt.texture;
}

export class Stage {
  constructor(canvas, view) {
    this.canvas = canvas;
    const r = this.renderer = new T.WebGLRenderer({ canvas, antialias: true, alpha: true, powerPreference: 'high-performance' });
    r.outputColorSpace = T.SRGBColorSpace;
    r.toneMapping = T.NeutralToneMapping;
    r.shadowMap.enabled = true;
    r.shadowMap.type = T.PCFShadowMap;
    this.ratio = Math.min(devicePixelRatio || 1, 2);
    this.scene = new T.Scene();
    this.scene.environment = studio(r);
    this.camera = new T.PerspectiveCamera(30, 1, 1, 4000);
    this.insets = { l: 0, t: 0, r: 0, b: 0 };
    this.view = { ...view };
    this.goal = { ...view };
    this.updaters = new Set();
    this.dirty = true;
    this.slow = 0;
    this.level = 1;
    this.speed = 7;
    const key = this.key = new T.DirectionalLight(0xffffff, 2.5);
    key.castShadow = true;
    key.shadow.mapSize.set(2048, 2048);
    key.shadow.bias = -0.0004; key.shadow.normalBias = 0.05; key.shadow.radius = 5;
    this.fill = new T.DirectionalLight(0xdde9ff, 0.5);
    this.fill.position.set(90, 70, 90);
    this.hemi = new T.HemisphereLight(0xffffff, 0x5d6b66, 0.5);
    this.scene.add(key, key.target, this.fill, this.hemi);
    this.setLight(1);
    this.resize();
    new ResizeObserver(() => { this.resize(); this.dirty = true; }).observe(canvas.parentElement);
    this.last = performance.now();
    this.loop = this.loop.bind(this);
    requestAnimationFrame(this.loop);
  }

  setLight(k) {
    if (Math.abs(k - this.level) < 0.002 && this.lit) return;
    this.lit = true; this.level = k;
    this.key.intensity = lerp(0.05, 2.5, k);
    this.fill.intensity = lerp(0.1, 0.5, k);
    this.hemi.intensity = lerp(0.1, 0.5, k);
    this.scene.environmentIntensity = lerp(0.075, 0.68, k);
    this.dirty = true;
  }

  resize() {
    const el = this.canvas.parentElement;
    this.w = Math.max(1, el.clientWidth); this.h = Math.max(1, el.clientHeight);
    this.renderer.setPixelRatio(this.ratio);
    this.renderer.setSize(this.w, this.h, false);
    this.camera.aspect = this.w / this.h;
  }

  free() {
    const { l, t, r, b } = this.insets;
    return { w: Math.max(120, this.w - l - r), h: Math.max(120, this.h - t - b), cx: l + (this.w - l - r) / 2, cy: t + (this.h - t - b) / 2 };
  }

  place() {
    const v = this.view, f = this.free(), cam = this.camera, span = v.span * U;
    cam.fov = v.fov;
    const d = span * this.h / Math.min(f.h, f.w) / (2 * Math.tan(v.fov * DEG / 2)), a = v.az * DEG, p = Math.max(0.01, v.pol) * DEG;
    const target = at(v.x, v.y, v.up);
    cam.position.set(target.x - Math.sin(a) * Math.sin(p) * d, target.y + Math.cos(p) * d, target.z + Math.cos(a) * Math.sin(p) * d);
    cam.up.set(v.pol < 3 ? Math.sin(a) : 0, v.pol < 3 ? 0 : 1, v.pol < 3 ? -Math.cos(a) : 0);
    cam.lookAt(target);
    cam.near = Math.max(0.5, d * 0.12); cam.far = d + 900;
    cam.setViewOffset(this.w, this.h, this.w / 2 - f.cx, this.h / 2 - f.cy, this.w, this.h);
    cam.updateProjectionMatrix(); cam.updateMatrixWorld();
    const reach = clamp(span * 1.15, 16, 150), k = this.key, c = k.shadow.camera;
    if (Math.abs(c.right - reach) > 0.5) { c.left = -reach; c.right = reach; c.top = reach; c.bottom = -reach; c.near = 20; c.far = 420; c.updateProjectionMatrix(); }
    const s = reach >= 100 ? new T.Vector3() : target;
    k.target.position.set(s.x, 0, s.z); k.position.set(s.x - 96, 168, s.z + 40);
  }

  ease(dt) {
    const v = this.view, g = this.goal, k = calm ? 1 : 1 - Math.exp(-dt * this.speed);
    let moving = false;
    for (const key of ['az', 'pol', 'x', 'y', 'up']) { const d = g[key] - v[key]; if (Math.abs(d) > 0.0006) { v[key] += d * k; moving = true; } else v[key] = g[key]; }
    for (const key of ['span', 'fov']) { const d = Math.log(g[key] / v[key]); if (Math.abs(d) > 0.0004) { v[key] *= Math.exp(d * k); moving = true; } else v[key] = g[key]; }
    return moving;
  }

  onFrame(fn) { this.updaters.add(fn); }

  loop(now) {
    requestAnimationFrame(this.loop);
    const dt = Math.min(0.1, (now - this.last) / 1000);
    this.last = now;
    let busy = false;
    for (const fn of this.updaters) busy = fn(dt, now) || busy;
    if (this.paused) return;
    const moving = this.ease(dt);
    if (!(busy || moving || this.dirty)) return;
    this.dirty = false;
    this.place();
    this.renderer.render(this.scene, this.camera);
    if (!document.hidden && dt < 0.1) {
      this.slow = this.slow * 0.96 + (dt > 0.03 ? 0.04 : 0);
      if (this.slow > 0.7 && this.ratio > 0.8) { this.ratio = Math.max(0.8, this.ratio * 0.8); this.slow = 0; this.resize(); }
    }
  }

  project(x, y, up = 0) {
    const v = at(x, y, up).project(this.camera);
    return { x: (v.x + 1) / 2 * this.w, y: (1 - v.y) / 2 * this.h, visible: v.z < 1 };
  }

  pick(clientX, clientY) {
    const b = this.canvas.getBoundingClientRect(), ray = new T.Raycaster();
    this.place();
    ray.setFromCamera(new T.Vector2((clientX - b.left) / b.width * 2 - 1, 1 - (clientY - b.top) / b.height * 2), this.camera);
    const hit = ray.ray.intersectPlane(new T.Plane(new T.Vector3(0, 1, 0), 0), new T.Vector3());
    return hit && Math.hypot(hit.x, hit.z) < 14 * U ? { x: hit.x / U + 3, y: 3 - hit.z / U } : null;
  }
}
