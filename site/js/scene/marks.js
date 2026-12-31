import * as T from '../../vendor/three.min.js';
import { U, at } from './stage.js';
import { flat } from './materials.js';

export class Trail {
  constructor(color, { width = 0.02, max = 700, lift = 0.09, opacity = 1, order = 3 } = {}) {
    this.max = max; this.width = width * U; this.lift = lift;
    const g = this.geo = new T.BufferGeometry(), idx = [];
    this.pos = new Float32Array(max * 6);
    for (let i = 1; i < max; i++) { const a = i * 2; idx.push(a - 2, a - 1, a, a, a - 1, a + 1); }
    g.setAttribute('position', new T.BufferAttribute(this.pos, 3)); g.setIndex(idx); g.setDrawRange(0, 0);
    this.mesh = new T.Mesh(g, flat(color, opacity)); this.mesh.frustumCulled = false; this.mesh.renderOrder = order;
  }
  set(points, count = points.length, start = 0) {
    const pts = []; let last = null;
    for (let i = Math.max(0, start); i < count; i++) { const p = points[i]; if (last && i < count - 1 && Math.hypot(p[0] - last[0], p[1] - last[1]) < 0.012) continue; pts.push(p); last = p; }
    const n = Math.min(this.max, pts.length), off = pts.length - n, w = this.width / 2;
    for (let i = 0; i < n; i++) {
      const p = pts[off + i], a = pts[off + Math.max(0, i - 1)], b = pts[off + Math.min(n - 1, i + 1)];
      let dx = b[0] - a[0], dy = b[1] - a[1]; const l = Math.hypot(dx, dy) || 1; dx /= l; dy /= l;
      const x = (p[0] - 3) * U, z = -(p[1] - 3) * U;
      this.pos.set([x - dy * w, this.lift, z - dx * w, x + dy * w, this.lift, z + dx * w], i * 6);
    }
    this.geo.attributes.position.needsUpdate = true;
    this.geo.setDrawRange(0, Math.max(0, n - 1) * 6);
  }
}

export class Beam {
  constructor(color = '#bff4ff') {
    this.uniforms = { time: { value: 0 }, range: { value: 1 }, tint: { value: new T.Color(color) }, alpha: { value: 1 } };
    const g = new T.CircleGeometry(1, 48, -0.2, 0.4).rotateX(-Math.PI / 2);
    this.mesh = new T.Mesh(g, new T.ShaderMaterial({
      transparent: true, depthWrite: false, side: T.DoubleSide, uniforms: this.uniforms,
      vertexShader: 'varying vec2 p; void main(){ p = position.xz; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.); }',
      fragmentShader: 'varying vec2 p; uniform float time, range, alpha; uniform vec3 tint; void main(){ float r = length(p), a = abs(atan(p.y, p.x)); float w = fract(r * range * 3.4 - time * 2.1); float band = smoothstep(.0, .12, w) * smoothstep(.5, .16, w); float edge = smoothstep(.2, .13, a); gl_FragColor = vec4(tint, alpha * edge * (.10 + .75 * band) * smoothstep(0., .04, r)); }',
    }));
    this.mesh.renderOrder = 14;
    this.dot = new T.Mesh(new T.RingGeometry(0.5, 0.85, 28), flat(color)); this.dot.renderOrder = 15;
    this.group = new T.Group(); this.group.add(this.mesh, this.dot);
  }
  update(pose, range, ok, time, sonar) {
    this.group.visible = ok; if (!ok) return;
    const c = Math.cos(pose[2]), s = Math.sin(pose[2]), l = Math.max(0.05, range - sonar.forward);
    this.mesh.position.copy(at(pose[0] + c * sonar.forward, pose[1] + s * sonar.forward, sonar.up)); this.mesh.rotation.y = pose[2]; this.mesh.scale.set(l * U, 1, l * U);
    this.uniforms.range.value = l; this.uniforms.time.value = time;
    this.dot.position.copy(at(pose[0] + c * (range - 0.02), pose[1] + s * (range - 0.02), sonar.up)); this.dot.rotation.y = pose[2] + Math.PI / 2;
  }
}

export class Sight {
  constructor(points, color = '#ffe07a') {
    this.points = points; this.max = 44; this.group = new T.Group();
    this.pos = new Float32Array(this.max * 6); const g = new T.BufferGeometry(); g.setAttribute('position', new T.BufferAttribute(this.pos, 3));
    this.lines = new T.LineSegments(g, new T.LineBasicMaterial({ color, transparent: true, opacity: 0.42, toneMapped: false, depthWrite: false })); this.lines.frustumCulled = false;
    this.dots = new T.InstancedMesh(new T.SphereGeometry(0.34, 10, 8), new T.MeshBasicMaterial({ color, toneMapped: false }), this.max); this.dots.frustumCulled = false;
    this.group.add(this.lines, this.dots); this.o = new T.Object3D();
  }
  update(pose, features, lens) {
    const share = features / 150, c = Math.cos(pose[2]), s = Math.sin(pose[2]);
    const from = at(pose[0] + c * lens.forward, pose[1] + s * lens.forward, lens.up); let n = 0;
    if (features >= 10) for (let i = 0; i < this.points.length && n < this.max; i++) {
      const p = this.points[i]; if (i / this.points.length > share) break;
      const a = Math.atan2(p.y - pose[1], p.x - pose[0]) - pose[2], d = Math.atan2(Math.sin(a), Math.cos(a)); if (Math.abs(d) > 1.05) continue;
      const q = at(p.x, p.y, p.up); this.pos.set([from.x, from.y, from.z, q.x, q.y, q.z], n * 6);
      this.o.position.copy(q); this.o.updateMatrix(); this.dots.setMatrixAt(n, this.o.matrix); n += 1;
    }
    this.lines.geometry.attributes.position.needsUpdate = true; this.lines.geometry.setDrawRange(0, n * 2);
    this.dots.count = n; this.dots.instanceMatrix.needsUpdate = true;
  }
}

export class Dots {
  constructor(count, color, radius = 0.012, { lift = 0.2, opacity = 1, over = false } = {}) {
    this.count = count; this.lift = lift;
    this.mesh = new T.InstancedMesh(new T.CircleGeometry(radius * U, 14).rotateX(-Math.PI / 2), flat(color, opacity, over), count);
    this.mesh.frustumCulled = false; this.mesh.renderOrder = over ? 20 : 8; this.o = new T.Object3D();
  }
  set(list, n = Math.min(list.length, this.count)) {
    for (let i = 0; i < n; i++) { const p = list[i]; this.o.position.set((p[0] - 3) * U, this.lift + i * 0.00004, -(p[1] - 3) * U); this.o.updateMatrix(); this.mesh.setMatrixAt(i, this.o.matrix); }
    this.mesh.count = n; this.mesh.instanceMatrix.needsUpdate = true;
  }
}
