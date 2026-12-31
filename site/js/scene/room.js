import * as T from '../../vendor/three.min.js';
import { U, at } from './stage.js';
import { lerp } from '../core/world.js';
import { plastic, metal, box, cyl, mesh, canvas, texture, seeded, glow } from './materials.js';

const SIZE = 6 * U, WALL = 0.36 * U, THICK = 0.06 * U;

function mat() {
  const px = 3072, c = canvas(px), g = c.getContext('2d'), k = px / 6, rnd = seeded(11);
  g.fillStyle = '#0c4a3a'; g.fillRect(0, 0, px, px);
  for (let i = 0; i < 60000; i++) { g.fillStyle = rnd() > 0.5 ? 'rgba(255,255,255,.022)' : 'rgba(0,20,14,.05)'; const s = 1 + rnd() * 2.4; g.fillRect(rnd() * px, rnd() * px, s, s); }
  for (let i = 0; i < 46; i++) { const x = rnd() * px, y = rnd() * px, a = rnd() * 7, l = 60 + rnd() * 300; g.strokeStyle = 'rgba(255,255,255,.035)'; g.lineWidth = 1.2; g.beginPath(); g.moveTo(x, y); g.lineTo(x + Math.cos(a) * l, y + Math.sin(a) * l); g.stroke(); }
  const line = '206,236,190';
  for (let i = 1; i < 60; i++) {
    if (i % 10 === 0) continue;
    g.strokeStyle = `rgba(${line},${i % 5 ? 0.1 : 0.2})`; g.lineWidth = i % 5 ? 1.5 : 2;
    const p = i * k / 10; g.beginPath(); g.moveTo(p, 0); g.lineTo(p, px); g.moveTo(0, p); g.lineTo(px, p); g.stroke();
  }
  g.strokeStyle = `rgba(${line},.5)`; g.lineWidth = 4.5;
  for (let i = 1; i < 6; i++) { const p = i * k; g.beginPath(); g.moveTo(p, 0); g.lineTo(p, px); g.moveTo(0, p); g.lineTo(px, p); g.stroke(); }
  g.fillStyle = `rgba(${line},.85)`; g.font = '600 74px Gabarito, sans-serif'; g.textBaseline = 'middle';
  for (let i = 1; i < 6; i++) {
    g.textAlign = 'left'; g.fillText(`${i} m`, i * k + 20, px - 150); g.fillText(`${i} m`, 110, px - i * k - 48);
    g.save(); g.translate(i * k - 20, 150); g.rotate(Math.PI); g.fillText(`${i} m`, 0, 0); g.restore();
    g.save(); g.translate(px - 110, px - i * k + 48); g.rotate(Math.PI); g.fillText(`${i} m`, 0, 0); g.restore();
  }
  const e = 0.3 * k;
  for (const [x0, y0, x1, y1] of [[0, 0, e, 0], [px, 0, px - e, 0], [0, 0, 0, e], [0, px, 0, px - e]]) {
    const q = g.createLinearGradient(x0, y0, x1, y1); q.addColorStop(0, 'rgba(0,16,10,.4)'); q.addColorStop(1, 'rgba(0,16,10,0)'); g.fillStyle = q; g.fillRect(0, 0, px, px);
  }
  return texture(c, 16);
}

function ply(edge = false) {
  const c = canvas(1024, 256), g = c.getContext('2d'), rnd = seeded(edge ? 5 : 3);
  if (edge) {
    for (let i = 0; i < 9; i++) { g.fillStyle = i % 2 ? '#a9804f' : '#e6cc9f'; g.fillRect(0, i * 256 / 9, 1024, 256 / 9 + 1); }
    for (let i = 0; i < 1400; i++) { g.fillStyle = `rgba(80,48,18,${rnd() * 0.12})`; g.fillRect(rnd() * 1024, rnd() * 256, 3 + rnd() * 22, 1.5); }
  } else {
    g.fillStyle = '#e3c897'; g.fillRect(0, 0, 1024, 256);
    for (let i = 0; i < 150; i++) {
      const y = rnd() * 256, a = 3 + rnd() * 9; g.strokeStyle = `rgba(140,92,40,${0.05 + rnd() * 0.12})`; g.lineWidth = 0.6 + rnd() * 2; g.beginPath();
      for (let x = 0; x <= 1024; x += 32) g.lineTo(x, y + Math.sin(x / 210 + i) * a); g.stroke();
    }
  }
  const t = texture(c); t.wrapS = t.wrapT = T.RepeatWrapping; return t;
}

function tag(id) {
  const c = canvas(256), g = c.getContext('2d'), rnd = seeded(id * 7919 + 13), s = 256 / 10;
  g.fillStyle = '#f7f7f4'; g.fillRect(0, 0, 256, 256); g.fillStyle = '#131715'; g.fillRect(s, s, 8 * s, 8 * s);
  g.fillStyle = '#f7f7f4'; for (let i = 0; i < 6; i++) for (let j = 0; j < 6; j++) if (rnd() > 0.52) g.fillRect((2 + i) * s, (2 + j) * s, s + 0.6, s + 0.6);
  return texture(c);
}

function wall(side) {
  const w = new T.Group(), L = SIZE + THICK * 2, white = plastic('#f1f0ea', 0.7);
  const birch = ply(); birch.repeat.set(6, 0.5); const cap = ply(true); cap.repeat.set(8, 1);
  const outer = new T.MeshStandardMaterial({ map: birch, roughness: 0.62 }), top = new T.MeshStandardMaterial({ map: cap, roughness: 0.55 });
  const m = new T.Mesh(new T.BoxGeometry(L, WALL, THICK), [outer, outer, top, outer, outer, white]);
  m.position.set(0, WALL / 2, 0); m.castShadow = m.receiveShadow = true; w.add(m);
  for (let i = 0; i < 5; i++) {
    const size = 0.215 * U, p = mesh(new T.PlaneGeometry(size, size), new T.MeshStandardMaterial({ map: tag(side * 5 + i + 1), roughness: 0.75 }), (-2.4 + i * 1.2) * U, WALL * 0.52, -THICK / 2 - 0.03, false);
    p.rotation.y = Math.PI; w.add(p);
  }
  for (let i = 0; i < 4; i++) {
    const s = new T.Shape(); s.moveTo(0, 0); s.lineTo(0.17 * U, 0); s.lineTo(0, 0.27 * U);
    const b = mesh(new T.ExtrudeGeometry(s, { depth: 0.35, bevelEnabled: false }), outer, (-2.25 + i * 1.5) * U, 0, THICK / 2); b.rotation.y = -Math.PI / 2; w.add(b);
  }
  const a = side * Math.PI / 2, d = SIZE / 2 + THICK / 2;
  w.position.set(Math.sin(a) * d, 0, Math.cos(a) * d); w.rotation.y = a;
  return w;
}

function lamp(x, z, lamps) {
  const g = new T.Group(), dark = plastic('#23282a', 0.5), H = 1.62 * U;
  g.add(mesh(cyl(0.28, 0.28, H, 14), dark, 0, H / 2));
  for (let i = 0; i < 3; i++) { const a = i * 2.094 + 0.5, l = mesh(cyl(0.2, 0.2, 9.4, 10), dark, Math.sin(a) * 2.7, 2.9, Math.cos(a) * 2.7); l.rotation.set(Math.cos(a) * -0.76, 0, Math.sin(a) * 0.76); g.add(l); }
  const head = new T.Group(); head.position.set(0, H, 0);
  head.add(mesh(box(11.5, 7.4, 1.1, 0.3), dark, 0, 0, 0));
  const face = new T.Mesh(new T.PlaneGeometry(10.5, 6.4), glow('#fff6e4')); face.position.z = 0.57; head.add(face);
  for (const s of [-1, 1]) { const f = mesh(box(11.3, 3.2, 0.16), dark, 0, s * 4.7, 1.2); f.rotation.x = s * 0.9; head.add(f); }
  g.add(head); g.position.set(x, 0, z); g.traverse((o) => { o.castShadow = false; });
  head.lookAt(0, -H * 0.2, 0);
  lamps.push(face.material);
  return g;
}

export function landmarks() {
  const pts = [], rnd = seeded(77);
  for (let s = 0; s < 4; s++) for (let i = 0; i < 5; i++) for (let j = 0; j < 8; j++) {
    const along = -2.4 + i * 1.2 + (rnd() - 0.5) * 0.17, up = 0.36 * 0.52 + (rnd() - 0.5) * 0.17;
    pts.push(s === 0 ? { x: 3 + along, y: 0.01, up } : s === 1 ? { x: 5.99, y: 3 + along, up } : s === 2 ? { x: 3 - along, y: 5.99, up } : { x: 0.01, y: 3 - along, up });
  }
  for (let i = pts.length - 1; i > 0; i--) { const j = Math.floor(rnd() * (i + 1)); [pts[i], pts[j]] = [pts[j], pts[i]]; }
  return pts;
}

export class Room {
  constructor({ lamps = true } = {}) {
    this.group = new T.Group();
    this.lamps = [];
    const floor = new T.Mesh(new T.PlaneGeometry(SIZE, SIZE), new T.MeshStandardMaterial({ map: mat(), roughness: 0.78 }));
    floor.rotation.x = -Math.PI / 2; floor.receiveShadow = true; this.group.add(floor);
    const slab = mesh(box(SIZE + THICK * 2, 1.1, SIZE + THICK * 2), plastic('#26302c', 0.7), 0, -0.58, 0); this.group.add(slab);
    for (let s = 0; s < 4; s++) this.group.add(wall(s));
    if (lamps) this.group.add(lamp(-3.55 * U, -3.55 * U, this.lamps), lamp(3.55 * U, -3.55 * U, this.lamps));
    const ground = new T.Mesh(new T.PlaneGeometry(1400, 1400), new T.ShadowMaterial({ opacity: 0.2, depthWrite: false }));
    ground.rotation.x = -Math.PI / 2; ground.position.y = -1.14; ground.receiveShadow = true; this.group.add(ground);
    const c = canvas(512), g = c.getContext('2d'); g.filter = 'blur(26px)'; g.fillStyle = 'rgba(12,28,22,.62)'; g.fillRect(100, 100, 312, 312);
    const soft = new T.Mesh(new T.PlaneGeometry(SIZE * 1.72, SIZE * 1.72), new T.MeshBasicMaterial({ map: texture(c), transparent: true, depthWrite: false }));
    soft.rotation.x = -Math.PI / 2; soft.position.y = -1.13; soft.renderOrder = -1; ground.renderOrder = -2; this.group.add(soft);
  }
  setLight(k) { for (const m of this.lamps) m.color.set('#fff6e4').multiplyScalar(lerp(0.05, 1.5, k)); }
}
export { at };
