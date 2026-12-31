import * as T from '../../vendor/three.min.js';
import { U, at } from './stage.js';
import { plastic, metal, gloss, box, cyl, mesh, canvas, texture, glow, flat } from './materials.js';

const CM = U / 100, R = 6.4;

function plate(w, d, r, th, holes = []) {
  const s = new T.Shape(), x = w / 2, y = d / 2;
  s.moveTo(-x + r, -y); s.lineTo(x - r, -y); s.quadraticCurveTo(x, -y, x, -y + r); s.lineTo(x, y - r); s.quadraticCurveTo(x, y, x - r, y);
  s.lineTo(-x + r, y); s.quadraticCurveTo(-x, y, -x, y - r); s.lineTo(-x, -y + r); s.quadraticCurveTo(-x, -y, -x + r, -y);
  for (const [hx, hy, l, rad] of holes) { const p = new T.Path(); p.moveTo(hx - l, hy - rad); p.lineTo(hx + l, hy - rad); p.absarc(hx + l, hy, rad, -Math.PI / 2, Math.PI / 2, false); p.lineTo(hx - l, hy + rad); p.absarc(hx - l, hy, rad, Math.PI / 2, Math.PI * 1.5, false); s.holes.push(p); }
  const g = new T.ExtrudeGeometry(s, { depth: th - 0.16, bevelEnabled: true, bevelSize: 0.08, bevelThickness: 0.08, bevelSegments: 2, curveSegments: 10 });
  g.rotateX(-Math.PI / 2); return g;
}

function slotted(radius, slots) {
  const s = new T.Shape(); s.absarc(0, 0, radius, 0, 7, false);
  for (let i = 0; i < slots; i++) { const a = i / slots * Math.PI * 2, w = Math.PI / slots * 0.52, p = new T.Path(); p.absarc(0, 0, radius * 0.92, a - w, a + w, false); p.absarc(0, 0, radius * 0.58, a + w, a - w, true); p.closePath(); s.holes.push(p); }
  return new T.ExtrudeGeometry(s, { depth: 0.16, bevelEnabled: false, curveSegments: 40 });
}

function wheel() {
  const g = new T.Group(), hub = plastic('#ffc51f', 0.42), tyre = plastic('#17191a', 0.88);
  const profile = [[R - 1.15, -1.35], [R - 0.2, -1.35], [R, -1.05], [R, 1.05], [R - 0.2, 1.35], [R - 1.15, 1.35], [R - 1.15, -1.35]].map(([x, y]) => new T.Vector2(x, y));
  const t = mesh(new T.LatheGeometry(profile, 56), tyre); t.rotation.x = Math.PI / 2; g.add(t);
  const lug = new T.InstancedMesh(new T.BoxGeometry(0.34, 1.1, 0.95), tyre, 64), o = new T.Object3D();
  for (let i = 0; i < 64; i++) { const a = Math.floor(i / 2) / 32 * Math.PI * 2 + (i % 2) * 0.09; o.position.set(Math.cos(a) * R, Math.sin(a) * R, i % 2 ? 0.62 : -0.62); o.rotation.set(0, 0, a - Math.PI / 2); o.scale.set(1, 0.32, 1); o.updateMatrix(); lug.setMatrixAt(i, o.matrix); }
  lug.castShadow = true; g.add(lug);
  const rim = mesh(cyl(R - 1.1, R - 1.1, 2.2, 48, true), new T.MeshStandardMaterial({ color: '#ffc51f', roughness: 0.42, side: T.DoubleSide })); rim.rotation.x = Math.PI / 2; g.add(rim);
  for (let i = 0; i < 5; i++) { const a = i / 5 * Math.PI * 2, s = mesh(box(R - 1.5, 1.05, 0.8, 0.2), hub, Math.cos(a) * (R - 1.2) / 2, Math.sin(a) * (R - 1.2) / 2, 0.35); s.rotation.z = a; g.add(s); }
  const c = mesh(cyl(1.35, 1.35, 2.3, 24), hub); c.rotation.x = Math.PI / 2; g.add(c);
  const screw = mesh(cyl(0.42, 0.42, 2.5, 6), metal('#8f969a')); screw.rotation.x = Math.PI / 2; g.add(screw);
  return g;
}

function board() {
  const c = canvas(768, 512), g = c.getContext('2d');
  g.fillStyle = '#14508c'; g.fillRect(0, 0, 768, 512); g.strokeStyle = 'rgba(120,190,240,.35)'; g.lineWidth = 3;
  for (let i = 0; i < 34; i++) { const y = 26 + i * 14; g.beginPath(); g.moveTo(30 + (i * 53) % 260, y); g.lineTo(300 + (i * 71) % 200, y); g.lineTo(330 + (i * 71) % 200, y + 30); g.lineTo(740, y + 30); g.stroke(); }
  g.fillStyle = '#dfe9f0'; g.font = '600 26px Figtree, sans-serif'; g.fillText('CONTROLLER', 500, 480);
  return new T.MeshStandardMaterial({ map: texture(c), roughness: 0.38 });
}

function wire(a, b, lift, color) {
  const m = a.clone().lerp(b, 0.5); m.y += lift;
  const curve = new T.CatmullRomCurve3([a, a.clone().add(new T.Vector3(0, lift * 0.55, 0)), m, b.clone().add(new T.Vector3(0, lift * 0.55, 0)), b]);
  return mesh(new T.TubeGeometry(curve, 26, 0.16, 8), plastic(color, 0.5));
}

export class Robot {
  constructor() {
    this.group = new T.Group();
    const g = this.body = new T.Group(); g.scale.setScalar(CM); this.group.add(g);
    const white = plastic('#f4f3ee', 0.5), black = plastic('#1b1f20', 0.55), brass = metal('#d9ac52', 0.28), yellow = plastic('#ffc51f', 0.45), pin = metal('#e2bd62', 0.3);
    const deckLow = 7.6, deck = 14.2;

    g.add(mesh(plate(29, 17, 2.6, 0.6, [[-6, 5.6, 3, 0.35], [-6, -5.6, 3, 0.35], [10, 0, 0.1, 1.2]]), plastic('#23292a', 0.5), 0, deckLow));
    g.add(mesh(plate(26, 16.4, 2.6, 0.6, [[-10.4, 0, 0.1, 0.9], [9.6, 6, 1.2, 0.32], [9.6, -6, 1.2, 0.32], [-3, 7, 2.6, 0.32], [-3, -7, 2.6, 0.32]]), white, 0, deck));
    for (const [x, z] of [[11, 6.6], [11, -6.6], [-11, 6.6], [-11, -6.6]]) { g.add(mesh(cyl(0.42, 0.42, deck - deckLow - 0.6, 6), brass, x, (deck + deckLow + 0.6) / 2, z), mesh(cyl(0.55, 0.55, 0.3, 16), metal('#aeb4b7'), x, deck + 0.75, z)); }

    this.wheels = []; this.discs = [];
    for (const s of [-1, 1]) {
      const w = wheel(); w.position.set(2.5, R, s * 12.9); if (s < 0) w.rotation.y = Math.PI; const spin = new T.Group(); spin.position.copy(w.position); w.position.set(0, 0, 0); spin.add(w); g.add(spin); this.wheels.push(spin);
      g.add(mesh(box(7, 2.3, 2.2, 0.35), yellow, 0.4, R, s * 7.2), mesh(cyl(0.95, 0.95, 2.4, 20), metal('#b9bec1'), -4.2, R, s * 7.2)); g.children.at(-1).rotation.z = Math.PI / 2;
      const axle = mesh(cyl(0.3, 0.3, 5.4, 10), metal('#a5abae'), 2.5, R, s * 10.2); axle.rotation.x = Math.PI / 2; g.add(axle);
      const d = mesh(slotted(4.7, 20), plastic('#f0efe9', 0.5), 2.5, R, s * 10.1 - 0.08); g.add(d); this.discs.push(d);
      g.add(mesh(box(1.5, 1.7, 0.35, 0.08), black, 2.5, R + 4.5, s * 10.1 - 0.5), mesh(box(1.5, 1.7, 0.35, 0.08), black, 2.5, R + 4.5, s * 10.1 + 0.5), mesh(box(1.5, 0.5, 1.35, 0.08), black, 2.5, R + 5.5, s * 10.1));
      const led = mesh(new T.SphereGeometry(0.24, 12, 10), glow('#ff3b30'), 2.5, R + 5.85, s * 10.1, false); g.add(led);
    }
    const caster = mesh(new T.SphereGeometry(1.7, 28, 20), metal('#d3d7d9', 0.18), -11, 1.7); g.add(caster, mesh(cyl(2.1, 1.9, 3.6, 24), black, -11, 4.6));
    for (const s of [-1, 1]) { const b = mesh(cyl(1.05, 1.05, 7.4, 26), gloss('#12908a', 0.3), -5.4, deckLow + 1.9, s * 1.35); b.rotation.z = Math.PI / 2; g.add(b); const t = mesh(cyl(1.06, 1.06, 0.5, 26), black, -1.9, deckLow + 1.9, s * 1.35); t.rotation.z = Math.PI / 2; g.add(t); }
    g.add(mesh(box(9.2, 1.2, 5.6, 0.2), black, -5.4, deckLow + 0.9));

    const pcb = mesh(box(9.4, 0.24, 6.6), [plastic('#0f3c69'), plastic('#0f3c69'), board(), plastic('#0f3c69'), plastic('#0f3c69'), plastic('#0f3c69')], -6, deck + 1.25); g.add(pcb);
    g.add(mesh(box(2, 0.34, 2, 0.05), plastic('#101213', 0.35), -6.2, deck + 1.55), mesh(box(1.2, 0.3, 1.6, 0.05), plastic('#101213', 0.35), -3.4, deck + 1.52, 1.2));
    for (const z of [-1.9, 0.1, 2.1]) g.add(mesh(box(1.9, 1.3, 1.6, 0.06), metal('#c3c8ca'), -10, deck + 1.95, z));
    const pins = new T.InstancedMesh(new T.BoxGeometry(0.16, 0.8, 0.16), pin, 32), o = new T.Object3D(); for (let i = 0; i < 32; i++) { o.position.set(-9 + Math.floor(i / 2) * 0.46, deck + 2, -2.85 + (i % 2) * 0.4); o.updateMatrix(); pins.setMatrixAt(i, o.matrix); } g.add(pins, mesh(box(7.6, 0.4, 0.95), black, -5.5, deck + 1.55, -2.65));
    this.led = mesh(new T.SphereGeometry(0.26, 12, 10), glow('#5dffa0'), -2, deck + 1.55, -1.4, false); g.add(this.led);

    const bread = canvas(320, 240), q = bread.getContext('2d'); q.fillStyle = '#f3f2ee'; q.fillRect(0, 0, 320, 240); q.fillStyle = '#3a3f40'; for (let i = 0; i < 17; i++) for (let j = 0; j < 10; j++) q.fillRect(16 + i * 17.6, 14 + j * 17.6 + (j > 4 ? 40 : 0), 6, 6);
    const face = new T.MeshStandardMaterial({ map: texture(bread), roughness: 0.6 }); g.add(mesh(box(5.4, 1, 4.6), [white, white, face, white, white, white], 3.2, deck + 1.15, 3.4));
    const imu = this.imu = new T.Group(); imu.position.set(3.2, deck + 2.15, 3.1);
    imu.add(mesh(box(3.2, 0.2, 2.5, 0.05), gloss('#12707c', 0.3)), mesh(box(0.95, 0.26, 0.95, 0.03), plastic('#0d0f10', 0.3), 0.1, 0.22, 0.05), mesh(box(0.5, 0.16, 0.3), metal('#c9b27a'), -1, 0.18, 0.5), mesh(box(0.3, 0.16, 0.5), metal('#c9b27a'), 1.1, 0.18, -0.4), mesh(box(3, 0.45, 0.42), black, 0, 0.2, -1));
    for (let i = 0; i < 6; i++) imu.add(mesh(box(0.13, 0.95, 0.13), pin, -1.25 + i * 0.5, 0.35, -1)); g.add(imu);
    [['#e2342b', -0.9], ['#1d2122', -0.4], ['#ffc51f', 0.1], ['#2f8fe8', 0.6]].forEach(([c, x], i) => g.add(wire(new T.Vector3(3.2 + x, deck + 2.7, 2.1), new T.Vector3(-8.6 + i * 0.95, deck + 2.3, -2.65), 3 + i * 0.35, c)));

    const eyes = new T.Group(); eyes.position.set(13.2, deck + 2.6, 0); this.eyes = eyes;
    eyes.add(mesh(box(0.25, 4.2, 9.4, 0.06), gloss('#1668b8', 0.32)));
    const mesh2 = canvas(128), h = mesh2.getContext('2d'); h.fillStyle = '#2a2e30'; h.fillRect(0, 0, 128, 128); h.strokeStyle = '#8d9498'; h.lineWidth = 2; for (let i = -128; i < 256; i += 11) { h.beginPath(); h.moveTo(i, 0); h.lineTo(i + 128, 128); h.moveTo(i + 128, 0); h.lineTo(i, 128); h.stroke(); }
    const grille = new T.MeshStandardMaterial({ map: texture(mesh2), roughness: 0.5, metalness: 0.4 });
    for (const s of [-1, 1]) {
      const can = mesh(new T.LatheGeometry([[1.72, 0], [1.72, 2.1], [1.62, 2.28], [1.42, 2.28], [1.36, 2.05]].map(([x, y]) => new T.Vector2(x, y)), 48), metal('#dde1e3', 0.2), 0.1, 0.1, s * 2.55); can.rotation.z = -Math.PI / 2; can.material.side = T.DoubleSide; eyes.add(can);
      const f = mesh(new T.CircleGeometry(1.4, 40), grille, 2.1, 0.1, s * 2.55, false); f.rotation.y = Math.PI / 2; eyes.add(f);
    }
    eyes.add(mesh(box(0.5, 0.7, 1.5, 0.2), metal('#ccd0d2'), 0.25, 1.35, 0)); for (let i = 0; i < 4; i++) eyes.add(mesh(box(0.8, 0.13, 0.13), pin, 0.3, -1.8, -0.75 + i * 0.5));
    g.add(eyes, mesh(box(1.4, 1.6, 7, 0.2), white, 12.6, deck + 0.9));

    const mast = this.mast = new T.Group(); mast.position.set(7.2, deck + 0.6, -1.2);
    mast.add(mesh(box(3.4, 0.7, 3.4, 0.2), white, 0, 0.35), mesh(box(1.3, 8.6, 1.3, 0.25), white, 0, 4.6));
    const head = new T.Group(); head.position.set(0.5, 10, 0); head.rotation.z = -0.1;
    head.add(mesh(box(3.3, 3.9, 5, 0.65), plastic('#202526', 0.42)), mesh(box(0.3, 3.2, 4.3, 0.12), plastic('#0f1213', 0.3), 1.6));
    const barrel = mesh(cyl(1.38, 1.5, 1.4, 40), plastic('#0c0e0f', 0.3), 2.2, 0.2, 0); barrel.rotation.z = -Math.PI / 2; head.add(barrel);
    const ring = mesh(new T.TorusGeometry(1.34, 0.11, 10, 48), metal('#c9ced0', 0.2), 2.9, 0.2, 0); ring.rotation.y = Math.PI / 2; head.add(ring);
    const lens = mesh(new T.SphereGeometry(1.4, 36, 18, 0, 7, 0, 0.78), new T.MeshPhysicalMaterial({ color: '#0d2a33', roughness: 0.04, metalness: 0.2, clearcoat: 1, clearcoatRoughness: 0.02 }), 1.95, 0.2, 0, false); lens.rotation.z = -Math.PI / 2; head.add(lens);
    this.record = mesh(new T.SphereGeometry(0.2, 10, 8), glow('#ff3b30'), 1.78, 1.45, 1.6, false); head.add(this.record); mast.add(head); g.add(mast);
    g.add(wire(new T.Vector3(6.2, deck + 9, -1.2), new T.Vector3(-1.6, deck + 1.6, -1.8), 1.2, '#23292a'));
    this.lens = { forward: 0.105, side: 0.012, up: 0.252 }; this.sonar = { forward: 0.155, up: 0.169 };
    this.rolled = [0, 0];
  }

  update(pose, travel = 0, turned = 0) {
    this.group.position.copy(at(pose[0], pose[1])); this.group.rotation.y = pose[2];
    const arc = turned * 0.129, r = R / 100;
    this.wheels[0].rotation.z = -(travel - arc) / r; this.wheels[1].rotation.z = -(travel + arc) / r;
    this.discs.forEach((d, i) => { d.rotation.z = this.wheels[i].rotation.z; });
  }
}

const tint = (geo, x, y, z, rx = 0, rz = 0) => { const g = (geo.index ? geo.toNonIndexed() : geo.clone()); if (rx) g.rotateX(rx); if (rz) g.rotateZ(rz); g.translate(x, y, z); g.deleteAttribute('uv'); return g; };
let shell = null;
function shellGeometry() {
  if (shell) return shell;
  const parts = [tint(plate(29, 17, 2.6, 0.6), 0, 7.6, 0), tint(plate(26, 16.4, 2.6, 0.6), 0, 14.2, 0), tint(box(9.4, 1.4, 6.6), -6, 15.6, 0), tint(box(1, 4.2, 9.4), 13.2, 16.8, 0), tint(box(1.3, 8.6, 1.3), 7.2, 19.4, -1.2), tint(box(3.4, 3.9, 5, 0.6), 7.7, 24.8, -1.2), tint(cyl(1.4, 1.5, 1.4, 24), 10, 25, -1.2, 0, -Math.PI / 2), tint(box(9.2, 2.4, 5.6), -5.4, 9.8, 0)];
  for (const s of [-1, 1]) parts.push(tint(cyl(R, R, 2.6, 36), 2.5, R, s * 12.9, Math.PI / 2), tint(cyl(1.7, 1.7, 2.2, 24), 14.6, 16.9, s * 2.55, 0, -Math.PI / 2));
  shell = T.mergeGeometries(parts); shell.scale(CM, CM, CM);
  return shell;
}

const RING = new T.RingGeometry(0.965, 1, 72).rotateX(-Math.PI / 2), DISC = new T.CircleGeometry(1, 72).rotateX(-Math.PI / 2);
export class Ghost {
  constructor(color, { body = true, order = 0 } = {}) {
    this.group = new T.Group(); this.color = color;
    const lift = 0.1 + order * 0.035;
    this.mark = new T.Group(); this.group.add(this.mark);
    if (body) {
      const pre = new T.Mesh(shellGeometry(), new T.MeshBasicMaterial({ colorWrite: false })); pre.renderOrder = 10 + order * 2;
      this.shell = new T.Mesh(shellGeometry(), new T.MeshStandardMaterial({ color, emissive: color, emissiveIntensity: 0.42, transparent: true, opacity: 0.4, roughness: 0.6, depthWrite: false })); this.shell.renderOrder = 11 + order * 2;
      this.mark.add(pre, this.shell);
    }
    const s = 0.17 * U, w = 0.15 * U, t = 0.011 * U, geos = [];
    for (const [x, z, a, b] of [[0, -w, s * 2, t], [0, w, s * 2, t], [-s, 0, t, w * 2 + t], [s, 0, t, w * 2 + t]]) geos.push(new T.PlaneGeometry(a, b).rotateX(-Math.PI / 2).translate(x, 0, z));
    geos.push(new T.CircleGeometry(0.036 * U, 3).rotateX(-Math.PI / 2).translate(s + 0.05 * U, 0, 0));
    this.foot = new T.Mesh(T.mergeGeometries(geos), flat(color)); this.foot.position.y = lift + 0.1; this.foot.renderOrder = 9; this.mark.add(this.foot);
    this.ellipse = new T.Group(); this.ellipse.position.y = lift;
    const fill = new T.Mesh(DISC, flat(color, 0.2)), edge = new T.Mesh(RING, flat(color, 0.95)); fill.renderOrder = 5; edge.renderOrder = 6; this.ellipse.add(fill, edge);
    this.group.add(this.ellipse);
  }
  update(pose, cov = null, show = true) {
    this.group.visible = show; if (!show) return;
    const p = at(pose[0], pose[1]); this.mark.position.copy(p); this.mark.rotation.y = pose[2];
    this.ellipse.visible = !!cov; if (!cov) return;
    const [a, b, c] = cov, m = (a + c) / 2, d = Math.hypot((a - c) / 2, b), k = 2.4477 * U;
    this.ellipse.position.x = p.x; this.ellipse.position.z = p.z; this.ellipse.rotation.y = 0.5 * Math.atan2(2 * b, a - c);
    this.ellipse.scale.set(k * Math.sqrt(m + d), 1, k * Math.sqrt(Math.max(m - d, 1e-9)));
  }
}
