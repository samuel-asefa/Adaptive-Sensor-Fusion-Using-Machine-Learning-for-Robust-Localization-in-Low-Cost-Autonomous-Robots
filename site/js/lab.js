import { Stage, DEG, calm } from './scene/stage.js';
import { Room, landmarks } from './scene/room.js';
import { Robot, Ghost } from './scene/robot.js';
import { Trail, Beam, Sight, Dots } from './scene/marks.js';
import { COLOR, NAME } from './scene/palette.js';
import { METHODS } from './core/filters.js';
import { LabSim, ROUTE } from './core/lab-sim.js';
import { DT, clamp, lerp, wrap } from './core/world.js';

const $ = (s) => document.querySelector(s), $$ = (s) => [...document.querySelectorAll(s)];
const phone = () => innerWidth <= 860;
const model = await fetch('../data/model.json').then((r) => r.json());
await Promise.all([document.fonts.load('600 20px Gabarito'), document.fonts.load('600 20px Figtree')]);

if (phone()) { const s = document.createElement('div'); s.className = 'sheet'; $('.score').before(s); s.append($('.break'), $('.score')); }

const faults = { noise: 'normal', slip: false, drift: false, echo: false, light: 1 }, driver = { manual: false, method: 'filter_trained', v: 0, w: 0 };
const shown = new Set(['dead_reckoning', 'ekf', 'filter_trained']), sim = new LabSim(model, 7), history = [], held = new Set();
let playing = true, speed = 1, seed = 7;

const stage = new Stage($('#room'), { az: 20, pol: 20, span: 9, fov: 28, x: 3, y: 3, up: 0 }), room = new Room(), robot = new Robot(), scene = stage.scene;
Object.assign(stage.goal, { az: 24, pol: 46, span: 6.5 });
scene.add(room.group, robot.group);
const ghosts = {}, trails = {}, tracks = {};
METHODS.forEach((m, i) => { ghosts[m] = new Ghost(COLOR[m], { order: i }); trails[m] = new Trail(COLOR[m], { width: 0.02, lift: 0.1 + i * 0.015, order: 4 + i, max: 420 }); tracks[m] = []; scene.add(ghosts[m].group, trails[m].mesh); });
const truth = new Trail('#ffffff', { width: 0.013, lift: 0.085, opacity: 0.75, max: 420 }), route = new Dots(120, '#cfeabf', 0.013, { lift: 0.07, opacity: 0.75 }), beam = new Beam(), sight = new Sight(landmarks()), fixes = new Dots(50, '#ffe07a', 0.011, { lift: 0.13 });
route.set(ROUTE.filter((_, i) => i % 4 === 0)); tracks.truth = []; let fixList = [];
scene.add(truth.mesh, route.mesh, beam.group, sight.group, fixes.mesh);

let view = 'orbit', offset = 0;
const VIEWS = { orbit: { az: 24, pol: 46, span: 6.5, fov: 28, x: 3, y: 3, up: 0 }, top: { az: 0, pol: 0.01, span: 6.9, fov: 8, x: 3, y: 3, up: 0 }, follow: { pol: 62, span: 1.7, fov: 36, up: 0.05 }, eye: { pol: 86, span: 0.5, fov: 62, up: 0.2 } };
function setView(v) { view = v; offset = 0; const g = { ...VIEWS[v] }; if (g.az !== undefined) g.az = stage.view.az + ((g.az - stage.view.az + 540) % 360) - 180; Object.assign(stage.goal, g); stage.speed = v === 'eye' ? 10 : 7; $$('[data-view]').forEach((b) => b.setAttribute('aria-pressed', b.dataset.view === v)); robot.group.visible = v !== 'eye'; }
$('.views').addEventListener('click', (e) => { const v = e.target.dataset.view; if (v) { setView(v); howTo(); } });
$$('[data-view]').forEach((b) => b.setAttribute('aria-pressed', b.dataset.view === 'orbit'));

$('#methods').innerHTML = METHODS.map((m) => `<li class="${m}"><button data-m="${m}" aria-pressed="${shown.has(m)}"><span class="dot"></span><span>${NAME[m]}</span><b>0<small>cm</small></b></button></li>`).join('');
$('#methods').addEventListener('click', (e) => { const b = e.target.closest('button'); if (!b) return; const m = b.dataset.m; shown.has(m) ? shown.delete(m) : shown.add(m); b.setAttribute('aria-pressed', shown.has(m)); });
$('#steer').innerHTML = `<option value="filter_trained">${NAME.filter_trained}</option><option value="ml_adaptive">${NAME.ml_adaptive}</option><option value="ekf">${NAME.ekf}</option><option value="adaptive_ekf">${NAME.adaptive_ekf}</option><option value="ekf_tuned">${NAME.ekf_tuned}</option><option value="dead_reckoning">${NAME.dead_reckoning}</option><option value="manual">Me, with arrow keys</option>`;
const hint = () => { $('#hint').textContent = driver.manual ? (phone() ? 'Use the buttons over the room.' : 'Use the arrow keys or W A S D.') : 'It follows the dotted line using only this guess, so a bad guess drives it off.'; $('.pad').hidden = !driver.manual; };
$('#steer').addEventListener('change', (e) => { driver.manual = e.target.value === 'manual'; if (!driver.manual) { driver.method = e.target.value; shown.add(e.target.value); $(`[data-m=${e.target.value}]`).setAttribute('aria-pressed', true); } hint(); });
hint();
$('#trust').innerHTML = ['Wheels', 'Gyro', 'Sonar', 'Camera'].map((n) => `<div><span>${n}</span><i></i><b></b></div>`).join('');

for (const k of ['slip', 'drift', 'echo']) $(`#${k}`).addEventListener('change', (e) => { faults[k] = e.target.checked; label(); });
$('#light').addEventListener('input', (e) => { faults.light = e.target.value / 100; label(); });
$('fieldset').addEventListener('click', (e) => { const n = e.target.dataset.noise; if (n) { faults.noise = n; label(); } });
const broken = () => faults.slip && faults.drift && faults.echo && faults.light < 0.12;
function label() {
  for (const k of ['slip', 'drift', 'echo']) $(`#${k}`).checked = faults[k];
  $('#light').value = faults.light * 100; $('#lightOut').textContent = faults.light < 0.02 ? 'Off' : faults.light > 0.98 ? 'On' : `${Math.round(faults.light * 100)}%`;
  $$('[data-noise]').forEach((b) => b.setAttribute('aria-pressed', b.dataset.noise === faults.noise)); $('#all').textContent = broken() ? 'Fix everything' : 'Break everything';
}
$('#all').addEventListener('click', () => { const b = !broken(); Object.assign(faults, { slip: b, drift: b, echo: b, light: b ? 0 : 1 }); label(); });
label();

function restart() { seed += 1; sim.reset(seed); history.length = 0; for (const k in tracks) tracks[k] = []; fixList = []; previous = null; $('.crash').hidden = true; setPlaying(true); }
function setPlaying(p) { playing = p; $('#play').textContent = p ? 'Pause' : 'Play'; }
$('#play').addEventListener('click', () => setPlaying(!playing)); $('#again').addEventListener('click', restart); $('.crash button').addEventListener('click', restart);
$('#speed').addEventListener('click', (e) => { speed = speed === 4 ? 1 : speed * 2; e.target.textContent = `${speed}×`; e.target.setAttribute('aria-label', `Speed ${speed} times`); });

const KEYS = { ArrowUp: 'up', ArrowDown: 'down', ArrowLeft: 'left', ArrowRight: 'right', w: 'up', s: 'down', a: 'left', d: 'right' };
const drive = () => { driver.v = held.has('up') ? 0.4 : held.has('down') ? -0.2 : 0; driver.w = (held.has('left') ? 0.7 : 0) - (held.has('right') ? 0.7 : 0); $$('.pad button').forEach((b) => b.classList.toggle('held', held.has(b.dataset.key))); };
const typing = (e) => /INPUT|SELECT|TEXTAREA/.test(e.target.tagName) && e.target.type !== 'checkbox';
addEventListener('keydown', (e) => {
  if (e.metaKey || e.ctrlKey || e.altKey) return; const k = KEYS[e.key] || KEYS[e.key.toLowerCase()];
  if (k && !typing(e)) { if (!driver.manual) { $('#steer').value = 'manual'; driver.manual = true; hint(); } held.add(k); drive(); e.preventDefault(); return; }
  if (typing(e) || e.target.closest('button, label, a')) return;
  if (e.key === ' ') { setPlaying(!playing); e.preventDefault(); } if (e.key === 'r') restart(); const v = ['orbit', 'top', 'follow', 'eye'][+e.key - 1]; if (v) { setView(v); howTo(); }
});
addEventListener('keyup', (e) => { const k = KEYS[e.key] || KEYS[e.key.toLowerCase()]; if (k) { held.delete(k); drive(); } }); addEventListener('blur', () => { held.clear(); drive(); });
$$('.pad button').forEach((b) => { b.addEventListener('pointerdown', (e) => { b.setPointerCapture(e.pointerId); held.add(b.dataset.key); drive(); }); for (const n of ['pointerup', 'pointercancel']) b.addEventListener(n, () => { held.delete(b.dataset.key); drive(); }); });

const canvas = $('#room'), touches = new Map();
let moving = false, pinch = null, drags = 0;
const mark = (v) => $$('[data-view]').forEach((b) => b.setAttribute('aria-pressed', b.dataset.view === v));
const howTo = () => {
  const text = { orbit: phone() ? 'Drag to turn, two fingers to move or zoom' : moving ? 'Drag to move, scroll to zoom' : 'Drag to turn, shift-drag to move, scroll to zoom', top: phone() ? 'Drag to move, pinch to zoom' : 'Drag to move, scroll to zoom', follow: phone() ? 'Drag to turn, pinch to zoom' : 'Drag to turn, scroll to zoom', eye: '' }[view];
  $('.how').textContent = text; $('.how').classList.toggle('gone', !text || drags > 3); $('#move').setAttribute('aria-pressed', moving || view === 'top'); $('#move').disabled = view === 'eye'; canvas.dataset.mode = view === 'eye' ? 'none' : moving || view === 'top' ? 'move' : 'turn';
};
function slide(from, to) {
  if (view === 'eye') return;
  if (view === 'follow') { view = 'orbit'; mark('orbit'); howTo(); }
  const a = stage.pick(...from), b = stage.pick(...to); if (!a || !b) return;
  for (const k of ['x', 'y']) { const next = clamp(stage.view[k] + clamp(a[k] - b[k], -1.2, 1.2), -0.5, 6.5); stage.view[k] = stage.goal[k] = next; }
  stage.dirty = true;
}
function zoom(factor, point) {
  if (view === 'eye') return;
  const before = stage.goal.span, span = clamp(before * factor, 0.5, 9), k = 1 - span / before; stage.goal.span = span;
  const p = view !== 'follow' && point && stage.pick(...point); if (p) for (const c of ['x', 'y']) stage.goal[c] = clamp(stage.goal[c] + clamp((p[c] - stage.goal[c]) * k, -1, 1), -0.5, 6.5);
}
function turn(dx, dy) {
  if (view === 'eye') return;
  if (view === 'follow') offset -= dx * 0.3; else stage.goal.az -= dx * 0.3;
  stage.goal.pol = clamp(stage.goal.pol - dy * 0.26, 2, 84);
}
$('#move').addEventListener('click', () => { moving = view === 'top' ? false : !moving; if (view === 'top') setView('orbit'); if (moving && view === 'follow') setView('orbit'); howTo(); });
const grip = () => { const [p, q] = [...touches.values()]; return { mid: [(p[0] + q[0]) / 2, (p[1] + q[1]) / 2], gap: Math.hypot(p[0] - q[0], p[1] - q[1]) }; };
canvas.addEventListener('pointerdown', (e) => { canvas.setPointerCapture(e.pointerId); touches.set(e.pointerId, [e.clientX, e.clientY]); pinch = touches.size === 2 ? grip() : null; canvas.classList.add('held'); });
for (const n of ['pointerup', 'pointercancel']) canvas.addEventListener(n, (e) => { touches.delete(e.pointerId); pinch = null; canvas.classList.remove('held'); drags += 1; howTo(); });
canvas.addEventListener('pointermove', (e) => {
  const last = touches.get(e.pointerId); if (!last) return; const now = [e.clientX, e.clientY]; touches.set(e.pointerId, now);
  if (touches.size === 2) {
    const next = grip(); if (pinch) { slide(pinch.mid, next.mid); zoom(pinch.gap / next.gap, null); }
    pinch = next; return;
  }
  if (moving || view === 'top' || e.buttons === 2 || e.buttons === 4 || e.shiftKey) slide(last, now); else turn(now[0] - last[0], now[1] - last[1]);
});
canvas.addEventListener('contextmenu', (e) => e.preventDefault());
canvas.addEventListener('wheel', (e) => { e.preventDefault(); zoom(Math.exp(clamp(e.deltaY, -80, 80) * (e.ctrlKey ? 0.009 : 0.0014)), [e.clientX, e.clientY]); }, { passive: false });
howTo();

const strip = $('#strip'), g = strip.getContext('2d');
function chart() {
  const W = strip.clientWidth, H = strip.clientHeight; if (!W) return; const r = Math.min(devicePixelRatio || 1, 2); if (strip.width !== Math.round(W * r)) { strip.width = Math.round(W * r); strip.height = Math.round(H * r); }
  g.setTransform(r, 0, 0, r, 0, 0); g.clearRect(0, 0, W, H); const dark = document.body.classList.contains('dark'), L = 58, R = W - 4, B = H - 6, Tp = 8, span = 600, end = Math.max(span, sim.steps), X = (k) => R - (end - k) / span * (R - L);
  let top = 12; for (const h of history) for (const m of shown) if (m !== 'dead_reckoning') top = Math.max(top, h.e[m] * 100); top *= 1.12; const Y = (v) => B - Math.min(v / top, 1.05) * (B - Tp);
  g.font = '500 13px Figtree, sans-serif'; g.textAlign = 'right'; g.textBaseline = 'middle'; const step = [5, 10, 20, 50, 100, 200].find((s) => top / s < 3.4) || 200;
  for (let v = 0; v < top; v += step) { g.strokeStyle = dark ? '#2c3b35' : '#e3e9e6'; g.lineWidth = 1; g.beginPath(); g.moveTo(L, Y(v)); g.lineTo(R, Y(v)); g.stroke(); if (v) { g.fillStyle = dark ? '#b9c8c1' : '#44544d'; g.fillText(`${v} cm`, L - 8, Y(v)); } }
  g.save(); g.beginPath(); g.rect(L, 0, R - L, H); g.clip(); g.lineJoin = 'round'; for (const m of METHODS) { if (!shown.has(m)) continue; g.strokeStyle = COLOR[m]; g.lineWidth = m === 'filter_trained' ? 3 : 2.2; g.beginPath(); for (const h of history) g.lineTo(X(h.k), Y(h.e[m] * 100)); g.stroke(); } g.restore();
}

let previous = null, bank = 0, light = 1, clock = 0, ui = 0;
const snap = () => ({ pose: sim.world.pose.slice(), travel: sim.travel, turned: sim.turned, est: Object.fromEntries(METHODS.map((m) => [m, sim.filters[m].pose])) });
const mix = (a, b, k) => [lerp(a[0], b[0], k), lerp(a[1], b[1], k), a[2] + wrap(b[2] - a[2]) * k];
let current = snap(); const smooth = Object.fromEntries(METHODS.map((m) => [m, 0])); let trust = [1, 1, 1, 1];
stage.onFrame((dt) => {
  clock += dt; if (playing && !document.hidden) bank += Math.min(dt, 0.08) * speed;
  while (bank >= DT) {
    bank -= DT; previous = current; const m = sim.step(faults, driver);
    if (!m) { if ($('.crash').hidden) crash(); setPlaying(false); bank = 0; current = snap(); previous = current; break; }
    current = snap(); for (const k of METHODS) { tracks[k].push(current.est[k]); if (tracks[k].length > 400) tracks[k].shift(); } tracks.truth.push(current.pose); if (tracks.truth.length > 400) tracks.truth.shift();
    if (m.camOk) { fixList.push([m.cx, m.cy, sim.steps]); } fixList = fixList.filter((f) => sim.steps - f[2] < 50);
    if (sim.steps % 2 === 0) { history.push({ k: sim.steps, e: { ...sim.error } }); if (history.length > 302) history.shift(); }
  }
  const k = clamp(bank / DT, 0, 1), a = previous || current, pose = mix(a.pose, current.pose, k), last = sim.last;
  robot.update(pose, lerp(a.travel, current.travel, k), lerp(a.turned, current.turned, k));
  for (const m of METHODS) { const on = shown.has(m), body = on && view !== 'eye', f = sim.filters[m], est = mix(a.est[m], current.est[m], k); ghosts[m].update(est, f.P ? [f.P[0], f.P[1], f.P[6]] : null, body); trails[m].mesh.visible = on; if (on) trails[m].set([...tracks[m].slice(0, -1), est]); smooth[m] += (sim.error[m] - smooth[m]) * (1 - Math.exp(-dt * 6)); }
  truth.set([...tracks.truth.slice(0, -1), pose]); route.mesh.visible = !driver.manual; fixes.set(fixList);
  beam.update(pose, sim.world.truth?.range.r ?? 1, !!sim.world.truth?.range.valid, clock, robot.sonar); sight.group.visible = view !== 'eye'; sight.update(pose, last?.features ?? 0, robot.lens);
  const want = clamp(((last?.features ?? 140) / 150 - 0.022) / 0.3, 0, 1); light += (want - light) * (1 - Math.exp(-dt * 4)); stage.setLight(light); room.setLight(light);
  document.body.style.setProperty('--night', clamp((0.75 - light) / 0.6, 0, 1).toFixed(3)); document.body.classList.toggle('dark', light < 0.34);
  if (view === 'follow' || view === 'eye') { const lead = view === 'eye' ? 0.62 : 0.15; stage.goal.x = pose[0] + Math.cos(pose[2]) * lead; stage.goal.y = pose[1] + Math.sin(pose[2]) * lead; const az = (view === 'eye' ? 90 - pose[2] / DEG : 62 - pose[2] / DEG + offset); stage.goal.az = stage.view.az + ((az - stage.view.az + 540) % 360 + 360) % 360 - 180; }
  stage.insets = phone() ? { l: 0, r: 0, t: 60, b: 50 } : view === 'eye' ? { l: 0, r: 0, t: 0, b: 0 } : { l: 296, r: 354, t: 70, b: innerWidth > 1180 ? 150 : 20 };
  if (clock - ui > 0.12) {
    ui = clock; $('#time').textContent = `${sim.t.toFixed(1)} s`; for (const m of METHODS) $(`[data-m=${m}] b`).firstChild.textContent = (smooth[m] * 100).toFixed(smooth[m] < 0.0995 ? 1 : 0);
    $('.mini').innerHTML = METHODS.filter((m) => shown.has(m)).map((m) => `<li class="${m}"><span class="dot"></span>${(smooth[m] * 100).toFixed(smooth[m] < 0.0995 ? 1 : 0)} cm</li>`).join('');
    const s = sim.filters.filter_trained.scales, use = sim.filters.filter_trained.used || {}, ok = [true, true, use.us, use.cam]; trust = trust.map((v, i) => Math.exp(lerp(Math.log(v), Math.log(s[i]), 0.35)));
    $$('#trust div').forEach((d, i) => { const share = ok[i] ? clamp(1 - Math.log(Math.max(trust[i], 0.3) / 0.3) / Math.log(400 / 0.3), 0.02, 1) : 0; d.children[1].style.setProperty('--w', share); d.children[2].textContent = !ok[i] ? (i === 2 ? 'No echo' : 'Blind') : trust[i] > 1.15 ? `${trust[i] < 10 ? trust[i].toFixed(1) : Math.round(trust[i])}× less` : trust[i] < 0.87 ? `${(1 / trust[i]).toFixed(1)}× more` : 'Same'; });
    chart();
  }
  return true;
});
const DRIVER = { dead_reckoning: 'The wheels and gyro were', ekf: 'The Kalman filter was', adaptive_ekf: 'The self-adjusting filter was', ml_adaptive: 'The old network was', ekf_tuned: 'The tuned Kalman filter was', filter_trained: 'The new network was' };
function crash() { const c = sim.crashed; $('.crash h2').textContent = 'It hit the wall'; $('.crash p').textContent = driver.manual ? `You made it ${c.t.toFixed(0)} seconds.` : `${DRIVER[c.method]} driving. After ${c.t.toFixed(0)} seconds it was ${(c.off * 100).toFixed(0)} cm off.`; $('.crash').hidden = false; $('.crash button').focus({ preventScroll: true }); }
window.lab = { sim, faults, driver, stage };
