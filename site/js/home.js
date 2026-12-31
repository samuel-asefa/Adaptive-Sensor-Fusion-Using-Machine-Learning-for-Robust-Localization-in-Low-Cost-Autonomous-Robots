import { Stage, DEG, calm } from './scene/stage.js';
import * as T from '../vendor/three.min.js';
import { Room, landmarks } from './scene/room.js';
import { Robot, Ghost } from './scene/robot.js';
import { Trail, Beam, Sight, Dots } from './scene/marks.js';
import { COLOR, NAME } from './scene/palette.js';
import { clamp, lerp, wrap, forwardRange } from './core/world.js';
import { charts } from './charts.js';

const $ = (s) => document.querySelector(s), $$ = (s) => [...document.querySelectorAll(s)];
const phone = () => innerWidth <= 860;
const load = (p) => fetch(p).then((r) => { if (!r.ok) throw new Error(`${p}: ${r.status}`); return r; });
const smooth = (k) => k * k * (3 - 2 * k);

const SCENES = {
  hero: { run: 'normal', from: 4, view: { az: 40, pol: 62, span: 1.25, fov: 32, up: 0.04 }, lead: 0.1, inset: { l: 0.42, b: 0.02 }, low: 0.5, show: ['dead_reckoning', 'ekf'], sight: true, beam: true, drift: 5 },
  wheels: { run: 'normal', from: 8, body: true, view: { az: 14, pol: 75, span: 0.36, fov: 30, up: 0.095 }, inset: { l: 0.4 }, low: 0.5, show: ['dead_reckoning'], trails: true },
  sonar: { run: 'normal', from: 3, body: true, view: { az: -26, pol: 64, span: 0.95, fov: 40, up: 0.12 }, lead: 0.22, inset: { l: 0.4 }, low: 0.5, show: [], beam: true },
  camera: { run: 'normal', view: { az: 34, pol: 52, span: 3.4, fov: 32, up: 0.05 }, lead: 0.5, inset: { l: 0.36 }, low: 0.5, show: [], sight: true, fixes: true, drift: 3 },
  blend: { run: 'normal', view: { az: 18, pol: 48, span: 1.35, fov: 30, up: 0.03 }, inset: { l: 0.38 }, low: 0.54, show: ['dead_reckoning', 'ekf'], trails: true, fixes: true },
  dark: { run: 'severe', view: { az: 30, pol: 56, span: 2, fov: 32, up: 0.03 }, inset: { l: 0.38 }, low: 0.62, show: ['dead_reckoning', 'ekf', 'filter_trained'], trails: true, beam: true, sight: true },
  cloud: { run: 'severe', fixed: true, view: { az: 0, pol: 21, span: 4.5, fov: 24, x: 3.05, y: 2.9, up: 0 }, inset: { l: 0.36 }, low: 0.44, show: [], cloud: true },
};
const PADS = [[1.95, 4.1], [4.15, 4.1], [1.95, 1.95], [4.15, 1.95]];

function prepare(run) {
  const n = run.truth.length - 1, m = run.measurements, light = [];
  for (let i = 0; i <= n; i++) { let s = 0, c = 0; for (let k = Math.max(0, i - 5); k <= Math.min(n - 1, i + 3); k++) { s += m.features[k] / 150; c += 1; } light.push(clamp((s / c - 0.022) / 0.3, 0, 1)); }
  const travel = [0], turned = [0];
  for (let i = 1; i <= n; i++) { travel[i] = travel[i - 1] + Math.hypot(run.truth[i][0] - run.truth[i - 1][0], run.truth[i][1] - run.truth[i - 1][1]); turned[i] = turned[i - 1] + wrap(run.truth[i][2] - run.truth[i - 1][2]); }
  const paths = {}; for (const k in run.methods) paths[k] = [run.initial, ...run.methods[k].pose];
  const fixes = m.cx.map((x, i) => (x === null ? null : [x, m.cy[i], i])).filter(Boolean);
  return { ...run, n, light, travel, turned, paths, fixes };
}
const mix = (a, b, k) => [lerp(a[0], b[0], k), lerp(a[1], b[1], k), a[2] + wrap(b[2] - a[2]) * k];

const [runsRaw, results, cloudBuffer] = await Promise.all([
  load('data/runs.json').then((r) => r.json()), load('data/results.json').then((r) => r.json()), load('data/cloud.bin').then((r) => r.arrayBuffer()),
  document.fonts.load('600 20px Gabarito'), document.fonts.load('600 20px Figtree'),
]);
const runs = { normal: prepare(runsRaw.normal), severe: prepare(runsRaw.severe) };
for (const e of $$('[data-r]')) { const [test, method] = e.dataset.r.split('.'); e.textContent = results.table[test][method].mean.toFixed(1); }
charts(results);

function start() {
  const stage = new Stage($('#room'), { ...SCENES.hero.view, x: 3, y: 3, az: 20, span: 5 });
  const room = new Room(), robot = new Robot(), points = landmarks(), scene = stage.scene;
  scene.add(room.group, robot.group);
  const ghosts = {}, trails = {};
  Object.keys(COLOR).filter((m) => ['dead_reckoning', 'ekf', 'filter_trained'].includes(m)).forEach((m, i) => { ghosts[m] = new Ghost(COLOR[m], { order: i }); trails[m] = new Trail(COLOR[m], { width: 0.022, lift: 0.1 + i * 0.02, order: 4 + i }); scene.add(ghosts[m].group, trails[m].mesh); });
  const truth = new Trail('#ffffff', { width: 0.014, lift: 0.08, opacity: 0.75, order: 3 }), beam = new Beam(), sight = new Sight(points), fixes = new Dots(90, '#ffe07a', 0.011, { lift: 0.13 });
  scene.add(truth.mesh, beam.group, sight.group, fixes.mesh);

  const C = results.cloud, raw = new Int16Array(cloudBuffer), cloud = new T.Group(), swarm = [], F = C.frames, N = C.trials;
  C.methods.forEach((m, k) => {
    const marker = new Robot(); marker.update([...PADS[k], 0.5]); marker.group.traverse((o) => { if (o.isMesh && !o.castShadow) o.castShadow = false; }); cloud.add(marker.group);
    const dots = new Dots(N, COLOR[m], 0.015, { lift: 0.16, opacity: 0.9, over: true }); cloud.add(dots.mesh); swarm.push(dots);
    const tag = document.createElement('div'); tag.className = 'tag'; tag.innerHTML = '<b></b><span></span>'; tag.lastChild.textContent = NAME[m]; $('#tags').append(tag); dots.tag = tag;
  });
  cloud.visible = false; scene.add(cloud);
  const drawCloud = (t) => {
    const f = clamp(t * C.hz - 1, 0, F - 1), a = Math.floor(f), b = Math.min(F - 1, a + 1), k = f - a;
    swarm.forEach((dots, m) => {
      const list = new Array(N); let sum = 0;
      for (let i = 0; i < N; i++) { const p = (m * F + a) * N * 2 + i * 2, q = (m * F + b) * N * 2 + i * 2, x = lerp(raw[p], raw[q], k) / 1000, y = lerp(raw[p + 1], raw[q + 1], k) / 1000; sum += Math.hypot(x, y); list[i] = [PADS[m][0] + x, PADS[m][1] + y]; }
      dots.set(list); const s = stage.project(PADS[m][0], PADS[m][1] - (phone() ? 0.7 : 0.6)); dots.tag.style.transform = `translate(${s.x.toFixed(1)}px, ${s.y.toFixed(1)}px)`; dots.tag.firstChild.textContent = `${(sum / N * 100).toFixed(0)} cm`;
    });
  };

  const panels = $$('[data-scene]'), faults = $$('.faults'), nows = Object.fromEntries($$('[data-now]').map((u) => [u.dataset.now, u]));
  let t = calm ? 9 : 2, active = 'hero', night = 0, light = 1, clock = 0, wait = 0, lastScroll = -1, idle = 0;
  stage.onFrame((dt) => {
    const mid = innerHeight / 2, r = panels.map((p) => p.getBoundingClientRect());
    if (r.at(-1).bottom < 0) { document.body.classList.remove('dark'); stage.paused = true; return false; }
    stage.paused = false; clock += dt;
    const c = r.map((b, i) => (i ? b.top + b.height / 2 : b.top + innerHeight / 2)); let i = c.findIndex((y) => y > mid); i = i < 0 ? panels.length - 1 : Math.max(0, i - 1);
    const j = Math.min(panels.length - 1, i + 1), e = smooth(i === j ? 0 : clamp(((mid - c[i]) / (c[j] - c[i]) - 0.3) / 0.4, 0, 1));
    const A = SCENES[panels[i].dataset.scene], B = SCENES[panels[j].dataset.scene], now = panels[e < 0.5 ? i : j].dataset.scene, S = SCENES[now];
    if (now !== active) { const before = SCENES[active]; active = now; if (before.run !== S.run || S.cloud) t = calm ? 11 : 0; }
    if (S.from && t < S.from) t = S.from;
    const run = runs[S.run], total = run.n * 0.05;
    if (!calm) { t += dt * (S.run === 'severe' ? 0.85 : 0.8); if (t > total) { wait += dt; t = total; if (wait > 1.3) { wait = 0; t = S.from || 0; } } }
    const q = clamp(t / 0.05, 0, run.n - 0.001), n = Math.floor(q), k = q - n, pose = mix(run.truth[n], run.truth[n + 1], k);

    robot.group.visible = !S.cloud; robot.update(pose, lerp(run.travel[n], run.travel[n + 1], k), lerp(run.turned[n], run.turned[n + 1], k));
    for (const m in ghosts) {
      const on = S.show.includes(m); ghosts[m].update(mix(run.paths[m][n], run.paths[m][n + 1], k), m === 'dead_reckoning' || n < 2 ? null : run.methods[m].cov[n], on);
      trails[m].mesh.visible = on && !!S.trails; if (trails[m].mesh.visible) trails[m].set([...run.paths[m].slice(0, n + 1), mix(run.paths[m][n], run.paths[m][n + 1], k)]);
    }
    truth.mesh.visible = !!S.trails; if (S.trails) truth.set([...run.truth.slice(0, n + 1), pose]);
    beam.update(pose, forwardRange(...pose).r, !!S.beam && forwardRange(...pose).valid, clock, robot.sonar);
    sight.group.visible = !!S.sight; if (S.sight) sight.update(pose, run.measurements.features[n], robot.lens);
    fixes.mesh.visible = !!S.fixes; if (S.fixes) fixes.set(run.fixes.filter((f) => f[2] <= n).slice(-90));
    cloud.visible = !!S.cloud; if (S.cloud) drawCloud(t); swarm.forEach((d) => d.tag.classList.toggle('on', !!S.cloud));

    const want = S.run === 'severe' ? lerp(run.light[n], run.light[n + 1], k) : 1; light += (want - light) * (calm ? 1 : 1 - Math.exp(-dt * 5)); stage.setLight(light); room.setLight(light);
    night += ((light < 0.3 ? 1 : 0) - night) * (calm ? 1 : 1 - Math.exp(-dt * 4)); document.querySelector('.run').style.setProperty('--night', clamp((0.75 - light) / 0.6, 0, 1).toFixed(3)); document.body.classList.toggle('dark', light < 0.36 && r.at(-1).bottom > 90);
    if (S.run === 'severe') for (const f of faults) { f.style.setProperty('--t', t / 15); [...f.children].forEach((d) => d.classList.toggle('on', t > +d.style.getPropertyValue('--a') && t <= +d.style.getPropertyValue('--b'))); }
    const list = nows[S.run]; if (list && (now === 'blend' || now === 'dark')) for (const li of list.children) { const p = run.paths[li.className][n + 1]; li.lastChild.textContent = `${(Math.hypot(p[0] - run.truth[n + 1][0], p[1] - run.truth[n + 1][1]) * 100).toFixed(1)} cm`; }

    const deg = pose[2] / DEG, view = (s) => { if (s.fixed) return s.view; const lead = s.lead || 0; return { ...s.view, x: pose[0] + Math.cos(pose[2]) * lead, y: pose[1] + Math.sin(pose[2]) * lead, az: s.body ? s.view.az - deg : s.view.az + (calm ? 0 : Math.sin(clock * 0.16) * (s.drift || 2)) }; };
    const a = view(A), b = view(B), g = stage.goal;
    for (const key of ['pol', 'x', 'y', 'up']) g[key] = lerp(a[key], b[key], e);
    for (const key of ['span', 'fov']) g[key] = Math.exp(lerp(Math.log(a[key]), Math.log(b[key]), e));
    const turn = (d) => ((d + 540) % 360 + 360) % 360 - 180; g.az = stage.view.az + turn(a.az + turn(b.az - a.az) * e - stage.view.az);
    const W = innerWidth, H = stage.h;
    if (phone()) { g.span *= S.cloud ? 1.02 : 0.92; Object.assign(stage.insets, { l: 0, r: 0, t: 78, b: lerp(A.low, B.low, e) * H }); } else Object.assign(stage.insets, { l: lerp(A.inset.l, B.inset.l, e) * W, r: W * 0.02, t: 84, b: H * 0.03 });
    idle = Math.abs(scrollY - lastScroll) < 1 ? idle + 1 : 0; lastScroll = scrollY;
    return !(calm && idle > 40);
  });
}
try { start(); } catch (error) { console.error(error); document.body.classList.add('flat'); }
