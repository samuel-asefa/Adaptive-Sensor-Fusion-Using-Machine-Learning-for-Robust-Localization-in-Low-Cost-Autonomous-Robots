import { NAME } from './scene/palette.js';

const $ = (s) => document.querySelector(s);
const TESTS = [
  ['normal', 'Easy', 'Good light, clean sensors'], ['moderate', 'Medium', 'More noise, 3 s of wheel slip'], ['severe', 'Hardest', 'Slip, drift, then darkness'],
  ['wheel_slip', 'Wheels slip', 'For 5 s'], ['imu_drift', 'Gyro drifts', 'For 8 s'], ['camera_failure', 'Camera blind', 'For 7 s'], ['heldout_mixed', 'Something new', 'New path, bad echoes'],
];
const ORDER = ['dead_reckoning', 'ekf', 'adaptive_ekf', 'ml_adaptive', 'ekf_camera_rule', 'ekf_tuned', 'filter_trained'];

export function charts(results) {
  const tests = $('.tests'), bars = $('.bars'), verdict = $('.verdict');
  bars.innerHTML = ORDER.map((m) => `<div class="bar ${m}" ${m === 'ekf_camera_rule' ? 'style="--c:#b59f7e"' : ''}><span>${NAME[m]}</span><div><i></i><u></u></div><b></b></div>`).join('');
  tests.innerHTML = TESTS.map(([id, name, note]) => `<button data-id="${id}">${name}<span>${note}</span></button>`).join('');
  const show = (id) => {
    const t = results.table[id], filters = ORDER.slice(1), top = Math.max(...filters.map((m) => t[m].hi)) * 1.04, best = ORDER.reduce((a, b) => (t[b].mean < t[a].mean ? b : a));
    [...tests.children].forEach((b) => b.setAttribute('aria-pressed', b.dataset.id === id));
    ORDER.forEach((m, i) => { const el = bars.children[i], v = t[m]; el.classList.toggle('best', m === best); el.style.setProperty('--w', Math.min(100, v.mean / top * 100)); el.style.setProperty('--lo', Math.min(100, v.lo / top * 100)); el.style.setProperty('--hi', Math.min(100, v.hi / top * 100)); el.querySelector('u').hidden = v.mean > top; el.querySelector('i').style.borderRadius = v.mean > top ? '9px 0 0 9px' : ''; el.querySelector('b').innerHTML = `${v.mean.toFixed(1)}<small>cm</small>`; });
    const p = results.pairs[id].filter_trained_minus_ekf_tuned, q = results.pairs[id].filter_trained_minus_ekf, sure = p.clear && p.diff < 0 && q.clear && q.diff < 0 ? 'better' : p.clear && p.diff > 0 ? 'worse' : 'level';
    const cut = t.dead_reckoning.mean > top ? ' The gray bar is cut off to fit.' : '';
    verdict.innerHTML = (sure === 'better' ? `The new network was closer than the plain Kalman filter in <b>${q.wins.toFixed(0)}% of runs</b>, and closer than the tuned one in ${p.wins.toFixed(0)}%.` : sure === 'worse' ? `The tuned Kalman filter wins this one by ${Math.abs(p.diff).toFixed(1)} cm.` : '<b>No real winner here.</b> The new network and both Kalman filters are within a few millimeters of each other.') + `${cut} Black lines are 95% confidence intervals.`;
  };
  tests.addEventListener('click', (e) => { const b = e.target.closest('button'); if (b) show(b.dataset.id); });
  show('severe');

  const at = (id, m) => results.table[id][m].mean.toFixed(1);
  $('#cameraText').textContent = `With the camera blind for 7 seconds, the new network averaged ${at('camera_failure', 'filter_trained')} cm and the plain filter ${at('camera_failure', 'ekf')} cm. Without the one sensor that can see the room, neither has much to work with.`;
  $('#tunedText').textContent = `Tuning four fixed trust settings the same way took the hardest test from ${at('severe', 'ekf')} to ${at('severe', 'ekf_tuned')} cm. The new network got it to ${at('severe', 'filter_trained')} cm.`;

  const sw = results.swap.severe, top = Math.max(sw.ml_adaptive.none, sw.filter_trained.imu), bar = (v, c, d) => `<i class="${d ? 'mixed' : ''}" style="--w:${v / top * 100};--c:${c};--d:${d || c}">${v.toFixed(1)} cm</i>`;
  $('#swap').innerHTML = `<div><h3>Old network</h3><span>As trained</span>${bar(sw.ml_adaptive.none, '#b97d08')}<div class="gap"></div><span>With the new network’s gyro setting</span>${bar(sw.ml_adaptive.imu, '#b97d08', '#d63a0e')}</div><div><h3>New network</h3><span>As trained</span>${bar(sw.filter_trained.none, '#d63a0e')}<div class="gap"></div><span>With the old network’s gyro setting</span>${bar(sw.filter_trained.imu, '#d63a0e', '#b97d08')}</div>`;
  curve(results.trust);
  drives(results.loop);
  lessons();
}

function curve(trust) {
  const canvas = $('#curve'), g = canvas.getContext('2d');
  const draw = () => {
    const small = innerWidth < 860, W = canvas.clientWidth, H = small ? 330 : 470, r = Math.min(devicePixelRatio || 1, 2), L = 64, R = W - 26, T = 30, B = H - 62, X = (v) => L + (R - L) * v / 150, Y = (v) => B - (B - T) * v / 24;
    canvas.style.height = `${H}px`; canvas.width = W * r; canvas.height = H * r; g.setTransform(r, 0, 0, r, 0, 0); g.clearRect(0, 0, W, H);
    g.font = '500 14.5px Figtree, sans-serif'; g.textBaseline = 'middle'; g.fillStyle = '#44544d';
    for (let v = 0; v <= 20; v += 5) { g.strokeStyle = v ? '#e3e9e6' : '#93a19a'; g.lineWidth = 1; g.beginPath(); g.moveTo(L, Y(v)); g.lineTo(R, Y(v)); g.stroke(); g.textAlign = 'right'; g.fillText(v ? `${v} cm` : '0', L - 11, Y(v)); }
    g.textAlign = 'center'; for (let v = 0; v <= 150; v += 30) g.fillText(v, X(v), B + 20); g.fillText('Points the camera can see', (L + R) / 2, B + 45); g.textAlign = 'left'; g.fillText('Camera error', L + 10, T - 8);
    g.lineJoin = g.lineCap = 'round';
    for (const [m, c, band] of [['ml_adaptive', '#e9a514', 'rgba(233,165,20,.18)'], ['filter_trained', '#ea4517', 'rgba(234,69,23,.18)']]) {
      const p = trust[m].camera_sigma_cm; g.fillStyle = band; g.beginPath(); p.forEach((q) => g.lineTo(X(q.tags), Y(Math.min(24, q.q3)))); p.slice().reverse().forEach((q) => g.lineTo(X(q.tags), Y(q.q1))); g.fill();
      g.strokeStyle = c; g.lineWidth = 4; g.beginPath(); p.forEach((q) => g.lineTo(X(q.tags), Y(q.median))); g.stroke();
    }
    g.strokeStyle = '#11201b'; g.lineWidth = 3; g.setLineDash([1, 9]); g.beginPath(); g.moveTo(X(10), Y(2 + 18 * (1 - 10 / 150))); g.lineTo(X(150), Y(2)); g.stroke(); g.setLineDash([]);
  };
  new ResizeObserver(draw).observe(canvas.parentElement);
}

function drives(loop) {
  const box = $('#drives'), pick = $('.steering .pick'), names = { gyro: 'Gyro drifts', noise: 'Every sensor is noisy', three: 'Slip, drift and bad echoes', dark: 'Lights out', nothing: 'Nothing broken' }, order = ['dead_reckoning', 'ekf', 'adaptive_ekf', 'ml_adaptive', 'ekf_tuned', 'filter_trained'];
  pick.innerHTML = Object.keys(names).map((k) => `<button data-k="${k}">${names[k]}</button>`).join('');
  box.innerHTML = order.map((m) => `<article class="${m}"><h3><span class="dot"></span>${NAME[m]}</h3><b></b><div class="grid" aria-hidden="true">${'<u></u>'.repeat(loop.runs)}</div></article>`).join('');
  const show = (k) => { [...pick.children].forEach((b) => b.setAttribute('aria-pressed', b.dataset.k === k)); order.forEach((m, i) => { const n = loop.results[k][m].crashed, el = box.children[i]; el.querySelector('b').innerHTML = `${n}<small>of ${loop.runs} hit a wall</small>`; [...el.querySelector('.grid').children].forEach((u, j) => u.classList.toggle('hit', j < n)); }); };
  pick.addEventListener('click', (e) => { const b = e.target.closest('button'); if (b) show(b.dataset.k); });
  show('gyro');
}

function lessons() {
  const path = [[40, 226], [112, 196], [184, 172], [256, 176], [328, 150], [400, 118], [472, 122], [544, 92], [600, 70]], line = path.map((p) => p.join(',')).join(' ');
  const wobble = path.map(([x, y], i) => [x, y + [0, 10, -8, 16, 22, 34, 30, 48, 58][i]]);
  const dots = (pts, c, r = 9) => pts.map(([x, y]) => `<circle cx="${x}" cy="${y}" r="${r}" fill="${c}"/>`).join('');
  $('#gradeArt').innerHTML = `<polyline points="${line}" fill="none" stroke="#11201b" stroke-width="5" stroke-linecap="round" stroke-linejoin="round"/>${wobble.map(([x, y], i) => `<line x1="${x}" y1="${path[i][1]}" x2="${x}" y2="${y}" stroke="#d08c00" stroke-width="4" stroke-linecap="round"/>`).join('')}${dots(wobble, '#d08c00')}${wobble.map(([x, y], i) => `<path d="M${x - 9} ${y + 25}h18" stroke="${Math.abs(y - path[i][1]) > 25 ? '#d08c00' : '#11201b'}" stroke-width="${i ? 5 : 5}" stroke-linecap="round" opacity="${Math.abs(y - path[i][1]) > 25 ? 0.35 : 1}"/>`).join('')}`;
  $('#steerArt').innerHTML = `<polyline points="${line}" fill="none" stroke="#11201b" stroke-width="5" stroke-linecap="round" stroke-linejoin="round"/><polyline points="${wobble.map((p) => p.join(',')).join(' ')}" fill="none" stroke="#ea4517" stroke-width="5" stroke-linecap="round" stroke-linejoin="round"/>${dots(wobble.slice(0, -1), '#ea4517', 6)}<line x1="600" y1="70" x2="600" y2="128" stroke="#ea4517" stroke-width="5"/><circle cx="600" cy="128" r="11" fill="#ea4517"/><path d="M586 152C540 262 300 292 70 256" fill="none" stroke="#ea4517" stroke-width="5" stroke-dasharray="1 13" stroke-linecap="round"/><path d="M92 242l-26 13 22 19" fill="none" stroke="#ea4517" stroke-width="5" stroke-linecap="round" stroke-linejoin="round"/>`;
}
