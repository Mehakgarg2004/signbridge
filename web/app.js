import { FilesetResolver, PoseLandmarker, HandLandmarker } from 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs';
import { NP, NUM_POSE, NUM_HAND, LH, RH, FEATURE_DIM, buildFeatures, trimIdle, fitLength, Segmenter, glossToText } from './features.js';

const ort = window.ort;
ort.env.wasm.wasmPaths = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/';

const $ = id => document.getElementById(id);
const video = $('video'), canvas = $('overlay'), ctx = canvas.getContext('2d');
const state = { glosses: [], lastSignAt: 0, running: false, threshold: 0.5, speak: true, fps: 0 };
let pose, hands, session, labels, maxLen = 64, segmenter = new Segmenter();

function setStatus(text, kind = '') {
  const el = $('status');
  el.textContent = text;
  el.className = 'pill ' + kind;
}

// ------------------------------------------------------------------ loading
async function loadAll() {
  setStatus('Loading model…');
  const [meta, labs] = await Promise.all([
    fetch('model/meta.json').then(r => r.json()),
    fetch('model/labels.json').then(r => r.json()),
  ]);
  maxLen = meta.max_len; labels = labs;
  renderVocab();
  session = await ort.InferenceSession.create('model/model.onnx', { executionProviders: ['wasm'] });
  setStatus('Loading hand & pose trackers…');
  const vision = await FilesetResolver.forVisionTasks('https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm');
  const base = 'https://storage.googleapis.com/mediapipe-models/';
  const mk = async (Cls, path, extra, delegate) => Cls.createFromOptions(vision, {
    baseOptions: { modelAssetPath: base + path, delegate }, runningMode: 'VIDEO', ...extra,
  });
  const make = async delegate => {
    pose = await mk(PoseLandmarker, 'pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task', { numPoses: 1 }, delegate);
    hands = await mk(HandLandmarker, 'hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task', { numHands: 2 }, delegate);
  };
  try { await make('GPU'); } catch { await make('CPU'); }
  setStatus('Ready. Press Start camera', 'ok');
  $('start').disabled = false;
}

// ------------------------------------------------------------------ landmarks (same layout as keypoints.py)
function toFrame(poseRes, handRes, aspect) {
  const f = new Float32Array(NP * 3).fill(NaN);
  const p = poseRes.landmarks?.[0];
  if (p) for (let i = 0; i < NUM_POSE; i++) f.set([p[i].x * aspect, p[i].y, p[i].z * aspect], i * 3);
  const hs = (handRes.landmarks || []).map(h => h.map(q => [q.x * aspect, q.y, q.z * aspect]));
  const put = (h, start) => h.forEach((q, i) => f.set(q, (start + i) * 3));
  if (!hs.length) return f;
  const lw = [f[15 * 3], f[15 * 3 + 1]], rw = [f[16 * 3], f[16 * 3 + 1]];
  const d = (h, w) => Math.hypot(h[0][0] - w[0], h[0][1] - w[1]);
  if (!Number.isFinite(lw[0]) || !Number.isFinite(rw[0])) {
    const s = [...hs].sort((a, b) => a[0][0] - b[0][0]);
    if (s.length === 1) put(s[0], s[0][0][0] < 0.5 * aspect ? RH : LH);
    else { put(s[0], RH); put(s[1], LH); }
  } else if (hs.length === 1) {
    put(hs[0], d(hs[0], lw) < d(hs[0], rw) ? LH : RH);
  } else {
    const [a, b] = hs;
    if (d(a, lw) + d(b, rw) <= d(a, rw) + d(b, lw)) { put(a, LH); put(b, RH); } else { put(b, LH); put(a, RH); }
  }
  return f;
}

// ------------------------------------------------------------------ model
async function predict(seq) {
  const s = fitLength(trimIdle(seq), maxLen);
  const T = s.length;
  const x = buildFeatures(s);
  const out = await session.run({
    x: new ort.Tensor('float32', x, [1, T, FEATURE_DIM]),
    pad_mask: new ort.Tensor('bool', new Uint8Array(T), [1, T]),
  });
  const z = Array.from(out.logits.data), m = Math.max(...z);
  const e = z.map(v => Math.exp(v - m)), sum = e.reduce((a, b) => a + b);
  return e.map((v, i) => [labels[i], v / sum]).sort((a, b) => b[1] - a[1]).slice(0, 3);
}

// ------------------------------------------------------------------ drawing
const HAND_EDGES = [[0,1],[1,2],[2,3],[3,4],[0,5],[5,6],[6,7],[7,8],[5,9],[9,10],[10,11],[11,12],[9,13],[13,14],[14,15],[15,16],[13,17],[17,18],[18,19],[19,20],[0,17]];
const POSE_EDGES = [[11,12],[11,13],[13,15],[12,14],[14,16],[11,23],[12,24],[23,24]];
function draw(f, aspect, signing) {
  const W = canvas.width, H = canvas.height;
  ctx.clearRect(0, 0, W, H);
  const P = i => [f[i * 3] / aspect * W, f[i * 3 + 1] * H];
  const ok = i => Number.isFinite(f[i * 3]);
  ctx.lineWidth = 3; ctx.lineCap = 'round';
  ctx.strokeStyle = 'rgba(255,255,255,0.55)';
  for (const [a, b] of POSE_EDGES) if (ok(a) && ok(b)) { ctx.beginPath(); ctx.moveTo(...P(a)); ctx.lineTo(...P(b)); ctx.stroke(); }
  for (const [s, col] of [[LH, '#38bdf8'], [RH, '#f59e0b']]) {
    if (!ok(s)) continue;
    ctx.strokeStyle = col;
    for (const [a, b] of HAND_EDGES) { ctx.beginPath(); ctx.moveTo(...P(s + a)); ctx.lineTo(...P(s + b)); ctx.stroke(); }
    ctx.fillStyle = '#fff';
    for (let i = 0; i < NUM_HAND; i++) { ctx.beginPath(); ctx.arc(...P(s + i), 3, 0, 7); ctx.fill(); }
  }
  canvas.classList.toggle('signing', signing);
}

// ------------------------------------------------------------------ UI
function renderGlosses() {
  $('glosses').innerHTML = state.glosses.length
    ? state.glosses.map(g => `<span class="chip">${g}</span>`).join('')
    : '<span class="muted">Signs you make appear here…</span>';
}
function renderTop(top) {
  const unsure = top[0][1] < state.threshold;
  $('top').innerHTML = (unsure
    ? `<p class="unsure">Not sure what that was, so nothing was added. The sign may not be in the vocabulary below.</p>`
    : '') + top.map(([l, p], i) => `
    <div class="bar ${i === 0 && p >= state.threshold ? 'hit' : ''}">
      <span class="lbl">${l}</span><span class="track"><span style="width:${(p * 100).toFixed(1)}%"></span></span>
      <span class="pct">${(p * 100).toFixed(0)}%</span></div>`).join('');
}
function finishSentence() {
  if (!state.glosses.length) return;
  const text = glossToText(state.glosses);
  $('sentence').textContent = text;
  $('history').insertAdjacentHTML('afterbegin', `<li>${text}</li>`);
  if (state.speak && 'speechSynthesis' in window) speechSynthesis.speak(new SpeechSynthesisUtterance(text));
  state.glosses = []; renderGlosses();
}
function renderVocab(filter = '') {
  const f = filter.trim().toLowerCase();
  const list = labels.filter(l => l.toLowerCase().includes(f));
  $('vocab').innerHTML = list.map(l =>
    `<a class="word" target="_blank" rel="noopener" href="https://www.signasl.org/sign/${encodeURIComponent(l)}">${l}</a>`).join('');
  $('vocabCount').textContent = `${labels.length} signs`;
}

// ------------------------------------------------------------------ main loop
let lastTs = -1, frames = 0, fpsT = performance.now();
async function loop() {
  if (!state.running) return;
  if (video.readyState >= 2) {
    const ts = Math.max(Math.round(performance.now()), lastTs + 1); lastTs = ts;
    const aspect = video.videoWidth / video.videoHeight;
    const f = toFrame(pose.detectForVideo(video, ts), hands.detectForVideo(video, ts), aspect);
    const seg = segmenter.push(f);
    draw(f, aspect, segmenter.active);
    if (seg) {
      const top = await predict(seg);
      renderTop(top);
      if (top[0][1] >= state.threshold) {
        state.glosses.push(top[0][0]); state.lastSignAt = performance.now(); renderGlosses();
      }
    }
    if (state.glosses.length && !segmenter.active && performance.now() - state.lastSignAt > 2000) finishSentence();
    setStatus(segmenter.active ? 'Signing…' : `Watching · ${state.fps} fps`, segmenter.active ? 'live' : 'ok');
    frames++;
    if (performance.now() - fpsT > 1000) { state.fps = frames; frames = 0; fpsT = performance.now(); }
  }
  requestAnimationFrame(loop);
}

$('start').onclick = async () => {
  if (state.running) {
    state.running = false; video.srcObject?.getTracks().forEach(t => t.stop());
    $('start').textContent = 'Start camera'; setStatus('Paused', ''); return;
  }
  try {
    video.srcObject = await navigator.mediaDevices.getUserMedia({ video: { width: 960, height: 540 }, audio: false });
    await video.play();
    canvas.width = video.videoWidth; canvas.height = video.videoHeight;
    $('placeholder').hidden = true;
    state.running = true; $('start').textContent = 'Stop camera'; segmenter = new Segmenter(); loop();
  } catch (e) { setStatus('Camera blocked: allow camera access and retry', 'err'); }
};
$('clear').onclick = () => { state.glosses = []; renderGlosses(); $('sentence').textContent = '—'; $('top').innerHTML = ''; segmenter.reset(); };
$('done').onclick = finishSentence;
$('threshold').oninput = e => { state.threshold = +e.target.value; $('thVal').textContent = `${Math.round(state.threshold * 100)}%`; };
$('speak').onchange = e => { state.speak = e.target.checked; };
$('search').oninput = e => renderVocab(e.target.value);
renderGlosses();
loadAll().catch(e => { console.error(e); setStatus('Failed to load: ' + e.message, 'err'); });
