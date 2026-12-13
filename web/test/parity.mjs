// node web/test/parity.mjs <model.onnx> [logit_tolerance]
// Checks the JS feature pipeline + ONNX Runtime against Python reference outputs.
import fs from 'node:fs';
import ort from 'onnxruntime-node';
import { buildFeatures, trimIdle, fitLength, Segmenter, FEATURE_DIM, glossToText } from '../features.js';

const fx = JSON.parse(fs.readFileSync(new URL('./fixtures.json', import.meta.url)));
const toFrames = raw => raw.map(f => Float32Array.from(f.flat(), v => (v === null ? NaN : v)));
const sess = await ort.InferenceSession.create(process.argv[2]);

let worstF = 0, worstL = 0, argmaxOk = 0;
for (const c of fx.cases) {
  const seq = fitLength(trimIdle(toFrames(c.raw)), fx.max_len);
  const feat = buildFeatures(seq);
  const ref = c.feat.flat();
  if (ref.length !== feat.length) throw new Error(`length ${feat.length} vs ${ref.length}`);
  for (let i = 0; i < ref.length; i++) worstF = Math.max(worstF, Math.abs(ref[i] - feat[i]));
  const T = seq.length;
  const out = await sess.run({
    x: new ort.Tensor('float32', feat, [1, T, FEATURE_DIM]),
    pad_mask: new ort.Tensor('bool', new Uint8Array(T), [1, T]),
  });
  const lg = Array.from(out.logits.data);
  lg.forEach((v, i) => (worstL = Math.max(worstL, Math.abs(v - c.logits[i]))));
  const am = a => a.indexOf(Math.max(...a));
  argmaxOk += am(lg) === am(c.logits);
}
const seg = new Segmenter(), lens = [];
for (const f of toFrames(fx.stream)) { const o = seg.push(f); if (o) lens.push(o.length); }

console.log(`features max|diff| = ${worstF.toExponential(2)}`);
console.log(`logits   max|diff| = ${worstL.toExponential(2)} | argmax match ${argmaxOk}/${fx.cases.length}`);
console.log(`segmenter JS ${JSON.stringify(lens)} vs Python ${JSON.stringify(fx.seg_lens)}`);
console.log(`gloss: ${glossToText(['ME', 'WATER', 'WANT'])} | ${glossToText(['WHERE', 'YOU', 'LIVE'])}`);
const tolL = Number(process.argv[3] ?? 1e-2); // use ~5e-2 for INT8 (dynamically quantised) models
const ok = worstF < 1e-3 && worstL < tolL && argmaxOk === fx.cases.length && JSON.stringify(lens) === JSON.stringify(fx.seg_lens);
console.log(ok ? 'PARITY OK' : 'PARITY FAILED');
process.exit(ok ? 0 : 1);
