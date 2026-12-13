# 🤟 SignBridge — Real-Time Sign Language → Text → Speech

**▶ Live demo (runs entirely in your browser): https://mehakgarg2004.github.io/signbridge/**

SignBridge watches a signer through a normal webcam, recognises each sign, turns the
sequence of signs into a grammatical sentence and speaks it aloud. It runs in real time on a
laptop CPU because the model works on **body and hand landmarks** instead of raw pixels.

```
 webcam ──► MediaPipe pose + hands ──► 67 landmarks/frame ──► segmenter ──► Transformer ──► glosses
                                                                                   │
                         speaker ◄── TTS ◄── sentence ◄── gloss→text (rules / T5 / LLM) ◄┘
```

| Stage | What it does | File |
|---|---|---|
| Landmarks | 25 upper-body + 2×21 hand points per frame; hands matched to wrists, aspect-corrected | `keypoints.py` |
| Features | shoulder-normalised coords + hand-shape coords + velocity + hand flags (530-d) | `features.py` |
| Augmentation | rotation/scale/shear, speed change, frame drop, mirror with L/R swap, hand dropout | `features.py` |
| Model | 4-layer pre-norm Transformer with [CLS] token, padding-masked (3.4M params) | `model.py` |
| Segmentation | splits a live stream into signs using hand presence + wrist motion | `realtime.py` |
| Gloss → sentence | rule-based, fine-tuned T5 (ASLG-PC12), or any OpenAI-compatible LLM | `gloss2text.py` |
| Deployment | ONNX export with parity check, INT8 quantisation, latency benchmark | `export_onnx.py` |
| Web app | in-browser MediaPipe JS + ONNX Runtime Web + Web Speech; JS feature port verified against Python | `web/` |
| Training at scale | self-contained Kaggle notebook: WLASL landmark extraction → GPU training → eval → ONNX | `kaggle/` |
| Demos | OpenCV webcam app, Gradio web app (Hugging Face Spaces ready) | `realtime.py`, `app/` |

---

## 1. Install

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
pytest -q                                              # 10 tests, ~2 s
```
MediaPipe model files (~10 MB) download automatically to `~/.cache/signbridge` on first use.

## 2. Check that everything runs (1 minute, no data needed)

```bash
python scripts/make_synthetic.py --out data/synthetic
python -m signbridge.train --config configs/smoke.yaml
python -m signbridge.export_onnx --ckpt runs/smoke/best.pt --out export_smoke --int8
python scripts/benchmark.py --ckpt runs/smoke/best.pt --onnx-dir export_smoke
```

## 3. Get real data

**Option A: WLASL (American Sign Language, the standard benchmark)**
1. Download the Kaggle dataset `risangbaskoro/wlasl-processed` (videos + `WLASL_v0.3.json`).
2. Build the manifest:
   ```bash
   python scripts/prepare_wlasl.py --json wlasl/WLASL_v0.3.json --videos wlasl/videos \
       --top-k 100 --out data/wlasl100_videos.csv
   ```

**Option B: INCLUDE (Indian Sign Language, 263 signs, ~4,300 videos)**
Download it from Zenodo (search "INCLUDE Indian Sign Language dataset"), then:
```bash
python scripts/prepare_folder.py --root data/INCLUDE --out data/include_videos.csv
```

**Option C: Your own vocabulary (best for a live demo)**
```bash
python scripts/record_signs.py --words hello thank_you help water yes no please sorry --clips 25
python scripts/prepare_folder.py --root data/custom --out data/custom_videos.csv
```
Tip: mix options A/B with your own clips. A model trained only on dataset videos often
struggles with *your* camera and lighting.

## 4. Extract landmarks → train → evaluate

```bash
python scripts/extract_keypoints.py --videos data/wlasl100_videos.csv --out data/keypoints --workers 4
python -m signbridge.train --config configs/default.yaml \
    --set data.manifest=data/keypoints/manifest.csv output_dir=runs/wlasl100
python -m signbridge.evaluate --ckpt runs/wlasl100/best.pt \
    --manifest data/keypoints/manifest.csv --split test
```
Training a 100-class model on keypoints takes minutes on a free Colab/Kaggle GPU and is
feasible on a CPU. The evaluation step writes `eval_test.json` (top-1/top-5, per-class accuracy,
most-confused pairs) and `confusion_test.png`.

## 5. Export and run live

```bash
python -m signbridge.export_onnx --ckpt runs/wlasl100/best.pt --out export --int8
python -m signbridge.realtime --model export/model.int8.onnx --mirror
#   q = quit · c = clear · space = finish sentence now
```
Better sentences:
```bash
# fine-tune T5 on ASLG-PC12 gloss→English pairs (GPU recommended)
pip install -e ".[gloss]"
python scripts/train_gloss2text.py --model t5-small --out runs/gloss2text
python -m signbridge.realtime --model export/model.int8.onnx --gloss-backend t5 --gloss-model runs/gloss2text
# or use an LLM:  export OPENAI_API_KEY=...;  --gloss-backend llm
```

Web demo / Hugging Face Space:
```bash
SIGNBRIDGE_MODEL=export/model.onnx python app/gradio_app.py
```

---

## Web app

`web/` is a static site (GitHub Pages). Landmarks are tracked with MediaPipe Tasks JS, the
exported ONNX model runs in WebAssembly, and sentences are spoken with the Web Speech API, so
the video never leaves the device. `web/features.js` is a line-for-line port of
`features.py`; `web/test/parity.mjs` checks it against Python (features within 3e-5,
logits within 5e-6, identical segmentation).

```bash
cd web && python -m http.server 8000      # open http://localhost:8000
```

## Results

| Dataset | Classes | Train / Val / Test clips | Test top-1 | Test top-5 | Model | Latency (CPU) |
|---|---|---|---|---|---|---|
| WLASL100 | 100 | 748 / 165 / 100 | **71.0%** | **90.0%** | 3.4M params · 3.6 MB INT8 ONNX | 4.3 ms / sign |

Trained on CPU in a Kaggle notebook (`kaggle/signbridge_wlasl.ipynb`): 1,013 clips → MediaPipe
landmarks → 164 epochs (early-stopped; best val top-1 72.7% at epoch 124). The test split is the official
WLASL100 test split and was never used for model selection. ONNX export matches PyTorch to 2e-6;
INT8 quantisation shrinks the model 3.8× (13.7 → 3.6 MB) with 100% argmax agreement and
cuts latency from 5.2 to 4.3 ms (median, 48 frames, including feature building).

![Confusion matrix](docs/results/confusion_test.png)

Full per-class accuracy and most-confused pairs: [`docs/results/eval_test.json`](docs/results/eval_test.json);
training curve: [`docs/results/log.csv`](docs/results/log.csv).
For context, published pose-based models report roughly 60–80% top-1 on WLASL100
(pixel-based I3D ≈ 65.9%).

## Project structure
```
configs/        default.yaml (real data) · smoke.yaml (synthetic)
src/signbridge/ keypoints · features · data · model · train · evaluate · inference
                export_onnx · realtime · gloss2text · tts
scripts/        prepare_wlasl · prepare_folder · record_signs · extract_keypoints
                make_synthetic · benchmark · train_gloss2text
app/            gradio_app.py
tests/          test_pipeline.py
docs/           ROADMAP.md
```

## Limitations
- This recognises *isolated* signs and chains them. True continuous sign-language translation
  (no pauses between signs) is an open research problem; see roadmap phase 5 (CTC).
- Facial expressions carry grammar in sign languages; this version uses only pose and hands.
- Accuracy drops for signers, cameras and lighting unlike the training data.
