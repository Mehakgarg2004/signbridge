# SignBridge — 12-Week Build Plan

The codebase is already working end to end. The plan is to get real data through it,
then make each stage measurably better and record numbers along the way. **Every
improvement you measure becomes a résumé bullet.**

## Phase 1 — Baseline on real data (weeks 1–2)
- [ ] Install, run `pytest`, run the synthetic smoke test
- [ ] Download WLASL (or INCLUDE), then run `prepare_*` and `extract_keypoints.py`
- [ ] Look at 10 extracted clips. The extraction log reports hand-visibility rate; drop clips where hands are rarely visible
- [ ] Train the default config on WLASL100 and record top-1/top-5 → **baseline number**
- [ ] Push to GitHub with this README

## Phase 2 — Make the model better (weeks 3–5)
Run each change as a separate experiment and record it in a results table (W&B: `train.wandb=true`).
- [ ] Ablation: remove velocity / hand-local features / augmentation one at a time and measure each
- [ ] Add lip and eyebrow landmarks (FaceLandmarker), since facial grammar matters
- [ ] Try a 1D-conv + Transformer hybrid (conv front-end for local motion)
- [ ] Mixup / CutMix on sequences; longer training with EMA weights
- [ ] Scale up: WLASL300 → WLASL1000
- [ ] Optional: compare with a pixel baseline (VideoMAE fine-tune) to justify keypoints

## Phase 3 — Real-time system (weeks 6–7)
- [ ] Record 20–30 clips × 15–25 everyday signs of your own; fine-tune on these on top of WLASL
- [ ] Tune `Segmenter` thresholds; measure the segmentation F1 on 5 recorded sentences
- [ ] Measure end-to-end latency (camera → speech) and FPS; profile MediaPipe vs model
- [ ] Record a 60-second demo video for LinkedIn and your GitHub README

## Phase 4 — Language layer (weeks 8–9)
- [ ] Fine-tune T5-small on ASLG-PC12 and report BLEU (`scripts/train_gloss2text.py`)
- [ ] Compare rules vs T5 vs LLM on 50 gloss sequences (BLEU + your own human rating)
- [ ] Optional: Hindi/Punjabi output, by sending the English through IndicTrans2 (this links to your NMT project)

## Phase 5 — Research stretch (weeks 10–11, choose one)
- [ ] **Continuous recognition:** train with CTC loss on a continuous dataset (e.g. How2Sign keypoints) so no pauses are needed between signs
- [ ] **Cross-lingual transfer:** pretrain on ASL, fine-tune on Indian Sign Language with 10% of the data, and plot accuracy vs. data fraction
- [ ] **On-device:** run the INT8 ONNX model in the browser (onnxruntime-web + MediaPipe JS) or in an Android app

## Phase 6 — Ship it (week 12)
- [ ] Hugging Face Space with the Gradio app plus a model card
- [ ] Clean README: architecture diagram, results table, demo GIF, limitations
- [ ] Optional: a 4-page write-up on arXiv or a workshop paper if Phase 5 gave a clear result

---

## Résumé entry template (fill X with your measured numbers)

**SignBridge: Real-Time Sign Language to Speech Translator** · *Month Year*
*Technologies: Python, PyTorch, MediaPipe, Transformers, T5, ONNX Runtime, OpenCV, Gradio*
- Built a real-time system that translates sign language from a webcam into spoken English, using a pipeline of landmark extraction, a Transformer recogniser, a T5 gloss-to-sentence model and TTS
- Designed a 530-d pose and hand landmark representation with spatio-temporal augmentation, reaching **X% top-1 on WLASL100** (+Y pts over baseline, with ablations)
- Built a motion-based sign segmenter and a T5 gloss→English translator fine-tuned on 87K ASLG-PC12 pairs (**BLEU X**)
- Exported to ONNX with INT8 quantisation (**3× smaller, ~1 ms/sign on CPU**) and deployed a live demo on Hugging Face Spaces

Only list numbers you actually measured. Interviewers will ask how you got them.
