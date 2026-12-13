"""Web demo (runs locally or on Hugging Face Spaces).

    pip install gradio
    SIGNBRIDGE_MODEL=export/model.onnx python app/gradio_app.py

Upload or record a clip of one sign -> top-5 predictions.
Upload a clip of several signs -> segmented glosses + a sentence.
"""
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from signbridge.gloss2text import GlossTranslator  # noqa: E402
from signbridge.inference import Predictor  # noqa: E402
from signbridge.keypoints import extract_video  # noqa: E402
from signbridge.realtime import Segmenter  # noqa: E402

MODEL = os.environ.get("SIGNBRIDGE_MODEL", "export/model.onnx")
predictor = Predictor(MODEL)
translator = GlossTranslator(os.environ.get("SIGNBRIDGE_GLOSS_BACKEND", "rules"),
                             os.environ.get("SIGNBRIDGE_GLOSS_MODEL"))


def single(video):
    if video is None:
        return {}
    seq = extract_video(video, pose_model="pose_lite")
    if len(seq) == 0:
        return {"no frames": 1.0}
    return dict(predictor.predict(seq, top_k=5))


def sentence(video, threshold):
    if video is None:
        return "", ""
    seq = extract_video(video, pose_model="pose_lite")
    seg, glosses = Segmenter(), []
    for frame in np.concatenate([seq, np.full((10, *seq.shape[1:]), np.nan, np.float32)]):
        s = seg.push(frame)
        if s is not None:
            label, p = predictor.predict(s, top_k=1)[0]
            if p >= threshold:
                glosses.append(label)
    return " ".join(glosses), translator(glosses)


def build():
    import gradio as gr
    with gr.Blocks(title="SignBridge") as demo:
        gr.Markdown("# 🤟 SignBridge\nSign language → text → speech, running on body/hand landmarks.")
        with gr.Tab("Single sign"):
            v = gr.Video(sources=["upload", "webcam"])
            out = gr.Label(num_top_classes=5)
            gr.Button("Recognise").click(single, v, out)
        with gr.Tab("Sentence"):
            v2 = gr.Video(sources=["upload", "webcam"])
            th = gr.Slider(0, 1, 0.45, label="confidence threshold")
            g = gr.Textbox(label="glosses")
            s = gr.Textbox(label="sentence")
            gr.Button("Translate").click(sentence, [v2, th], [g, s])
    return demo


if __name__ == "__main__":
    build().launch()
