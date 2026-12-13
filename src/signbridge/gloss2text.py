"""Turn a sequence of recognised glosses into a natural sentence.

Sign languages have their own grammar ("ME STORE GO YESTERDAY" ->
"I went to the store yesterday."), so word-by-word output reads badly.

Backends:
    rules  - offline, dependency-free cleanup (default fallback)
    t5     - a seq2seq model fine-tuned with scripts/train_gloss2text.py
    llm    - any OpenAI-compatible chat API (OPENAI_API_KEY / OPENAI_BASE_URL)
"""
from __future__ import annotations

import json
import os
import re
import urllib.request

_PRONOUNS = {"ME": "I", "IX-1": "I", "MY": "my", "YOU": "you", "IX-2": "you",
             "HE": "he", "SHE": "she", "IX-3": "they", "WE": "we", "THEY": "they"}
_QUESTION = {"WHAT", "WHERE", "WHO", "WHY", "HOW", "WHEN", "WHICH"}


def rules(glosses: list[str]) -> str:
    if not glosses:
        return ""
    words = []
    for g in glosses:
        g = g.strip().upper()
        if words and g == words[-1].upper():  # drop accidental repeats
            continue
        w = _PRONOUNS.get(g, g.replace("-", " ").replace("_", " ").lower())
        words.append(w)
    text = " ".join(words)
    text = re.sub(r"\bi\b", "I", text)
    text = text[0].upper() + text[1:]
    end = "?" if any(g.upper() in _QUESTION for g in glosses) else "."
    return text + end


class GlossTranslator:
    def __init__(self, backend: str = "rules", model_path: str | None = None,
                 llm_model: str = "gpt-4o-mini"):
        self.backend = backend
        self.llm_model = llm_model
        if backend == "t5":
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
            if not model_path:
                raise ValueError("t5 backend needs model_path")
            self.tok = AutoTokenizer.from_pretrained(model_path)
            self.model = AutoModelForSeq2SeqLM.from_pretrained(model_path).eval()

    def __call__(self, glosses: list[str]) -> str:
        if not glosses:
            return ""
        try:
            if self.backend == "t5":
                return self._t5(glosses)
            if self.backend == "llm":
                return self._llm(glosses)
        except Exception as e:  # never break the live demo
            print(f"[gloss2text] {self.backend} failed ({e}); using rules")
        return rules(glosses)

    def _t5(self, glosses):
        import torch
        enc = self.tok("translate gloss to english: " + " ".join(glosses), return_tensors="pt")
        with torch.no_grad():
            out = self.model.generate(**enc, max_new_tokens=48, num_beams=4)
        return self.tok.decode(out[0], skip_special_tokens=True)

    def _llm(self, glosses):
        key = os.environ["OPENAI_API_KEY"]
        base = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
        body = {
            "model": self.llm_model,
            "temperature": 0,
            "messages": [
                {"role": "system", "content": (
                    "You convert sign-language glosses (uppercase words in signing order) into one "
                    "short, natural English sentence. Keep the meaning; do not add new facts. "
                    "Reply with the sentence only.")},
                {"role": "user", "content": "ME STORE GO YESTERDAY"},
                {"role": "assistant", "content": "I went to the store yesterday."},
                {"role": "user", "content": " ".join(glosses)},
            ],
        }
        req = urllib.request.Request(f"{base}/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Authorization": f"Bearer {key}",
                                              "Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=10) as r:
            return json.load(r)["choices"][0]["message"]["content"].strip()
