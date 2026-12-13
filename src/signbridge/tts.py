"""Non-blocking text-to-speech so the camera loop never stalls."""
from __future__ import annotations

import queue
import threading


class Speaker:
    def __init__(self, rate: int = 170, enabled: bool = True):
        self.enabled = enabled
        self._q: queue.Queue[str | None] = queue.Queue()
        self._rate = rate
        if enabled:
            threading.Thread(target=self._worker, daemon=True).start()

    def _worker(self):
        try:
            import pyttsx3
        except ImportError:
            print("[tts] pyttsx3 not installed; speech disabled (pip install pyttsx3)")
            return
        while True:
            text = self._q.get()
            if text is None:
                return
            try:  # a fresh engine per utterance avoids pyttsx3 run-loop hangs
                eng = pyttsx3.init()
                eng.setProperty("rate", self._rate)
                eng.say(text)
                eng.runAndWait()
                eng.stop()
            except Exception as e:
                print(f"[tts] {e}")

    def say(self, text: str):
        if self.enabled and text:
            self._q.put(text)

    def close(self):
        self._q.put(None)
