"""Synthèse vocale française.

Implémentation : Kokoro-82M (Apache-2.0, CPU-friendly, voix `ff_*` françaises).
Le modèle se charge à la première utilisation (~300 Mo de poids).
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

TARGET_SR = 24000  # Kokoro sort en 24 kHz


class TtsError(RuntimeError):
    pass


class KokoroTts:
    """TTS français via kokoro + misaki (G2P français)."""

    name = "kokoro"

    def __init__(self, voice: str | None = None, lang: str = "f") -> None:
        self.voice = voice or os.environ.get("FONVOICE_TTS_VOICE", "ff_siwis")
        self.lang = lang
        self._pipeline = None

    def _load(self):
        if self._pipeline is not None:
            return self._pipeline
        try:
            from kokoro import KPipeline
        except ImportError as exc:
            raise TtsError(
                "kokoro non installé : pip install kokoro misaki[fr]"
            ) from exc
        self._pipeline = KPipeline(lang_code=self.lang)
        return self._pipeline

    @staticmethod
    def _sentences(text: str) -> list[str]:
        """Découpe en phrases pour un premier chunk plus précoce."""
        import re
        parts = re.split(r"(?<=[.!?…])\s+", text.strip())
        return [p for p in parts if p.strip()]

    def synthesize_chunks(self, text: str):
        """Génère le PCM par morceaux (int16, 24 kHz) au fur et à mesure.

        Le texte est découpé en phrases : le premier chunk correspond à la
        première phrase, disponible bien avant la fin de la synthèse totale.
        """
        sents = self._sentences(text or "")
        if not sents:
            return
        pipe = self._load()
        for sent in sents:
            for _gs, _ps, audio in pipe(sent, voice=self.voice):
                a = np.asarray(audio, dtype=np.float32)
                if len(a):
                    pcm = np.clip(a, -1.0, 1.0)
                    yield (pcm * 32767.0).astype(np.int16)

    def synthesize(self, text: str) -> tuple[np.ndarray, int]:
        """texte → (float32 mono, sample_rate)."""
        chunks = list(self.synthesize_chunks(text))
        if not chunks:
            return np.zeros(0, dtype=np.float32), TARGET_SR
        pcm = np.concatenate(chunks).astype(np.float32) / 32767.0
        return pcm, TARGET_SR


def build_tts(kind: str | None = None):
    kind = kind or os.environ.get("FONVOICE_TTS", "kokoro")
    if kind == "kokoro":
        return KokoroTts()
    raise TtsError(f"TTS inconnu: {kind}")
