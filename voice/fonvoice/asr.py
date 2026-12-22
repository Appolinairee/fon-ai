"""ASR fon : wrapper paresseux du système w1-aug (ONNX int8 + KenLM).

Le système vit dans zindi-fongbe-asr/systems/w1aug (dataset Kaggle
tonyadande/fongbe-w1aug-system). Même interface Decoder que le système Daniel.
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np

DEFAULT_SYSTEM_ROOT = Path(
    os.environ.get(
        "FONVOICE_ASR_ROOT",
        "/home/appolinaire/Projects/zindi-fongbe-asr/systems/w1aug",
    )
)


class AsrError(RuntimeError):
    pass


class W1AugAsr:
    """Reconnaissance vocale fon → texte (tons conservés).

    Le Decoder est chargé à la première utilisation (lazy) pour ne pas
    pénaliser le démarrage de l'app quand l'ASR n'est pas sollicité.
    """

    def __init__(
        self,
        root: str | Path | None = None,
        beam: int = 50,
        alpha: float = 0.5,
        beta: float = 1.5,
        chunk_seconds: float = 10.0,
        overlap_seconds: float = 1.0,
    ) -> None:
        self.root = Path(root) if root else DEFAULT_SYSTEM_ROOT
        self.system_dir = self.root / "system"
        self.lm_path = self.root / "lm" / "4.bin"
        self.unigrams_path = self.root / "lm" / "words.unigrams.txt"
        self.beam, self.alpha, self.beta = beam, alpha, beta
        self.chunk_seconds, self.overlap_seconds = chunk_seconds, overlap_seconds
        self._decoder = None

    # ------------------------------------------------------------------ load
    def _load(self):
        if self._decoder is not None:
            return self._decoder
        if not self.system_dir.is_dir():
            raise AsrError(f"système ASR introuvable : {self.system_dir}")
        sys.path.insert(0, str(self.system_dir))
        try:
            from infer import Decoder  # noqa: WPS433 (import local volontaire)
        except ImportError as exc:
            raise AsrError(
                "dépendances ASR manquantes (onnxruntime/pyctcdecode/soundfile) "
                "— utiliser le venv de fongbe-challenge"
            ) from exc
        kwargs = {}
        if self.lm_path.is_file() and self.unigrams_path.is_file():
            kwargs = dict(
                lm=self.lm_path,
                unigrams=self.unigrams_path,
                beam=self.beam,
                alpha=self.alpha,
                beta=self.beta,
            )
        self._decoder = Decoder(
            system=self.system_dir,
            chunk_seconds=self.chunk_seconds,
            overlap_seconds=self.overlap_seconds,
            arena=True,
            mem_pattern=True,
            prepacking=False,
            **kwargs,
        )
        return self._decoder

    # -------------------------------------------------------------- transcribe
    def transcribe(self, audio: np.ndarray) -> str:
        """audio : float32 mono 16 kHz → texte fon (str)."""
        if audio is None or len(audio) == 0:
            return ""
        decoder = self._load()
        text = decoder(np.asarray(audio, dtype=np.float32))
        return (text or "").strip()

    @property
    def loaded(self) -> bool:
        return self._decoder is not None


def transcribe_file(asr: W1AugAsr, path_or_bytes) -> tuple[str, float]:
    """Helper : audio brut → (texte, secondes de calcul)."""
    from .audio import prepare_for_asr

    audio = prepare_for_asr(path_or_bytes)
    t0 = time.time()
    text = asr.transcribe(audio)
    return text, time.time() - t0
