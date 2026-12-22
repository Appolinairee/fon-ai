"""Traduction fon → français.

Deux implémentations interchangeables :
- GoogleTranslator : endpoint gtx grand public (meilleure qualité mesurée,
  dépendance réseau, usage non officiel).
- NllbTranslator : NLLB-200 local via transformers (offline, qualité moindre).

Le pipeline choisit via la factory `build_translator`.
"""
from __future__ import annotations

import json
import os
import urllib.parse
import urllib.request


class MtError(RuntimeError):
    pass


# ------------------------------------------------------------------ Google
class GoogleTranslator:
    """Endpoint translate.googleapis.com/translate_a/single (client=gtx)."""

    name = "google"

    def __init__(self, timeout: float = 30.0) -> None:
        self.timeout = timeout

    def translate(self, text: str) -> str:
        text = (text or "").strip()
        if not text:
            return ""
        q = urllib.parse.quote(text)
        url = (
            "https://translate.googleapis.com/translate_a/single"
            f"?client=gtx&sl=fon&tl=fr&dt=t&q={q}"
        )
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        try:
            data = json.loads(
                urllib.request.urlopen(req, timeout=self.timeout).read()
            )
        except Exception as exc:  # noqa: BLE001 — frontière réseau
            raise MtError(f"google translate: {exc}") from exc
        return "".join(seg[0] for seg in data[0] if seg[0]).strip()


# -------------------------------------------------------------------- NLLB
class NllbTranslator:
    """NLLB-200 Distilled (600M par défaut) en local, fon_Latn → fra_Latn."""

    name = "nllb"

    def __init__(
        self,
        model_id: str | None = None,
        local_dir: str | None = None,
        max_length: int = 256,
    ) -> None:
        self.model_id = model_id or os.environ.get(
            "FONVOICE_MT_MODEL", "facebook/nllb-200-distilled-600M"
        )
        self.local_dir = local_dir
        self.max_length = max_length
        self._tok = None
        self._model = None

    def _load(self):
        if self._model is not None:
            return self._tok, self._model
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        src = self.local_dir or self.model_id
        self._tok = AutoTokenizer.from_pretrained(src)
        dtype = torch.bfloat16 if "3b" in self.model_id or "1.3b" in self.model_id.lower() else torch.float32
        self._model = AutoModelForSeq2SeqLM.from_pretrained(src, dtype=dtype).eval()
        return self._tok, self._model

    def translate(self, text: str) -> str:
        text = (text or "").strip()
        if not text:
            return ""
        tok, model = self._load()
        tok.src_lang = "fon_Latn"
        tok.tgt_lang = "fra_Latn"
        enc = tok(
            text, return_tensors="pt", padding=True,
            truncation=True, max_length=self.max_length,
        )
        bos = tok.convert_tokens_to_ids("fra_Latn")
        kwargs = {"forced_bos_token_id": bos} if bos is not None and bos >= 0 else {}
        import torch
        with torch.no_grad():
            out = model.generate(
                **enc, max_new_tokens=160, do_sample=False, **kwargs
            )
        return tok.decode(out[0], skip_special_tokens=True).strip()


# ------------------------------------------------------------- fallback MT
class FallbackTranslator:
    """Essaie le traducteur primaire, bascule sur le secondaire en cas d'erreur."""

    def __init__(self, primary, secondary) -> None:
        self.primary, self.secondary = primary, secondary
        self.name = f"{getattr(primary, 'name', '?')}+{getattr(secondary, 'name', '?')}"
        self.used = None

    def translate(self, text: str) -> str:
        try:
            self.used = getattr(self.primary, "name", "primary")
            return self.primary.translate(text)
        except Exception:
            self.used = getattr(self.secondary, "name", "secondary")
            return self.secondary.translate(text)


def build_translator(kind: str | None = None):
    """Factory : 'google' | 'nllb' | 'fallback' (google → nllb)."""
    kind = kind or os.environ.get("FONVOICE_MT", "fallback")
    if kind == "google":
        return GoogleTranslator()
    if kind == "nllb":
        return NllbTranslator()
    return FallbackTranslator(
        GoogleTranslator(),
        NllbTranslator(local_dir=os.environ.get("FONVOICE_NLLB_DIR") or None),
    )
