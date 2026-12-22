"""Pipeline vocal : audio fon → texte fon → français → réponse → audio FR.

Étapes instrumentées (latence par étape) et tolérantes : une étape peut être
neutralisée (ex. LLM absent → on renvoie juste la traduction).
"""
from __future__ import annotations

import base64
import queue
import re
import threading
import time
from dataclasses import dataclass, field

import numpy as np

from . import asr as asr_mod
from . import llm as llm_mod
from . import mt as mt_mod
from . import tts as tts_mod
from .audio import prepare_for_asr, write_wav


@dataclass
class StepResult:
    name: str
    seconds: float
    ok: bool
    detail: str = ""


@dataclass
class PipelineResult:
    fon_text: str = ""
    french_text: str = ""
    answer: str = ""
    audio_french: np.ndarray | None = None
    sample_rate: int = 24000
    steps: list[StepResult] = field(default_factory=list)

    @property
    def total_seconds(self) -> float:
        return sum(s.seconds for s in self.steps)

    def to_dict(self) -> dict:
        return {
            "fon_text": self.fon_text,
            "french_text": self.french_text,
            "answer": self.answer,
            "total_seconds": round(self.total_seconds, 3),
            "steps": [
                {"name": s.name, "seconds": round(s.seconds, 3), "ok": s.ok, "detail": s.detail}
                for s in self.steps
            ],
        }


class VoicePipeline:
    """Orchestre ASR → MT → LLM → TTS."""

    def __init__(
        self,
        asr=None,
        translator=None,
        llm=None,
        tts=None,
        answer_enabled: bool = True,
        synth_enabled: bool = True,
        stream_llm_tts: bool = True,
    ) -> None:
        self.asr = asr if asr is not None else asr_mod.W1AugAsr()
        self.translator = translator if translator is not None else mt_mod.build_translator()
        self.llm = llm  # None = tentative de build lazy
        self.tts = tts if tts is not None else (tts_mod.build_tts() if synth_enabled else None)
        self.answer_enabled = answer_enabled
        self.synth_enabled = synth_enabled
        self.stream_llm_tts = stream_llm_tts
        self._llm = llm  # None jusqu'à utilisation

    # ------------------------------------------------------------------ run
    def run(self, audio_bytes: bytes, audio_name: str = "out.wav",
            on_event=None, history: list[dict] | None = None) -> PipelineResult:
        res = PipelineResult()
        emit = on_event or (lambda *a, **k: None)

        # 1) ASR fon
        t0 = time.time()
        emit("asr", "start")
        try:
            audio = prepare_for_asr(audio_bytes)
            fon_text = self.asr.transcribe(audio)
            res.fon_text = fon_text
            dt = time.time() - t0
            res.steps.append(StepResult("asr", dt, True, f"{len(fon_text)} chars"))
            emit("asr", "done", seconds=round(dt, 2), text=fon_text)
        except Exception as exc:  # noqa: BLE001
            dt = time.time() - t0
            res.steps.append(StepResult("asr", dt, False, str(exc)))
            emit("asr", "error", seconds=round(dt, 2), detail=str(exc))
            return res
        if not fon_text:
            res.steps.append(StepResult("asr", 0.0, False, "transcription vide"))
            emit("asr", "error", detail="transcription vide")
            return res

        # 2) MT fon → fr
        t0 = time.time()
        emit("mt", "start")
        try:
            french = self.translator.translate(fon_text)
            res.french_text = french
            dt = time.time() - t0
            res.steps.append(StepResult("mt", dt, True, getattr(self.translator, "used", getattr(self.translator, "name", ""))))
            emit("mt", "done", seconds=round(dt, 2), text=french)
        except Exception as exc:  # noqa: BLE001
            dt = time.time() - t0
            res.steps.append(StepResult("mt", dt, False, str(exc)))
            emit("mt", "error", seconds=round(dt, 2), detail=str(exc))
            return res
        if not french:
            res.steps.append(StepResult("mt", 0.0, False, "traduction vide"))
            emit("mt", "error", detail="traduction vide")
            return res

        # 3+4) LLM → TTS : mode streaming (tokens LLM → phrases → audio)
        # si tout est disponible, sinon cascade séquentielle.
        client = None
        if self.answer_enabled:
            try:
                client = self._get_llm()
            except Exception:  # noqa: BLE001
                client = None
        streamed = False
        if (
            self.stream_llm_tts and on_event is not None
            and client is not None and self.synth_enabled
            and self.tts is not None
            and hasattr(client, "chat_stream")
            and hasattr(self.tts, "synthesize_chunks")
        ):
            streamed = self._stream_llm_tts(res, client, emit, history)

        if not streamed:
            # 3) LLM : réponse en français (optionnel)
            if self.answer_enabled:
                t0 = time.time()
                emit("llm", "start")
                try:
                    client = client or self._get_llm()
                    answer = llm_mod.answer_in_french(
                        client, french, history, res.fon_text)
                    res.answer = answer
                    dt = time.time() - t0
                    res.steps.append(StepResult("llm", dt, True, client.provider))
                    emit("llm", "done", seconds=round(dt, 2), text=answer, provider=client.provider)
                except Exception as exc:  # noqa: BLE001
                    dt = time.time() - t0
                    res.steps.append(StepResult("llm", dt, False, str(exc)))
                    emit("llm", "error", seconds=round(dt, 2), detail=str(exc))
            else:
                res.answer = res.french_text
                emit("llm", "skip", text=res.french_text)

            # 4) TTS français (sur la réponse si LLM, sinon la traduction)
            self._synth_stage(res, res.answer or res.french_text, emit)

        emit("done", "ok")
        return res

    # ------------------------------------------------------- TTS partagé
    def _synth_stage(self, res: PipelineResult, spoken: str, emit) -> None:
        """TTS séquentiel : texte complet → chunks audio émis."""
        if not (self.synth_enabled and spoken):
            emit("tts", "skip")
            return
        t0 = time.time()
        emit("tts", "start", chars=len(spoken))
        try:
            tts = self.tts or tts_mod.build_tts()
            self.tts = tts
            sr = tts_mod.TARGET_SR
            parts = []
            if hasattr(tts, "synthesize_chunks"):
                n = 0
                for pcm16 in tts.synthesize_chunks(spoken):
                    parts.append(pcm16.astype(np.float32) / 32767.0)
                    n += 1
                    emit("tts", "chunk", pcm_b64=base64.b64encode(
                        pcm16.tobytes()).decode("ascii"), index=n)
            else:
                audio_out, sr = tts.synthesize(spoken)
                parts.append(audio_out)
            if parts and parts[0] is not None and len(parts[0]):
                res.audio_french = np.concatenate(parts)
                res.sample_rate = sr
            dt = time.time() - t0
            res.steps.append(StepResult("tts", dt, True, tts.name))
            emit("tts", "done", seconds=round(dt, 2))
        except Exception as exc:  # noqa: BLE001
            dt = time.time() - t0
            res.steps.append(StepResult("tts", dt, False, str(exc)))
            emit("tts", "error", seconds=round(dt, 2), detail=str(exc))

    # ------------------------------------------- LLM stream → TTS pipeline
    _SENT_END = re.compile(r'[.!?…]+["\'»)\]]*\s+')

    def _stream_llm_tts(self, res: PipelineResult, client, emit,
                        history: list[dict] | None = None) -> bool:
        """LLM SSE → découpage en phrases → TTS incrémental (thread dédié).

        Retourne True si le mode streaming a été utilisé (même en cas
        d'erreur partielle — les events d'erreur sont émis).
        """
        tts = self.tts
        sent_q: queue.Queue = queue.Queue()
        pcm_parts: list[np.ndarray] = []
        tts_state = {"t0": None, "error": None, "done": threading.Event()}
        emit_lock = threading.Lock()

        def emit_safe(*a, **kw):
            with emit_lock:
                emit(*a, **kw)

        def tts_worker():
            try:
                while True:
                    sent = sent_q.get()
                    if sent is None:
                        break
                    if tts_state["t0"] is None:
                        tts_state["t0"] = time.time()
                        emit_safe("tts", "start", chars=len(sent))
                    for pcm16 in tts.synthesize_chunks(sent):
                        pcm_parts.append(pcm16.astype(np.float32) / 32767.0)
                        emit_safe("tts", "chunk", pcm_b64=base64.b64encode(
                            pcm16.tobytes()).decode("ascii"),
                            index=len(pcm_parts))
            except Exception as exc:  # noqa: BLE001
                tts_state["error"] = exc
            finally:
                tts_state["done"].set()

        worker = threading.Thread(target=tts_worker, daemon=True)
        worker.start()

        # ---- producteur : stream LLM → phrases → file
        t_llm = time.time()
        emit("llm", "start")
        messages = llm_mod._messages(res.french_text, history, res.fon_text)
        buffer = ""
        llm_error = None
        try:
            for tok in client.chat_stream(messages, max_tokens=160):
                res.answer += tok
                emit("llm", "delta", text=tok)
                buffer += tok
                while True:
                    m = self._SENT_END.search(buffer)
                    if not m:
                        break
                    sent = buffer[:m.end()].strip()
                    buffer = buffer[m.end():]
                    if sent:
                        sent_q.put(sent)
        except Exception as exc:  # noqa: BLE001
            llm_error = exc
        tail = buffer.strip()
        if tail:
            sent_q.put(tail)
        sent_q.put(None)
        worker.join()
        dt_llm = time.time() - t_llm

        # ---- bilan LLM
        if llm_error is not None:
            res.steps.append(StepResult("llm", dt_llm, False, str(llm_error)))
            emit("llm", "error", seconds=round(dt_llm, 2), detail=str(llm_error))
            res.answer = ""
        else:
            res.answer = res.answer.strip()
            res.steps.append(StepResult("llm", dt_llm, True, client.provider))
            emit("llm", "done", seconds=round(dt_llm, 2), text=res.answer,
                 provider=client.provider)

        # ---- bilan TTS
        if pcm_parts:
            res.audio_french = np.concatenate(pcm_parts)
            res.sample_rate = tts_mod.TARGET_SR
        if tts_state["t0"] is not None:
            dt_tts = time.time() - tts_state["t0"]
            if tts_state["error"] is not None:
                res.steps.append(StepResult("tts", dt_tts, False,
                                            str(tts_state["error"])))
                emit("tts", "error", seconds=round(dt_tts, 2),
                     detail=str(tts_state["error"]))
            else:
                res.steps.append(StepResult("tts", dt_tts, True, tts.name))
                emit("tts", "done", seconds=round(dt_tts, 2))
        elif not pcm_parts:
            emit("tts", "skip")
        return True

    def _get_llm(self):
        if self.llm is not None:
            return self.llm
        if self._llm is None:
            self._llm = llm_mod.LlmClient()
        return self._llm

    # ------------------------------------------------------------- helpers
    def save_audio(self, res: PipelineResult, path: str) -> str:
        if res.audio_french is None or len(res.audio_french) == 0:
            raise ValueError("pas d'audio produit")
        write_wav(res.audio_french, res.sample_rate, path)
        return path
