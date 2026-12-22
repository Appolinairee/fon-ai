"""Webapp fon-voice : audio fon → transcription + traduction + réponse + audio FR.

Usage : python app.py  (port 8770)
"""
import json
import os
import queue
import sys
import threading
import time
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from flask import Flask, Response, jsonify, request, send_from_directory, stream_with_context

from fonvoice.pipeline import VoicePipeline
from fonvoice import audio as audio_utils

ROOT = Path(__file__).parent
OUT_DIR = ROOT / "web" / "out"
OUT_DIR.mkdir(parents=True, exist_ok=True)

app = Flask(__name__)
_pipe = None

# Mémoire conversationnelle : session_id → historique des tours (borné)
CONVS: dict[str, list[dict]] = {}
CONV_LOCK = threading.Lock()
MAX_TURNS = 8


def get_pipeline() -> VoicePipeline:
    global _pipe
    if _pipe is None:
        _pipe = VoicePipeline()
    return _pipe


def get_history(session_id: str | None) -> list[dict]:
    if not session_id:
        return []
    with CONV_LOCK:
        return list(CONVS.get(session_id, []))


def add_turn(session_id: str | None, user_text: str, assistant_text: str) -> None:
    if not session_id:
        return
    with CONV_LOCK:
        turns = CONVS.setdefault(session_id, [])
        turns.append({"user": user_text, "assistant": assistant_text})
        del turns[:-MAX_TURNS]


def warmup() -> None:
    """Pré-charge ASR + TTS en arrière-plan pour un premier appel rapide."""
    import numpy as np
    p = get_pipeline()
    try:
        p.asr.transcribe(np.zeros(16000, dtype=np.float32))
    except Exception:  # noqa: BLE001
        pass
    try:
        if p.tts is not None:
            p.tts.synthesize("Bonjour.")
    except Exception:  # noqa: BLE001
        pass


@app.route("/")
def index():
    return send_from_directory(ROOT / "web", "index.html")


@app.route("/api/health")
def health():
    p = get_pipeline()
    return jsonify({
        "ok": True,
        "asr_loaded": getattr(p.asr, "loaded", False),
        "models": {
            "asr": "w1-aug ONNX int8 + KenLM",
            "mt": getattr(p.translator, "name", "?"),
            "tts": getattr(p.tts, "name", "?") if p.tts else "off",
        },
    })


@app.route("/api/voice", methods=["POST"])
def voice():
    """Reçoit un fichier audio (wav/mp3/m4a/webm) → pipeline complet."""
    f = request.files.get("audio")
    if f is None:
        return jsonify({"error": "champ 'audio' manquant"}), 400
    data = f.read()
    if not data:
        return jsonify({"error": "fichier vide"}), 400
    if len(data) > 50 * 1024 * 1024:
        return jsonify({"error": "fichier trop gros (>50 Mo)"}), 400

    session = request.form.get("session") or request.args.get("session")
    history = get_history(session)
    t0 = time.time()
    try:
        res = get_pipeline().run(data, history=history)
    except Exception as exc:  # noqa: BLE001
        return jsonify({"error": f"pipeline: {exc}"}), 500
    if res.answer:
        add_turn(session, res.french_text, res.answer)

    payload = res.to_dict()
    payload["wall_seconds"] = round(time.time() - t0, 3)

    # Sauvegarde de l'audio FR produit
    if res.audio_french is not None and len(res.audio_french):
        name = f"{uuid.uuid4().hex[:12]}.wav"
        path = OUT_DIR / name
        audio_utils.write_wav(res.audio_french, res.sample_rate, str(path))
        payload["audio_url"] = f"/out/{name}"

    return jsonify(payload)


@app.route("/api/voice/stream", methods=["POST"])
def voice_stream():
    """SSE : émet chaque étape du pipeline en temps réel puis le résultat final."""
    f = request.files.get("audio")
    if f is None:
        return jsonify({"error": "champ 'audio' manquant"}), 400
    data = f.read()
    if not data:
        return jsonify({"error": "fichier vide"}), 400
    if len(data) > 50 * 1024 * 1024:
        return jsonify({"error": "fichier trop gros (>50 Mo)"}), 400

    session = request.form.get("session") or request.args.get("session")
    history = get_history(session)
    events: queue.Queue = queue.Queue()

    def worker():
        def emit(stage, status, **kw):
            events.put({"event": "step", "stage": stage, "status": status, **kw})
        try:
            res = get_pipeline().run(data, on_event=emit, history=history)
            if res.answer:
                add_turn(session, res.french_text, res.answer)
            payload = res.to_dict()
            if res.audio_french is not None and len(res.audio_french):
                name = f"{uuid.uuid4().hex[:12]}.wav"
                audio_utils.write_wav(res.audio_french, res.sample_rate, str(OUT_DIR / name))
                payload["audio_url"] = f"/out/{name}"
            events.put({"event": "result", "data": payload})
        except Exception as exc:  # noqa: BLE001
            events.put({"event": "error", "detail": str(exc)})
        finally:
            events.put({"event": "end"})

    threading.Thread(target=worker, daemon=True).start()

    def gen():
        while True:
            try:
                ev = events.get(timeout=300)
            except queue.Empty:
                yield "event: error\ndata: {\"detail\": \"timeout\"}\n\n"
                return
            yield f"event: {ev['event']}\ndata: {json.dumps(ev, ensure_ascii=False)}\n\n"
            if ev["event"] == "end":
                return

    return Response(
        stream_with_context(gen()),
        mimetype="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.route("/out/<path:name>")
def out_file(name):
    return send_from_directory(OUT_DIR, name)


@app.route("/api/samples")
def samples():
    d = ROOT / "web" / "samples"
    return jsonify({"samples": sorted(p.name for p in d.glob("*.wav")) if d.is_dir() else []})


@app.route("/samples/<path:name>")
def sample_file(name):
    return send_from_directory(ROOT / "web" / "samples", name)


@app.route("/icons/<path:fname>")
def icons(fname):
    return send_from_directory(ROOT / "web" / "icons", fname)


@app.route("/review_data/<path:name>")
def review_data(name):
    return send_from_directory(ROOT / "review_data", name)


@app.route("/review")
def review():
    return send_from_directory(ROOT / "web", "review.html")


if __name__ == "__main__":
    threading.Thread(target=warmup, daemon=True).start()
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", 8770)), debug=False)
