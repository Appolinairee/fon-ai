"""Utilitaires audio : lecture/écriture WAV, resampling 16 kHz mono."""
from __future__ import annotations

import io
import wave

import numpy as np
import soundfile as sf

TARGET_SR = 16000


def read_audio(path_or_bytes) -> tuple[np.ndarray, int]:
    """Lit un WAV et retourne (float32 mono, sample_rate source)."""
    if isinstance(path_or_bytes, (bytes, bytearray)):
        data = bytes(path_or_bytes)
        # soundfile accepte les file-like
        import soundfile as _sf
        buf = io.BytesIO(data)
        audio, sr = _sf.read(buf, dtype="float32", always_2d=False)
    else:
        audio, sr = sf.read(str(path_or_bytes), dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    return np.asarray(audio, dtype=np.float32), int(sr)


def to_16k(audio: np.ndarray, sr: int) -> np.ndarray:
    """Ramène à 16 kHz mono float32 (requis par l'ASR)."""
    if sr == TARGET_SR:
        return audio.astype(np.float32, copy=False)
    # resample linéaire simple via numpy (évite la dépendance librosa pour l'instant)
    n_out = int(round(len(audio) * TARGET_SR / sr))
    if n_out <= 0:
        return np.zeros(0, dtype=np.float32)
    x_old = np.linspace(0.0, 1.0, num=len(audio), endpoint=False)
    x_new = np.linspace(0.0, 1.0, num=n_out, endpoint=False)
    return np.interp(x_new, x_old, audio).astype(np.float32)


def _decode_ffmpeg(data: bytes) -> tuple[np.ndarray, int]:
    """Décode n'importe quel conteneur audio via ffmpeg → float32 mono."""
    import subprocess

    proc = subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error",
            "-i", "pipe:0",
            "-f", "f32le", "-acodec", "pcm_f32le",
            "-ac", "1", "-ar", "16000", "pipe:1",
        ],
        input=data, capture_output=True, timeout=120,
    )
    if proc.returncode != 0 or not proc.stdout:
        raise ValueError(f"ffmpeg decode failed: {proc.stderr.decode()[:300]}")
    return np.frombuffer(proc.stdout, dtype=np.float32), TARGET_SR


def enhance_for_asr(audio: np.ndarray, sr: int = TARGET_SR) -> np.ndarray:
    """Trim des silences + normalisation RMS douce pour l'ASR.

    - coupe le silence en tête/queue (padding 150 ms conservé)
    - normalise le RMS de la zone active vers ~-26 dBFS (plafond pic 0.95)
    """
    audio = np.asarray(audio, dtype=np.float32)
    if len(audio) < int(0.2 * sr):
        return audio
    peak = float(np.abs(audio).max())
    if peak < 1e-4:
        return audio
    thr = max(0.003, peak * 0.05)
    active = np.nonzero(np.abs(audio) > thr)[0]
    if len(active) == 0:
        return audio
    pad = int(0.15 * sr)
    start = max(0, active[0] - pad)
    end = min(len(audio), active[-1] + pad)
    seg = audio[start:end]
    rms = float(np.sqrt(np.mean(seg ** 2)))
    if rms > 1e-5:
        gain = min(0.05 / rms, 0.95 / max(float(np.abs(seg).max()), 1e-6))
        seg = seg * gain
    return seg.astype(np.float32)


def prepare_for_asr(path_or_bytes):
    """Pipeline complet : lit + convertit en float32 16 kHz mono.

    Supporte WAV via soundfile ; tout autre conteneur (webm, mp3, m4a, ogg)
    passe par ffmpeg. Le signal est ensuite trimé et normalisé.
    """
    try:
        audio, sr = read_audio(path_or_bytes)
        return enhance_for_asr(to_16k(audio, sr))
    except Exception:
        if isinstance(path_or_bytes, (bytes, bytearray)):
            return enhance_for_asr(_decode_ffmpeg(bytes(path_or_bytes))[0])
        raise


def write_wav(audio: np.ndarray, sr: int, path: str) -> None:
    """Écrit un WAV 16 bits PCM."""
    pcm = np.clip(audio, -1.0, 1.0)
    pcm = (pcm * 32767.0).astype(np.int16)
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(int(sr))
        w.writeframes(pcm.tobytes())


def silent_wav(seconds: float = 0.5, sr: int = TARGET_SR) -> bytes:
    """Génère un WAV silencieux (utilisé par les tests)."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(b"\x00\x00" * int(sr * seconds))
    return buf.getvalue()
