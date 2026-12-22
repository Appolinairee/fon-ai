import io
import wave

import numpy as np
import pytest

from fonvoice import audio


def make_wav_bytes(seconds=0.1, sr=16000, freq=440.0) -> bytes:
    t = np.arange(int(sr * seconds)) / sr
    sig = (0.3 * np.sin(2 * np.pi * freq * t)).astype(np.float32)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((sig * 32767).astype(np.int16).tobytes())
    return buf.getvalue()


def test_read_audio_wav_bytes():
    data = make_wav_bytes()
    sig, sr = audio.read_audio(data)
    assert sr == 16000
    assert sig.dtype == np.float32
    assert len(sig) == pytest.approx(1600, rel=0.01)
    assert np.abs(sig).max() > 0.1


def test_to_16k_downsample():
    x = np.random.randn(48000).astype(np.float32)
    y = audio.to_16k(x, 48000)
    assert len(y) == pytest.approx(16000, rel=0.01)
    assert y.dtype == np.float32


def test_to_16k_same_rate_passthrough():
    x = np.zeros(100, dtype=np.float32)
    y = audio.to_16k(x, 16000)
    assert y is x or np.array_equal(y, x)


def test_prepare_for_asr_48k():
    data = make_wav_bytes(seconds=0.05, sr=48000)
    out = audio.prepare_for_asr(data)
    assert out.dtype == np.float32
    # 0.05 s à 48k → 0.05 s à 16k = 800 samples
    assert len(out) == pytest.approx(800, rel=0.02)


def test_write_wav_roundtrip(tmp_path):
    sig = np.sin(2 * np.pi * 220 * np.arange(1600) / 16000).astype(np.float32) * 0.5
    p = tmp_path / "out.wav"
    audio.write_wav(sig, 16000, str(p))
    back, sr = audio.read_audio(str(p))
    assert sr == 16000
    assert len(back) == len(sig)
    assert np.allclose(back, sig, atol=1e-3)


def test_silent_wav():
    b = audio.silent_wav(0.2)
    sig, sr = audio.read_audio(b)
    assert sr == 16000
    assert np.abs(sig).max() < 1e-3
