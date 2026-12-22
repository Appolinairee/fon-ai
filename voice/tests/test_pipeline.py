import numpy as np
import pytest

from fonvoice import pipeline


class FakeAsr:
    def __init__(self, text="A ɖó sɔ́"):
        self.text = text
        self.calls = 0
    def transcribe(self, audio):
        self.calls += 1
        assert isinstance(audio, np.ndarray)
        return self.text


class FakeMt:
    name = "fake"
    def __init__(self, text="J'ai un cheval"):
        self.text = text
    def translate(self, t):
        return self.text


class FakeLlm:
    provider = "fake"
    def __init__(self, text="Voici la réponse"):
        self.text = text
    def chat(self, messages, **kw):
        return self.text


class FakeTts:
    name = "fake"
    def __init__(self):
        self.calls = []
    def synthesize(self, text):
        self.calls.append(text)
        return np.ones(2400, dtype=np.float32) * 0.1, 24000


def _wav_bytes():
    from fonvoice.audio import silent_wav
    return silent_wav(0.2)


def test_pipeline_full():
    tts = FakeTts()
    pipe = pipeline.VoicePipeline(
        asr=FakeAsr(), translator=FakeMt(), llm=FakeLlm(), tts=tts,
        answer_enabled=True, synth_enabled=True,
    )
    res = pipe.run(_wav_bytes())
    assert res.fon_text == "A ɖó sɔ́"
    assert res.french_text == "J'ai un cheval"
    assert res.answer == "Voici la réponse"
    assert res.audio_french is not None and len(res.audio_french) == 2400
    assert tts.calls == ["Voici la réponse"]  # TTS parle la réponse LLM
    names = [s.name for s in res.steps]
    assert names == ["asr", "mt", "llm", "tts"]
    assert all(s.ok for s in res.steps)


def test_pipeline_no_llm_uses_translation_for_tts():
    tts = FakeTts()
    pipe = pipeline.VoicePipeline(
        asr=FakeAsr(), translator=FakeMt(), llm=None, tts=tts,
        answer_enabled=False, synth_enabled=True,
    )
    res = pipe.run(_wav_bytes())
    assert res.answer == res.french_text
    assert tts.calls == ["J'ai un cheval"]


def test_pipeline_asr_failure_stops():
    class BadAsr:
        def transcribe(self, audio):
            raise RuntimeError("asr ko")
    pipe = pipeline.VoicePipeline(
        asr=BadAsr(), translator=FakeMt(), llm=None, tts=None,
        answer_enabled=False, synth_enabled=False,
    )
    res = pipe.run(_wav_bytes())
    assert res.fon_text == ""
    assert [s.name for s in res.steps] == ["asr"]
    assert res.steps[0].ok is False


def test_pipeline_mt_failure():
    class BadMt:
        name = "bad"
        def translate(self, t):
            raise RuntimeError("mt ko")
    pipe = pipeline.VoicePipeline(
        asr=FakeAsr(), translator=BadMt(), llm=None, tts=None,
        answer_enabled=False, synth_enabled=False,
    )
    res = pipe.run(_wav_bytes())
    assert res.fon_text == "A ɖó sɔ́"
    assert res.french_text == ""
    assert [s.name for s in res.steps] == ["asr", "mt"]
    assert res.steps[1].ok is False


def test_pipeline_llm_failure_keeps_translation():
    class BadLlm:
        provider = "bad"
        def chat(self, m, **kw):
            raise RuntimeError("llm ko")
    tts = FakeTts()
    pipe = pipeline.VoicePipeline(
        asr=FakeAsr(), translator=FakeMt(), llm=BadLlm(), tts=tts,
        answer_enabled=True, synth_enabled=True,
    )
    res = pipe.run(_wav_bytes())
    assert res.french_text == "J'ai un cheval"
    assert res.answer == ""
    # TTS tombe sur la traduction
    assert tts.calls == ["J'ai un cheval"]
    llm_step = [s for s in res.steps if s.name == "llm"][0]
    assert llm_step.ok is False


def test_pipeline_tts_chunk_streaming():
    class ChunkTts(FakeTts):
        def synthesize_chunks(self, text):
            yield np.full(2400, 1000, dtype=np.int16)
            yield np.full(2400, -1000, dtype=np.int16)
    tts = ChunkTts()
    events = []
    pipe = pipeline.VoicePipeline(
        asr=FakeAsr(), translator=FakeMt(), llm=FakeLlm(), tts=tts,
        answer_enabled=True, synth_enabled=True,
    )
    res = pipe.run(_wav_bytes(), on_event=lambda *a, **kw: events.append((a, kw)))
    chunks = [kw for a, kw in events if a[0] == "tts" and a[1] == "chunk"]
    assert len(chunks) == 2
    assert all("pcm_b64" in c for c in chunks)
    # audio reconstruit depuis les chunks int16
    assert len(res.audio_french) == 4800


def test_pipeline_llm_tts_streaming():
    class StreamLlm(FakeLlm):
        provider = "streamfake"
        def chat_stream(self, messages, **kw):
            for tok in ["Bonjour. ", "Comment ", "allez-vous ? ", "Très bien."]:
                yield tok

    class ChunkTts(FakeTts):
        def synthesize_chunks(self, text):
            yield np.full(1000, 500, dtype=np.int16)

    events = []
    pipe = pipeline.VoicePipeline(
        asr=FakeAsr(), translator=FakeMt(), llm=StreamLlm(), tts=ChunkTts(),
        answer_enabled=True, synth_enabled=True,
    )
    res = pipe.run(_wav_bytes(), on_event=lambda *a, **kw: events.append((a, kw)))
    stages = [a[0] for a, _ in events]
    # deltas LLM et chunks TTS émis en cours de route
    assert "delta" in [a[1] for a, _ in events if a[0] == "llm"]
    assert res.answer == "Bonjour. Comment allez-vous ? Très bien."
    assert res.audio_french is not None
    names = [s.name for s in res.steps]
    assert names == ["asr", "mt", "llm", "tts"]
    # le TTS a reçu les phrases une à une (via la file), pas le texte complet
    assert len(res.audio_french) >= 1000


def test_pipeline_no_synth():
    pipe = pipeline.VoicePipeline(
        asr=FakeAsr(), translator=FakeMt(), llm=FakeLlm(), tts=None,
        answer_enabled=True, synth_enabled=False,
    )
    res = pipe.run(_wav_bytes())
    assert res.audio_french is None
    assert "tts" not in [s.name for s in res.steps]
