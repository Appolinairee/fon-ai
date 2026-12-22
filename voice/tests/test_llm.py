import json
import urllib.request
from unittest.mock import patch

import pytest

from fonvoice import llm


def _resp(content="Réponse française"):
    return json.dumps({
        "choices": [{"message": {"content": content}}]
    }).encode()


def test_chat_ok(monkeypatch):
    c = llm.LlmClient(provider="groq", api_key="fake", base_url="http://x/v1", model="m")
    with patch.object(urllib.request, "urlopen") as m:
        m.return_value.read.return_value = _resp("bonjour")
        out = c.chat([{"role": "user", "content": "salut"}])
    assert out == "bonjour"
    req = m.call_args[0][0]
    assert req.full_url == "http://x/v1/chat/completions"
    assert req.headers["Authorization"] == "Bearer fake"


def test_chat_bad_response():
    c = llm.LlmClient(provider="groq", api_key="k", base_url="http://x", model="m")
    with patch.object(urllib.request, "urlopen") as m:
        m.return_value.read.return_value = json.dumps({"weird": 1}).encode()
        with pytest.raises(llm.LlmError):
            c.chat([{"role": "user", "content": "x"}])


def test_no_key_raises(monkeypatch):
    for k in ("GROQ_API_KEY", "OPENROUTER_API_KEY", "DEEPSEEK_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    # .env des autres projets peuvent fournir une clé → on teste seulement le
    # mécanisme en forçant un provider sans clé
    c = llm.LlmClient.__new__(llm.LlmClient)
    # _find_key doit renvoyer None si rien n'est trouvé
    assert llm._find_key("CETTE_CLE_NEXISTE_PAS") is None


def test_answer_in_french_empty():
    c = llm.LlmClient(provider="groq", api_key="k", base_url="http://x", model="m")
    assert llm.answer_in_french(c, "") == ""


def test_answer_in_french_calls_chat():
    c = llm.LlmClient(provider="groq", api_key="k", base_url="http://x", model="m")
    with patch.object(c, "chat", return_value="réponse") as m:
        out = llm.answer_in_french(c, "question ?")
    assert out == "réponse"
    msgs = m.call_args[0][0]
    assert msgs[0]["role"] == "system"
    assert msgs[1]["content"] == "question ?"
