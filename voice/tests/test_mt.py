import io
import json
import urllib.request
from unittest.mock import patch

import pytest

from fonvoice import mt


# ------------------------------------------------------------------ Google
def _fake_google_response(french="Bonjour le monde"):
    payload = [[[french, None, None, None]], None, "fon"]
    return json.dumps(payload).encode()


def test_google_translator_ok():
    t = mt.GoogleTranslator()
    with patch.object(urllib.request, "urlopen") as m:
        m.return_value.read.return_value = _fake_google_response("Bonjour")
        out = t.translate("A ɖó à")
    assert out == "Bonjour"
    url = m.call_args[0][0].full_url
    assert "sl=fon" in url and "tl=fr" in url


def test_google_translator_empty():
    t = mt.GoogleTranslator()
    assert t.translate("") == ""
    assert t.translate("   ") == ""


def test_google_translator_network_error():
    t = mt.GoogleTranslator()
    with patch.object(urllib.request, "urlopen", side_effect=OSError("down")):
        with pytest.raises(mt.MtError):
            t.translate("text")


def test_fallback_uses_secondary_on_error():
    class Boom:
        name = "boom"
        def translate(self, text):
            raise RuntimeError("ko")

    class Ok:
        name = "ok"
        def translate(self, text):
            return "traduction " + text

    fb = mt.FallbackTranslator(Boom(), Ok())
    assert fb.translate("salut") == "traduction salut"
    assert fb.used == "ok"


def test_fallback_primary_first():
    class Ok:
        name = "ok"
        def translate(self, text):
            return "ok:" + text

    class Never:
        name = "never"
        def translate(self, text):
            raise AssertionError("ne devrait pas être appelé")

    fb = mt.FallbackTranslator(Ok(), Never())
    assert fb.translate("x") == "ok:x"
    assert fb.used == "ok"


def test_build_translator_kinds():
    assert isinstance(mt.build_translator("google"), mt.GoogleTranslator)
    n = mt.build_translator("nllb")
    assert isinstance(n, mt.NllbTranslator)
    fb = mt.build_translator("fallback")
    assert isinstance(fb, mt.FallbackTranslator)
