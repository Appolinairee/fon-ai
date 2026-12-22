"""Client LLM compatible OpenAI (chat/completions).

Providers supportés (endpoint OpenAI-compatible) :
- groq      : https://api.groq.com/openai/v1      (Llama, rapide, gratuit)
- openrouter: https://openrouter.ai/api/v1        (multi-modèles)
- deepseek  : https://api.deepseek.com            (DeepSeek-V3/R1)
- gemini    : https://generativelanguage.googleapis.com/v1beta/openai/ (Gemini)

Clés : variables d'environnement FONVOICE_LLM_API_KEY / FONVOICE_LLM_BASE_URL /
FONVOICE_LLM_MODEL, ou .env du projet, ou récupération automatique depuis les
.env des autres projets (voir OTHER_ENV_FILES).
"""
from __future__ import annotations

import json
import os
import urllib.request
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

PROVIDERS = {
    "deepseek": {
        "base_url": "https://api.deepseek.com",
        "model": "deepseek-chat",
        "env_key": "DEEPSEEK_API_KEY",
    },
    "gemini": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "model": "gemini-2.5-flash",
        "env_key": "GEMINI_API_KEY",
    },
    "groq": {
        "base_url": "https://api.groq.com/openai/v1",
        "model": "llama-3.3-70b-versatile",
        "env_key": "GROQ_API_KEY",
    },
    "openrouter": {
        "base_url": "https://openrouter.ai/api/v1",
        "model": "meta-llama/llama-3.3-70b-instruct",
        "env_key": "OPENROUTER_API_KEY",
    },
}

# .env des autres projets scannés pour récupérer les clés (lecture seule).
OTHER_ENV_FILES = [
    Path("/home/appolinaire/Projects/fiscal-control-engine/api/.env"),
    Path("/home/appolinaire/Projects/bank-files-harmonizer/api/.env"),
    Path("/home/appolinaire/Projects/shopinx/api/.env"),
    Path("/home/appolinaire/Projects/harmonizer/api/.env"),
    Path("/home/appolinaire/Projects/archive/benin-insights-challenge-team2/.env"),
    Path("/home/appolinaire/Projects/brain/front/.env"),
]


class LlmError(RuntimeError):
    pass


def _parse_env_file(path: Path) -> dict[str, str]:
    out = {}
    try:
        for line in path.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                out[k.strip()] = v.strip().strip('"').strip("'")
    except OSError:
        pass
    return out


def _find_key(env_key: str) -> str | None:
    if os.environ.get(env_key):
        return os.environ[env_key]
    for env_file in [PROJECT_ROOT / ".env", *OTHER_ENV_FILES]:
        val = _parse_env_file(env_file).get(env_key)
        if val:
            return val
    return None


class LlmClient:
    """Appel chat/completions minimal via urllib (pas de SDK requis)."""

    def __init__(
        self,
        provider: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        timeout: float = 60.0,
        temperature: float = 0.3,
    ) -> None:
        provider = provider or os.environ.get("FONVOICE_LLM_PROVIDER")
        if provider:
            cfg = PROVIDERS[provider]
            self.provider = provider
            self.base_url = base_url or os.environ.get("FONVOICE_LLM_BASE_URL") or cfg["base_url"]
            self.model = model or os.environ.get("FONVOICE_LLM_MODEL") or cfg["model"]
            key_env = os.environ.get("FONVOICE_LLM_API_KEY_ENV", cfg["env_key"])
            self.api_key = api_key or _find_key(key_env)
        else:
            # auto : premier provider dont on trouve la clé
            self.provider = self.base_url = self.model = self.api_key = None
            for name, cfg in PROVIDERS.items():
                key = _find_key(cfg["env_key"])
                if key:
                    self.provider, self.base_url, self.model, self.api_key = (
                        name, cfg["base_url"], cfg["model"], key,
                    )
                    break
            if not self.api_key:
                raise LlmError("aucune clé LLM trouvée (GROQ/OPENROUTER/DEEPSEEK/GEMINI)")
        if not self.api_key:
            raise LlmError(f"clé manquante pour provider={self.provider}")
        self.timeout = timeout
        self.temperature = temperature

    @property
    def configured(self) -> bool:
        return bool(self.api_key)

    def chat(self, messages: list[dict[str, str]], **gen_kwargs) -> str:
        """messages = [{"role": "system"|"user", "content": str}] → réponse str."""
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": gen_kwargs.get("temperature", self.temperature),
        }
        for k in ("max_tokens", "top_p"):
            if k in gen_kwargs:
                payload[k] = gen_kwargs[k]
        req = urllib.request.Request(
            self.base_url.rstrip("/") + "/chat/completions",
            data=json.dumps(payload).encode(),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        try:
            resp = json.loads(urllib.request.urlopen(req, timeout=self.timeout).read())
        except Exception as exc:  # noqa: BLE001
            raise LlmError(f"{self.provider} chat: {exc}") from exc
        try:
            return resp["choices"][0]["message"]["content"].strip()
        except (KeyError, IndexError, TypeError) as exc:
            raise LlmError(f"{self.provider} réponse inattendue: {resp}") from exc

    def chat_stream(self, messages: list[dict[str, str]], **gen_kwargs):
        """Streaming SSE OpenAI-compatible : yield les tokens au fur et à mesure.

        Natif pour deepseek/groq/openrouter/gemini (endpoint compatible).
        """
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": gen_kwargs.get("temperature", self.temperature),
            "stream": True,
        }
        for k in ("max_tokens", "top_p"):
            if k in gen_kwargs:
                payload[k] = gen_kwargs[k]
        req = urllib.request.Request(
            self.base_url.rstrip("/") + "/chat/completions",
            data=json.dumps(payload).encode(),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
                "Accept": "text/event-stream",
            },
            method="POST",
        )
        try:
            resp = urllib.request.urlopen(req, timeout=self.timeout)
        except Exception as exc:  # noqa: BLE001
            raise LlmError(f"{self.provider} stream: {exc}") from exc
        try:
            for raw in resp:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    chunk = json.loads(data)
                    delta = chunk["choices"][0].get("delta", {})
                    token = delta.get("content") or ""
                    if token:
                        yield token
                except (json.JSONDecodeError, KeyError, IndexError, TypeError):
                    continue
        finally:
            resp.close()


SYSTEM_PROMPT = (
    "Tu es un assistant vocal. L'utilisateur parle une langue proche du "
    "fongbe (peut-être un dialecte ou un accent). On te donne DEUX indices : "
    "la transcription automatique en fongbe (approximative) et sa traduction "
    "française automatique (aussi imparfaite). Cherche l'INTENTION de la "
    "personne en croisant les deux ; si elles divergent, fie-toi au sens le "
    "plus plausible. Réponds en français, oral, 2 phrases maximum (~40 "
    "mots), sans liste ni markdown. Si le sens est vraiment incompréhensible, "
    "dis-le et demande de reformuler en une phrase."
)


def _messages(french_text: str, history: list[dict] | None = None,
              fon_text: str | None = None) -> list[dict]:
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
    for turn in (history or [])[-8:]:
        msgs.append({"role": "user", "content": turn.get("user", "")})
        msgs.append({"role": "assistant", "content": turn.get("assistant", "")})
    if fon_text:
        content = (f"Transcription fongbe (approximative) : {fon_text}\n"
                   f"Traduction française automatique : {french_text}")
    else:
        content = french_text
    msgs.append({"role": "user", "content": content})
    return msgs


def answer_in_french(client: LlmClient, french_text: str,
                     history: list[dict] | None = None,
                     fon_text: str | None = None) -> str:
    """Point d'entrée pipeline : texte français → réponse française."""
    french_text = (french_text or "").strip()
    if not french_text:
        return ""
    return client.chat(_messages(french_text, history, fon_text))
