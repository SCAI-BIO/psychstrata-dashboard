import json

import pytest

from app.clients.blablador_client import BlabladorClient
from app.clients.llm_client import LLMClientError


class _FakeResponse:
    def __init__(self, body: bytes) -> None:
        self._body = body

    def read(self) -> bytes:
        return self._body

    def __enter__(self) -> "_FakeResponse":
        return self

    def __exit__(self, *_exc) -> bool:
        return False


def _patch_urlopen(monkeypatch: pytest.MonkeyPatch, handler):
    captured: dict[str, object] = {}

    def _fake_urlopen(req, timeout=None):
        captured["url"] = req.full_url
        captured["data"] = json.loads(req.data.decode("utf-8"))
        captured["authorization"] = req.get_header("Authorization")
        captured["timeout"] = timeout
        return handler(req)

    monkeypatch.setattr("app.clients.llm_client.request.urlopen", _fake_urlopen)
    return captured


def test_complete_posts_chat_completions_payload(monkeypatch: pytest.MonkeyPatch) -> None:
    body = json.dumps({"choices": [{"message": {"content": "  the explanation  "}}]}).encode("utf-8")
    captured = _patch_urlopen(monkeypatch, lambda _req: _FakeResponse(body))

    client = BlabladorClient(url="https://api.blablador.fz-juelich.de/v1", model="alias-fast", secret="secret")

    assert client.complete("prompt") == "the explanation"
    assert captured["url"] == "https://api.blablador.fz-juelich.de/v1/chat/completions"
    assert captured["authorization"] == "Bearer secret"
    assert captured["data"]["model"] == "alias-fast"
    assert captured["data"]["temperature"] == 0.2
    assert captured["data"]["max_tokens"] == 1600
    assert captured["data"]["messages"][0]["role"] == "system"
    assert captured["data"]["messages"][1] == {"role": "user", "content": "prompt"}
    assert captured["timeout"] == 90


def test_complete_does_not_duplicate_chat_completions_suffix(monkeypatch: pytest.MonkeyPatch) -> None:
    body = json.dumps({"choices": [{"message": {"content": "ok"}}]}).encode("utf-8")
    captured = _patch_urlopen(monkeypatch, lambda _req: _FakeResponse(body))

    client = BlabladorClient(
        url="https://api.blablador.fz-juelich.de/v1/chat/completions/", model="alias-fast", secret="secret"
    )

    assert client.complete("prompt") == "ok"
    assert captured["url"] == "https://api.blablador.fz-juelich.de/v1/chat/completions"


def test_complete_returns_not_configured_when_secret_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    def _fail(_req):
        raise AssertionError("urlopen must not be called without a secret")

    monkeypatch.setattr("app.clients.llm_client.request.urlopen", _fail)
    client = BlabladorClient(url="https://api.blablador.fz-juelich.de/v1", model="alias-fast", secret=None)

    assert "not configured" in client.complete("prompt")


def test_complete_raises_when_reasoning_consumes_the_token_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    body = json.dumps(
        {
            "choices": [{"message": {"content": ""}, "finish_reason": "length"}],
            "usage": {"completion_tokens_details": {"reasoning_tokens": 900}},
        }
    ).encode("utf-8")
    _patch_urlopen(monkeypatch, lambda _req: _FakeResponse(body))
    client = BlabladorClient(url="https://api.blablador.fz-juelich.de/v1", model="alias-fast", secret="secret")

    with pytest.raises(LLMClientError, match="cut off.*1600-token limit.*900 reasoning tokens"):
        client.complete("prompt")


def test_complete_uses_blablador_service_name(monkeypatch: pytest.MonkeyPatch) -> None:
    body = json.dumps({"choices": []}).encode("utf-8")
    _patch_urlopen(monkeypatch, lambda _req: _FakeResponse(body))
    client = BlabladorClient(url="https://api.blablador.fz-juelich.de/v1", model="alias-fast", secret="secret")

    with pytest.raises(LLMClientError, match="the Blablador service returned an empty response"):
        client.complete("prompt")
