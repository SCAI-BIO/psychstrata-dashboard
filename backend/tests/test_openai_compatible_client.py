import io
import json
import ssl
from urllib import error

import pytest

from app.clients.openai_compatible_client import OpenAICompatibleClient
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


def _client(**overrides) -> OpenAICompatibleClient:
    settings = {
        "url": "https://api.blablador.fz-juelich.de/v1",
        "model": "alias-fast",
        "secret": "test-token",
        "name": "Blablador",
        "request_timeout": 90,
    }
    settings.update(overrides)
    return OpenAICompatibleClient(**settings)


def test_complete_posts_chat_completions_payload(monkeypatch: pytest.MonkeyPatch) -> None:
    body = json.dumps({"choices": [{"message": {"content": "  the explanation  "}}]}).encode("utf-8")
    captured = _patch_urlopen(monkeypatch, lambda _req: _FakeResponse(body))

    assert _client().complete("prompt") == "the explanation"
    assert captured["url"] == "https://api.blablador.fz-juelich.de/v1/chat/completions"
    assert captured["authorization"] == "Bearer test-token"
    assert captured["data"]["model"] == "alias-fast"
    assert captured["data"]["temperature"] == 0.2
    assert captured["data"]["max_tokens"] == 1600
    assert captured["data"]["messages"][1] == {"role": "user", "content": "prompt"}
    assert captured["data"]["messages"][0]["role"] == "system"
    assert captured["timeout"] == 90


def test_timeout_is_configurable(monkeypatch: pytest.MonkeyPatch) -> None:
    body = json.dumps({"choices": [{"message": {"content": "ok"}}]}).encode("utf-8")
    captured = _patch_urlopen(monkeypatch, lambda _req: _FakeResponse(body))

    assert _client(name="FHGenie", request_timeout=60).complete("prompt") == "ok"
    assert captured["timeout"] == 60


def test_complete_does_not_duplicate_chat_completions_suffix(monkeypatch: pytest.MonkeyPatch) -> None:
    body = json.dumps({"choices": [{"message": {"content": "ok"}}]}).encode("utf-8")
    captured = _patch_urlopen(monkeypatch, lambda _req: _FakeResponse(body))

    assert _client(url="https://api.blablador.fz-juelich.de/v1/chat/completions/").complete("prompt") == "ok"
    assert captured["url"] == "https://api.blablador.fz-juelich.de/v1/chat/completions"


def test_complete_returns_not_configured_when_secret_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    def _fail(_req):
        raise AssertionError("urlopen must not be called without a secret")

    monkeypatch.setattr("app.clients.llm_client.request.urlopen", _fail)

    assert "not configured" in _client(secret=None).complete("prompt")


def test_complete_raises_on_empty_choices(monkeypatch: pytest.MonkeyPatch) -> None:
    body = json.dumps({"choices": []}).encode("utf-8")
    _patch_urlopen(monkeypatch, lambda _req: _FakeResponse(body))

    with pytest.raises(LLMClientError, match="the Blablador service returned an empty response"):
        _client().complete("prompt")


def test_complete_raises_on_http_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def _raise(_req):
        raise error.HTTPError(
            url="https://api.blablador.fz-juelich.de/v1/chat/completions",
            code=401,
            msg="unauthorized",
            hdrs=None,
            fp=io.BytesIO(b"invalid key"),
        )

    _patch_urlopen(monkeypatch, _raise)

    with pytest.raises(LLMClientError, match="HTTP 401") as excinfo:
        _client().complete("prompt")
    assert "invalid key" in str(excinfo.value)


def test_complete_raises_on_url_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def _raise(_req):
        raise error.URLError("dns failure")

    _patch_urlopen(monkeypatch, _raise)

    with pytest.raises(LLMClientError, match="could not be reached"):
        _client().complete("prompt")


def test_complete_raises_on_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    def _raise(_req):
        raise TimeoutError()

    _patch_urlopen(monkeypatch, _raise)

    with pytest.raises(LLMClientError, match="timed out"):
        _client().complete("prompt")


def test_complete_raises_on_invalid_json(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_urlopen(monkeypatch, lambda _req: _FakeResponse(b"<html>"))

    with pytest.raises(LLMClientError, match="could not be parsed"):
        _client().complete("prompt")


def test_complete_raises_on_tls_setup_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def _raise(_req):
        raise ssl.SSLError(1, "module initialization error")

    _patch_urlopen(monkeypatch, _raise)

    with pytest.raises(LLMClientError, match="TLS setup.*failed.*module initialization error"):
        _client().complete("prompt")


def test_complete_raises_on_connection_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def _raise(_req):
        raise ConnectionResetError("connection reset by peer")

    _patch_urlopen(monkeypatch, _raise)

    with pytest.raises(LLMClientError, match="request failed.*connection reset by peer"):
        _client().complete("prompt")


def test_complete_raises_when_reasoning_consumes_the_token_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    body = json.dumps(
        {
            "choices": [{"message": {"content": ""}, "finish_reason": "length"}],
            "usage": {"completion_tokens_details": {"reasoning_tokens": 900}},
        }
    ).encode("utf-8")
    _patch_urlopen(monkeypatch, lambda _req: _FakeResponse(body))

    with pytest.raises(LLMClientError, match="cut off.*1600-token limit.*900 reasoning tokens"):
        _client().complete("prompt")


def test_complete_accepts_stopped_output(monkeypatch: pytest.MonkeyPatch) -> None:
    body = json.dumps({"choices": [{"message": {"content": "full"}, "finish_reason": "stop"}]}).encode("utf-8")
    _patch_urlopen(monkeypatch, lambda _req: _FakeResponse(body))

    assert _client().complete("prompt") == "full"
