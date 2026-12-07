import pytest

from app.clients.openai_compatible_client import OpenAICompatibleClient
from app.clients.client_factory import create_llm_client
from app.clients.ollama_client import OllamaClient
from app.clients.openai_responses_client import OpenAIResponsesClient


def test_llm_client_factory_uses_openai_for_default_url() -> None:
    client = create_llm_client(
        url="https://api.openai.com/v1/responses",
        model="gpt-4.1-mini",
        secret=None,
    )

    assert isinstance(client, OpenAIResponsesClient)


@pytest.mark.parametrize(
    ("url", "model", "name", "request_timeout"),
    [
        ("https://api.blablador.fz-juelich.de/v1", "alias-fast", "Blablador", 90),
        ("https://fhgenie.fraunhofer.de/v1", "Qwen/Qwen3-Coder-Next-FP8", "FHGenie", 60),
    ],
)
def test_llm_client_factory_uses_chat_completions_for_compatible_hosts(
    url: str, model: str, name: str, request_timeout: int
) -> None:
    client = create_llm_client(url=url, model=model, secret="test-token")

    assert isinstance(client, OpenAICompatibleClient)
    assert client.service_name == name
    assert client.request_timeout == request_timeout


@pytest.mark.parametrize("url", ["http://localhost:11434", "http://127.0.0.1:11434/api/chat"])
def test_llm_client_factory_uses_ollama_for_local_urls(url: str) -> None:
    client = create_llm_client(url=url, model="llama3", secret=None)

    assert isinstance(client, OllamaClient)


def test_llm_client_factory_rejects_unknown_urls() -> None:
    with pytest.raises(ValueError, match="Unsupported LLM client URL"):
        create_llm_client(url="https://example.com/llm", model="model", secret=None)
