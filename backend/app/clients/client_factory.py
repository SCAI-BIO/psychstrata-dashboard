from urllib.parse import urlparse

from .chat_completions_client import ChatCompletionsClient
from .llm_client import LLMClient
from .ollama_client import OllamaClient
from .openai_client import OpenAIClient


# Providers that expose an OpenAI-compatible `/chat/completions` endpoint, with
# the display name used in error messages and the request timeout in seconds.
CHAT_COMPLETIONS_PROVIDERS: dict[str, tuple[str, int]] = {
    # Reasoning models at Blablador can be slow when the shared GPU pool is busy.
    "api.blablador.fz-juelich.de": ("Blablador", 90),
    "fhgenie.fraunhofer.de": ("FHGenie", 60),
}


def create_llm_client(*, url: str, model: str, secret: str | None) -> LLMClient:
    hostname = (urlparse(url).hostname or "").lower()
    if hostname == "api.openai.com":
        return OpenAIClient(url=url, model=model, secret=secret)
    elif hostname in CHAT_COMPLETIONS_PROVIDERS:
        name, request_timeout = CHAT_COMPLETIONS_PROVIDERS[hostname]
        return ChatCompletionsClient(
            url=url,
            model=model,
            secret=secret,
            name=name,
            request_timeout=request_timeout,
        )
    elif hostname in {"localhost", "127.0.0.1", "::1"}:
        return OllamaClient(url=url, model=model, secret=secret)
    else:
        raise ValueError(f"Unsupported LLM client URL: {url}")
