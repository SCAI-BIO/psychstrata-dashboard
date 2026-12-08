from urllib.parse import urlparse

from .llm_client import LLMClient
from .ollama_client import OllamaClient
from .openai_compatible_client import OpenAICompatibleClient
from .openai_responses_client import OpenAIResponsesClient


def create_llm_client(*, url: str, model: str, secret: str | None) -> LLMClient:
    hostname = (urlparse(url).hostname or "").lower()
    if hostname == "api.openai.com":
        return OpenAIResponsesClient(url=url, model=model, secret=secret)
    elif hostname == "api.blablador.fz-juelich.de":
        # Reasoning models at Blablador can be slow when the shared GPU pool is busy.
        return OpenAICompatibleClient(
            url=url,
            model=model,
            secret=secret,
            name="Blablador",
            request_timeout=90,
        )
    elif hostname == "fhgenie.fraunhofer.de":
        return OpenAICompatibleClient(
            url=url,
            model=model,
            secret=secret,
            name="FHGenie",
            request_timeout=60,
        )
    elif hostname in {"localhost", "127.0.0.1", "::1"}:
        return OllamaClient(url=url, model=model, secret=secret)
    else:
        raise ValueError(f"Unsupported LLM client URL: {url}")
