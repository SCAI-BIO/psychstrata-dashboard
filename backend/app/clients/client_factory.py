from urllib.parse import urlparse

from .blablador_client import BlabladorClient
from .fhgenie_client import FHGenieClient
from .llm_client import LLMClient
from .ollama_client import OllamaClient
from .openai_client import OpenAIClient


def create_llm_client(*, url: str, model: str, secret: str | None) -> LLMClient:
    hostname = (urlparse(url).hostname or "").lower()
    if hostname == "api.openai.com":
        return OpenAIClient(url=url, model=model, secret=secret)
    elif hostname == "api.blablador.fz-juelich.de":
        return BlabladorClient(url=url, model=model, secret=secret)
    elif hostname == "fhgenie.fraunhofer.de":
        return FHGenieClient(url=url, model=model, secret=secret)
    elif hostname in {"localhost", "127.0.0.1", "::1"}:
        return OllamaClient(url=url, model=model, secret=secret)
    else:
        raise ValueError(f"Unsupported LLM client URL: {url}")
