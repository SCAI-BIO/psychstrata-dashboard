from .llm_client import LLMClient


class OpenAICompatibleClient(LLMClient):
    """OpenAI-compatible `/chat/completions` provider.

    Both FHGenie and Blablador speak this protocol, so the provider name and
    timeout are supplied by the factory instead of being separate subclasses.
    """

    def __init__(
        self,
        *,
        url: str,
        model: str,
        secret: str | None,
        name: str,
        request_timeout: int = 60,
    ):
        super().__init__(url=url, model=model, secret=secret)
        self.name = name
        self.request_timeout = request_timeout

    @property
    def service_name(self) -> str:
        return self.name

    def _endpoint(self) -> str:
        endpoint = self.url.rstrip("/")
        if not endpoint.endswith("/chat/completions"):
            endpoint = f"{endpoint}/chat/completions"
        return endpoint

    def _build_payload(self, prompt: str) -> dict:
        return {
            "model": self.model,
            "messages": [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": prompt},
            ],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }

    def _extract_text(self, response_payload: dict) -> str:
        choices = response_payload.get("choices") or []
        if not choices:
            return ""
        return str(choices[0].get("message", {}).get("content") or "")

    def _truncation_detail(self, response_payload: dict) -> str | None:
        choices = response_payload.get("choices") or []
        if not choices:
            return None
        finish_reason = choices[0].get("finish_reason")
        if finish_reason != "length":
            return None
        usage = response_payload.get("usage") or {}
        reasoning_tokens = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
        if reasoning_tokens:
            return f"hit the {self.max_tokens}-token limit while reasoning ({reasoning_tokens} reasoning tokens)"
        return f"hit the {self.max_tokens}-token limit"
