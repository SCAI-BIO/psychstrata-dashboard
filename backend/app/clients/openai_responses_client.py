from .llm_client import LLMClient


class OpenAIResponsesClient(LLMClient):
    """OpenAI's own `/responses` endpoint.

    It is a different protocol from the chat completions API that
    OpenAICompatibleClient speaks: the request carries an `input` message list
    with `input_text` parts and `max_output_tokens`, the answer comes back under
    `output`, and truncation is reported by a top-level `status` instead of a
    `finish_reason`.
    """
    def _build_payload(self, prompt: str) -> dict:
        return {
            "model": self.model,
            "input": [
                {
                    "role": "system",
                    "content": [{"type": "input_text", "text": self.system_prompt}],
                },
                {"role": "user", "content": [{"type": "input_text", "text": prompt}]},
            ],
            "temperature": self.temperature,
            "max_output_tokens": self.max_tokens,
        }

    def _extract_text(self, response_payload: dict) -> str:
        if response_payload.get("output_text"):
            return str(response_payload["output_text"])
        return "\n".join(
            content.get("text", "")
            for output in response_payload.get("output", [])
            for content in output.get("content", [])
            if content.get("text")
        )

    def _truncation_detail(self, response_payload: dict) -> str | None:
        if response_payload.get("status") != "incomplete":
            return None
        reason = (response_payload.get("incomplete_details") or {}).get("reason")
        if reason == "max_output_tokens":
            return f"hit the {self.max_tokens}-token limit"
        return reason or "response marked incomplete"
