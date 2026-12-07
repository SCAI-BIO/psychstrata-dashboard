from .chat_completions_client import ChatCompletionsClient


class FHGenieClient(ChatCompletionsClient):
    """FHGenie serves an OpenAI-compatible `/chat/completions` endpoint."""
