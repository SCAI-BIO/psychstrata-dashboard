from .chat_completions_client import ChatCompletionsClient


class BlabladorClient(ChatCompletionsClient):
    """Blablador serves an OpenAI-compatible `/chat/completions` endpoint.

    Requests are authenticated with a Blablador API token
    (`https://token.blablador.fz-juelich.de`), which is valid for at most 365 days.
    """

    # Reasoning models at Blablador can be slow when the shared GPU pool is busy.
    request_timeout = 90
