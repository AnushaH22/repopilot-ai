import json
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Protocol

DEFAULT_OLLAMA_HOST = "http://localhost:11434"
DEFAULT_OLLAMA_MODEL = "qwen2.5-coder:3b"
DEFAULT_TIMEOUT_SECONDS = 120.0
PROVIDER_NAMES = ("ollama", "fake")

Call = tuple[str, str]


class LanguageModelError(RuntimeError):
    """The language model could not produce an answer."""


class LanguageModel(Protocol):
    """Anything that can turn a system prompt and a user prompt into text."""

    name: str

    def generate(self, system: str, user: str) -> str: ...


@dataclass
class FakeModel:
    """A stand-in model for tests and demos: no network, fixed answer."""

    answer: str = "This is a fake answer."
    name: str = "fake"
    calls: list[Call] = field(default_factory=list)

    def generate(self, system: str, user: str) -> str:
        self.calls.append((system, user))
        return self.answer


class OllamaModel:
    """Talks to a local Ollama server over HTTP (no extra packages needed)."""

    name = "ollama"

    def __init__(
        self,
        model: str = DEFAULT_OLLAMA_MODEL,
        host: str = DEFAULT_OLLAMA_HOST,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
    ) -> None:
        if not model.strip():
            raise ValueError("model name must not be empty")

        if not host.startswith(("http://", "https://")):
            raise ValueError("host must start with http:// or https://")

        if timeout <= 0:
            raise ValueError("timeout must be greater than zero")

        self.model = model.strip()
        self.host = host.rstrip("/")
        self.timeout = timeout

    def generate(self, system: str, user: str) -> str:
        payload = {
            "model": self.model,
            "stream": False,
            "options": {"temperature": 0},
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }

        request = urllib.request.Request(
            f"{self.host}/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                body = response.read()
        except urllib.error.HTTPError as error:
            raise LanguageModelError(self.http_error_message(error)) from error
        except urllib.error.URLError as error:
            raise LanguageModelError(
                f"Could not reach Ollama at {self.host}. "
                f"Is it running? Start it with: ollama serve ({error.reason})"
            ) from error
        except TimeoutError as error:
            raise LanguageModelError(
                f"Ollama did not answer within {self.timeout:g} seconds."
            ) from error

        return self.read_answer(body)

    def http_error_message(self, error: urllib.error.HTTPError) -> str:
        """A readable message for an HTTP error from the server."""

        detail = ""

        try:
            data = json.loads(error.read().decode("utf-8"))
            detail = str(data.get("error", ""))
        except (ValueError, OSError, AttributeError):
            detail = ""

        if error.code == 404:
            return (
                f"Ollama does not have the model '{self.model}'. "
                f"Download it with: ollama pull {self.model}"
            )

        suffix = f": {detail}" if detail else ""
        return f"Ollama returned HTTP {error.code}{suffix}"

    def read_answer(self, body: bytes) -> str:
        """Pull the answer text out of Ollama's JSON reply."""

        try:
            data = json.loads(body.decode("utf-8"))
            content = data["message"]["content"]
        except (ValueError, KeyError, TypeError) as error:
            raise LanguageModelError(
                "Ollama sent a reply RepoPilot could not understand."
            ) from error

        if not isinstance(content, str) or not content.strip():
            raise LanguageModelError("Ollama returned an empty answer.")

        return content.strip()


def get_language_model(
    provider: str,
    model: str | None = None,
    host: str | None = None,
) -> LanguageModel:
    """Create a language model by provider name: 'ollama' or 'fake'."""

    if provider == "ollama":
        return OllamaModel(
            model=model or DEFAULT_OLLAMA_MODEL,
            host=host or DEFAULT_OLLAMA_HOST,
        )

    if provider == "fake":
        return FakeModel()

    raise ValueError(
        f"Unknown provider '{provider}'. Choose from: {', '.join(PROVIDER_NAMES)}"
    )
