import json
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Self

import pytest

from repopilot.answering.llm import (
    DEFAULT_OLLAMA_MODEL,
    FakeModel,
    LanguageModelError,
    OllamaModel,
    get_language_model,
)

Received = list[dict[str, Any]]


class FakeOllama:
    """A tiny local web server that behaves like Ollama's /api/chat."""

    def __init__(
        self,
        status: int = 200,
        reply: bytes = b"",
        delay: float = 0.0,
    ) -> None:
        self.requests: Received = []
        requests = self.requests

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", 0))
                requests.append(json.loads(self.rfile.read(length)))
                requests[-1]["_path"] = self.path
                time.sleep(delay)
                self.send_response(status)
                self.send_header("Content-Length", str(len(reply)))
                self.end_headers()
                self.wfile.write(reply)

            def log_message(self, format: str, *args: Any) -> None:
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.host = f"http://127.0.0.1:{self.server.server_address[1]}"

    def __enter__(self) -> Self:
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.server.shutdown()
        self.server.server_close()


def ok_reply(text: str) -> bytes:
    return json.dumps({"message": {"role": "assistant", "content": text}}).encode()


def test_fake_model_records_calls() -> None:
    model = FakeModel(answer="hello")

    assert model.generate("sys", "usr") == "hello"
    assert model.calls == [("sys", "usr")]


def test_ollama_sends_expected_request() -> None:
    with FakeOllama(reply=ok_reply("  The answer.  ")) as server:
        model = OllamaModel(model="tiny:1b", host=server.host)
        answer = model.generate("be brief", "what is x?")

    sent = server.requests[0]

    assert answer == "The answer."
    assert sent["_path"] == "/api/chat"
    assert sent["model"] == "tiny:1b"
    assert sent["stream"] is False
    assert sent["options"] == {"temperature": 0}
    assert sent["messages"][0] == {"role": "system", "content": "be brief"}
    assert sent["messages"][1] == {"role": "user", "content": "what is x?"}


def test_host_trailing_slash_is_ignored() -> None:
    with FakeOllama(reply=ok_reply("ok")) as server:
        model = OllamaModel(host=server.host + "/")

        assert model.generate("s", "u") == "ok"


def test_missing_model_gives_pull_hint() -> None:
    reply = json.dumps({"error": "model 'nope' not found"}).encode()

    with FakeOllama(status=404, reply=reply) as server:
        model = OllamaModel(model="nope", host=server.host)

        with pytest.raises(LanguageModelError, match="ollama pull nope"):
            model.generate("s", "u")


def test_other_http_errors_show_server_message() -> None:
    reply = json.dumps({"error": "out of memory"}).encode()

    with FakeOllama(status=500, reply=reply) as server:
        model = OllamaModel(host=server.host)

        with pytest.raises(LanguageModelError, match="HTTP 500: out of memory"):
            model.generate("s", "u")


def test_server_not_running_gives_clear_error() -> None:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]

    model = OllamaModel(host=f"http://127.0.0.1:{port}", timeout=2)

    with pytest.raises(LanguageModelError, match="Is it running"):
        model.generate("s", "u")


def test_slow_server_times_out() -> None:
    with FakeOllama(reply=ok_reply("late"), delay=1.0) as server:
        model = OllamaModel(host=server.host, timeout=0.2)

        with pytest.raises(LanguageModelError, match="did not answer"):
            model.generate("s", "u")


@pytest.mark.parametrize(
    "reply",
    [b"not json", b'{"other": 1}', b'{"message": {"content": ""}}', b'{"message": 5}'],
)
def test_bad_replies_are_rejected(reply: bytes) -> None:
    with FakeOllama(reply=reply) as server:
        model = OllamaModel(host=server.host)

        with pytest.raises(LanguageModelError):
            model.generate("s", "u")


def test_invalid_settings() -> None:
    with pytest.raises(ValueError, match="model"):
        OllamaModel(model="  ")

    with pytest.raises(ValueError, match="http"):
        OllamaModel(host="file:///etc/passwd")

    with pytest.raises(ValueError, match="timeout"):
        OllamaModel(timeout=0)


def test_get_language_model() -> None:
    assert get_language_model("fake").name == "fake"

    model = get_language_model("ollama")

    assert isinstance(model, OllamaModel)
    assert model.model == DEFAULT_OLLAMA_MODEL

    custom = get_language_model("ollama", model="x:1b", host="http://box:1234")

    assert isinstance(custom, OllamaModel)
    assert (custom.model, custom.host) == ("x:1b", "http://box:1234")

    with pytest.raises(ValueError, match="Unknown provider"):
        get_language_model("nope")
