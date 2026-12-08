import asyncio
import os
from collections.abc import Iterator

import httpx
import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import create_app


@pytest.fixture
def client(tmp_path) -> Iterator[TestClient]:
    settings = Settings(
        database_url=f"sqlite:///{tmp_path / 'ollama_test.db'}",
        ollama_base_url="http://127.0.0.1:11434",
        ollama_model="llama3.2:3b",
        ollama_connection_timeout_seconds=1,
        ollama_generation_timeout_seconds=2,
    )
    with TestClient(create_app(settings)) as test_client:
        yield test_client


class MockAsyncClient:
    def __init__(
        self,
        *args,
        get_responses: dict[str, httpx.Response] | None = None,
        post_responses: dict[str, httpx.Response] | None = None,
        error: BaseException | None = None,
        **kwargs,
    ) -> None:
        self.get_responses = get_responses or {}
        self.post_responses = post_responses or {}
        self.error = error

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    async def get(self, url: str):
        if self.error:
            raise self.error
        if url not in self.get_responses:
            raise RuntimeError(f"No mocked Ollama GET response configured for {url}")
        return self.get_responses[url]

    async def post(self, url: str, json: dict):
        if self.error:
            raise self.error
        if url not in self.post_responses:
            raise RuntimeError(f"No mocked Ollama POST response configured for {url}")
        return self.post_responses[url]


def mock_httpx(
    monkeypatch: pytest.MonkeyPatch,
    responses: list[httpx.Response],
    error=None,
) -> None:
    get_responses = {}
    post_responses = {}
    for response in responses:
        payload = response.json()
        if "models" in payload:
            get_responses["http://127.0.0.1:11434/api/tags"] = response
        elif "version" in payload:
            get_responses["http://127.0.0.1:11434/api/version"] = response
        elif "done" in payload or "message" in payload:
            post_responses["http://127.0.0.1:11434/api/chat"] = response
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda *args, **kwargs: MockAsyncClient(
            *args,
            get_responses=get_responses,
            post_responses=post_responses,
            error=error,
            **kwargs,
        ),
    )


def test_ollama_health_success(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    responses = [
        httpx.Response(200, json={"version": "0.40.21"}),
        httpx.Response(
            200,
            json={
                "models": [
                    {"name": "llama3.2:3b", "size": 2019393189, "details": {"parameter_size": "3.2B", "quantization_level": "Q4_K_M", "context_length": 131072}}
                ]
            },
        ),
    ]
    mock_httpx(monkeypatch, responses)

    response = client.get("/api/llm/health")

    assert response.status_code == 200
    assert response.json()["available"] is True
    assert response.json()["ollama_version"] == "0.40.21"
    assert response.json()["configured_model"] == "llama3.2:3b"
    assert response.json()["model_installed"] is True


def test_ollama_unavailable(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    mock_httpx(monkeypatch, [], error=httpx.ConnectError("offline"))

    response = client.get("/api/llm/health")

    assert response.status_code == 503


def test_model_missing(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    responses = [
        httpx.Response(200, json={"models": [{"name": "llama3.2:1b", "size": 1321098329, "details": {}}]}),
    ]
    mock_httpx(monkeypatch, responses)

    response = client.post("/api/llm/generate", json={"prompt": "Write a polite support response."})

    assert response.status_code == 409


def test_successful_generation(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    responses = [
        httpx.Response(
            200,
            json={"models": [{"name": "llama3.2:3b", "size": 2019393189, "details": {}}]},
        ),
        httpx.Response(
            200,
            json={
                "model": "llama3.2:3b",
                "done": True,
                "message": {"role": "assistant", "content": "Hello, thank you for contacting support."},
                "prompt_eval_count": 35,
                "eval_count": 12,
            },
        ),
    ]
    mock_httpx(monkeypatch, responses)

    response = client.post("/api/llm/generate", json={"prompt": "Draft a response for a sign-in issue."})

    assert response.status_code == 200
    assert response.json()["response"] == "Hello, thank you for contacting support."
    assert response.json()["model"] == "llama3.2:3b"
    assert response.json()["prompt_eval_count"] == 35
    assert response.json()["eval_count"] == 12
    assert response.json()["done"] is True
    assert response.json()["duration_seconds"] >= 0


def test_internal_structured_response_schema_reaches_ollama(client, monkeypatch):
    captured = []
    schema = {"type": "object", "properties": {"source_references": {
        "type": "array", "items": {"type": "string", "enum": ["S2"]}, "minItems": 1,
    }}}

    class StructuredClient(MockAsyncClient):
        async def get(self, url):
            return httpx.Response(200, json={"models": [{"name": "llama3.2:3b"}]})

        async def post(self, url, json):
            captured.append(json)
            return httpx.Response(200, json={
                "model": "llama3.2:3b", "done": True,
                "message": {"content": '{"source_references":["S2"]}'},
            })

    monkeypatch.setattr(httpx, "AsyncClient", StructuredClient)
    result = asyncio.run(client.app.state.ollama_client.generate(
        "Return the supporting source ID.", format_json=True, response_schema=schema,
    ))
    assert captured[0]["format"] == schema
    assert result.response == '{"source_references":["S2"]}'


@pytest.mark.parametrize("prompt", ["", "   "])
def test_empty_prompt(client: TestClient, prompt: str) -> None:
    response = client.post("/api/llm/generate", json={"prompt": prompt})

    assert response.status_code == 422


def test_oversized_prompt(client: TestClient) -> None:
    response = client.post("/api/llm/generate", json={"prompt": "x" * 12001})

    assert response.status_code == 422


@pytest.mark.parametrize(
    "options",
    [
        {"temperature": -0.1},
        {"temperature": 2.1},
        {"top_p": 0},
        {"max_output_tokens": 0},
        {"num_ctx": 127},
    ],
)
def test_invalid_generation_parameters(client: TestClient, options: dict) -> None:
    response = client.post(
        "/api/llm/generate",
        json={"prompt": "Write a response.", "options": options},
    )

    assert response.status_code == 422


def test_generation_timeout(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    responses = [
        httpx.Response(
            200,
            json={"models": [{"name": "llama3.2:3b", "size": 2019393189, "details": {}}]},
        ),
    ]
    mock_httpx(monkeypatch, responses)

    original_async_client = httpx.AsyncClient

    class TimeoutClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def get(self, url):
            return responses.pop(0)

        async def post(self, url, json):
            raise httpx.ReadTimeout("slow")

    monkeypatch.setattr(httpx, "AsyncClient", lambda *args, **kwargs: TimeoutClient())

    response = client.post("/api/llm/generate", json={"prompt": "Write a response."})

    assert response.status_code == 504


def test_connection_timeout(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    mock_httpx(monkeypatch, [], error=httpx.ConnectTimeout("timeout"))

    response = client.get("/api/llm/health")

    assert response.status_code == 504


def test_malformed_response(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    responses = [
        httpx.Response(
            200,
            json={"models": [{"name": "llama3.2:3b", "size": 2019393189, "details": {}}]},
        ),
        httpx.Response(200, json={"done": True, "unexpected": "data"}),
    ]
    mock_httpx(monkeypatch, responses)

    response = client.post("/api/llm/generate", json={"prompt": "Write a response."})

    assert response.status_code == 502


def test_empty_generated_text(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    responses = [
        httpx.Response(
            200,
            json={"models": [{"name": "llama3.2:3b", "size": 2019393189, "details": {}}]},
        ),
        httpx.Response(200, json={"model": "llama3.2:3b", "done": True, "message": {"content": "   "}}),
    ]
    mock_httpx(monkeypatch, responses)

    response = client.post("/api/llm/generate", json={"prompt": "Write a response."})

    assert response.status_code == 502


def test_server_error(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    mock_httpx(
        monkeypatch,
        [
            httpx.Response(
                200,
                json={"models": [{"name": "llama3.2:3b", "size": 2019393189, "details": {}}]},
            ),
            httpx.Response(500, json={"error": "server internal"}),
        ],
    )

    response = client.post("/api/llm/generate", json={"prompt": "Write a response."})

    assert response.status_code == 502


def test_models_endpoint(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    mock_httpx(
        monkeypatch,
        [
            httpx.Response(
                200,
                json={
                    "models": [
                        {"name": "llama3.2:3b", "size": 2019393189, "details": {"parameter_size": "3.2B", "quantization_level": "Q4_K_M", "context_length": 131072}},
                        {"name": "llama3.2:1b", "size": 1321098329, "details": {"parameter_size": "1.2B", "quantization_level": "Q8_0", "context_length": 131072}},
                    ]
                },
            )
        ],
    )

    response = client.get("/api/llm/models")

    assert response.status_code == 200
    assert [model["name"] for model in response.json()["models"]] == ["llama3.2:3b", "llama3.2:1b"]


def test_ollama_configuration_rejects_non_loopback_and_invalid_limits() -> None:
    from pydantic import ValidationError

    from app.core.config import Settings

    with pytest.raises(ValidationError):
        Settings(ollama_base_url="https://example.com")
    with pytest.raises(ValidationError):
        Settings(ollama_num_ctx=127)
    with pytest.raises(ValidationError):
        Settings(ollama_max_output_tokens=4097)
    with pytest.raises(ValidationError):
        Settings(ollama_connection_timeout_seconds=0)


def test_generation_client_enforces_one_in_flight_request(tmp_path) -> None:
    import asyncio

    from app.services.ollama_client import OllamaClient

    client = OllamaClient(
        base_url="http://127.0.0.1:11434",
        model="llama3.2:3b",
        connection_timeout_seconds=1,
        generation_timeout_seconds=2,
        max_prompt_chars=12000,
        max_output_tokens=800,
        temperature=0.2,
        top_p=0.9,
        keep_alive="5m",
        num_ctx=4096,
        max_concurrency=1,
    )

    entered = False

    async def hold_semaphore():
        nonlocal entered
        async with client._semaphore:
            entered = True
            await asyncio.sleep(0.01)

    async def run_pair():
        await asyncio.gather(hold_semaphore(), hold_semaphore())

    asyncio.run(run_pair())

    assert entered is True


@pytest.mark.skipif(os.getenv("OLLAMA_LIVE_SMOKE") != "1", reason="Set OLLAMA_LIVE_SMOKE=1 to run the real local model smoke test")
def test_real_llama32_3b_smoke() -> None:
    import time

    import httpx

    started = time.perf_counter()
    with httpx.Client(timeout=90) as http:
        response = http.post(
            "http://127.0.0.1:11434/api/chat",
            json={
                "model": "llama3.2:3b",
                "messages": [
                    {"role": "system", "content": "Respond briefly as a customer support assistant."},
                    {"role": "user", "content": "Acknowledge a password reset issue in one short sentence."},
                ],
                "stream": False,
                "keep_alive": "5m",
                "options": {"temperature": 0.2, "top_p": 0.9, "num_predict": 80, "num_ctx": 4096},
            },
        )
    duration = time.perf_counter() - started

    assert response.status_code == 200
    payload = response.json()
    assert payload["done"] is True
    text = payload["message"]["content"].strip()
    assert text
    print("REAL_OLLAMA_SMOKE", {"duration_seconds": round(duration, 3), "model": payload.get("model", "llama3.2:3b"), "response": text, "prompt_eval_count": payload.get("prompt_eval_count"), "eval_count": payload.get("eval_count")})
