"""Public API tests, driven through the real ASGI app.

The backend is the fake llama-server, so these exercise the whole path: app →
proxy → a real child process on a real port.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import httpx
import pytest

from huddle.api.app import PROXIED_POST_PATHS
from huddle.app import create_app
from huddle.config import HuddleConfig
from tests.conftest import wait_until_running

CHAT_BODY = {"model": "tiny", "messages": [{"role": "user", "content": "hi"}]}


async def test_health_reports_loaded_model(client: httpx.AsyncClient) -> None:
    response = await client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["model"] == "tiny.gguf"
    assert body["node"] == "testnode"


async def test_models_endpoint_proxies_backend(client: httpx.AsyncClient) -> None:
    response = await client.get("/v1/models")
    assert response.status_code == 200
    assert response.json()["data"][0]["id"] == "tiny"


async def test_chat_completion(client: httpx.AsyncClient) -> None:
    response = await client.post("/v1/chat/completions", json=CHAT_BODY)
    assert response.status_code == 200
    content = response.json()["choices"][0]["message"]["content"]
    assert content == "huddle fake response"


async def test_chat_completion_streams_sse(client: httpx.AsyncClient) -> None:
    """Tokens must arrive as SSE events, not as one buffered blob."""
    chunks: list[str] = []
    async with client.stream(
        "POST", "/v1/chat/completions", json={**CHAT_BODY, "stream": True}
    ) as response:
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        async for line in response.aiter_lines():
            if line.startswith("data: "):
                chunks.append(line.removeprefix("data: "))

    assert chunks[-1] == "[DONE]"
    deltas = [json.loads(c)["choices"][0]["delta"]["content"] for c in chunks[:-1]]
    assert "".join(deltas).strip() == "huddle fake response"
    assert len(deltas) > 1, "streaming collapsed into a single chunk"


async def test_invalid_json_rejected(client: httpx.AsyncClient) -> None:
    response = await client.post(
        "/v1/chat/completions",
        content=b"not json",
        headers={"content-type": "application/json"},
    )
    assert response.status_code == 400


@pytest.mark.parametrize("body", [b"[]", b'"hello"', b"42", b"null"])
async def test_json_that_is_not_an_object_is_a_400_not_a_crash(
    client: httpx.AsyncClient, body: bytes
) -> None:
    response = await client.post(
        "/v1/chat/completions", content=body, headers={"content-type": "application/json"}
    )
    assert response.status_code == 400
    assert "JSON object" in response.json()["detail"]


async def test_requires_api_key_when_configured(huddle_config: HuddleConfig) -> None:
    huddle_config.api.api_key = "s3cret"
    app = create_app(huddle_config)
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://huddle.test") as http:
            await wait_until_running(http)
            unauthorized = await http.post("/v1/chat/completions", json=CHAT_BODY)
            assert unauthorized.status_code == 401

            authorized = await http.post(
                "/v1/chat/completions",
                json=CHAT_BODY,
                headers={"Authorization": "Bearer s3cret"},
            )
            assert authorized.status_code == 200


async def test_the_backend_key_reaches_llama_server_but_not_its_command_line(
    huddle_config: HuddleConfig,
) -> None:
    """The fake refuses requests without the key, as llama-server does, so a 200
    through Huddle means Huddle sent it. Before, Huddle never did: setting
    backend.api_key turned every request into a 401, and the key sat in argv,
    which /agent/backend serves to the whole network."""
    huddle_config.backend.api_key = "backend-secret"
    app = create_app(huddle_config)
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://huddle.test") as http:
            await wait_until_running(http)
            assert (await http.get("/v1/models")).status_code == 200
            assert (await http.post("/v1/chat/completions", json=CHAT_BODY)).status_code == 200
            async with http.stream(
                "POST", "/v1/chat/completions", json={**CHAT_BODY, "stream": True}
            ) as streamed:
                assert streamed.status_code == 200
                await streamed.aread()

            status = (await http.get("/agent/backend")).json()
            assert status["argv"], "the backend should be running"
            assert not any("backend-secret" in arg for arg in status["argv"])

            async with httpx.AsyncClient(base_url=status["base_url"]) as direct:
                refused = await direct.post("/v1/chat/completions", json=CHAT_BODY)
                assert refused.status_code == 401
                assert (await direct.get("/health")).status_code == 200


async def test_a_key_left_in_the_shell_does_not_lock_huddle_out(
    huddle_config: HuddleConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """llama-server reads LLAMA_API_KEY when it is given no key; with no
    backend.api_key, one inherited from Huddle's environment must not apply."""
    monkeypatch.setenv("LLAMA_API_KEY", "left-in-the-shell")
    app = create_app(huddle_config)
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://huddle.test") as http:
            await wait_until_running(http)
            assert (await http.post("/v1/chat/completions", json=CHAT_BODY)).status_code == 200


async def test_503_when_backend_is_not_running(huddle_config: HuddleConfig) -> None:
    """A stopped backend must say so, not hang or 500."""
    huddle_config.backend.autostart = False
    app = create_app(huddle_config)
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://huddle.test") as http:
            response = await http.post("/v1/chat/completions", json=CHAT_BODY)
            assert response.status_code == 503
            assert "not running" in response.json()["detail"]


MESSAGES_BODY = {"model": "tiny", "max_tokens": 64, "messages": [{"role": "user", "content": "hi"}]}
RESPONSES_BODY = {"model": "tiny", "input": "hi there"}

# One request per proxied route, and a field of llama-server's reply that only
# that route sends, so a route wired to the wrong upstream path fails.
ROUTE_CASES: dict[str, tuple[dict[str, Any], str, Any]] = {
    "/v1/completions": ({"model": "tiny", "prompt": "hi"}, "object", "chat.completion"),
    "/v1/embeddings": ({"model": "tiny", "input": "hi"}, "object", "list"),
    "/v1/responses": (RESPONSES_BODY, "object", "response"),
    "/v1/messages": (MESSAGES_BODY, "type", "message"),
    "/v1/rerank": (
        {"model": "tiny", "query": "a cat", "documents": ["a dog", "a cat"]},
        "results",
        [{"index": 1, "relevance_score": 1.0}, {"index": 0, "relevance_score": 0.5}],
    ),
    "/v1/chat/completions/input_tokens": (CHAT_BODY, "object", "response.input_tokens"),
    "/v1/responses/input_tokens": (RESPONSES_BODY, "object", "response.input_tokens"),
    "/v1/messages/count_tokens": (MESSAGES_BODY, "input_tokens", 2),
}


@pytest.mark.parametrize("path", ROUTE_CASES)
async def test_every_proxied_route_reaches_its_own_upstream_route(
    client: httpx.AsyncClient, path: str
) -> None:
    body, field, expected = ROUTE_CASES[path]
    response = await client.post(path, json=body)
    assert response.status_code == 200, response.text
    assert response.json()[field] == expected


def test_the_route_cases_cover_every_proxied_route() -> None:
    assert set(ROUTE_CASES) | {"/v1/chat/completions"} == set(PROXIED_POST_PATHS)


async def read_events(response: httpx.Response) -> list[tuple[str | None, str]]:
    """(event name, data) pairs, in the order they arrived."""
    events: list[tuple[str | None, str]] = []
    name: str | None = None
    async for line in response.aiter_lines():
        if line.startswith("event: "):
            name = line.removeprefix("event: ")
        elif line.startswith("data: "):
            events.append((name, line.removeprefix("data: ")))
            name = None
    return events


@pytest.mark.parametrize(
    ("path", "body", "delta_event", "text_of", "last_event"),
    [
        (
            "/v1/responses",
            RESPONSES_BODY,
            "response.output_text.delta",
            lambda data: data["delta"],
            "response.completed",
        ),
        (
            "/v1/messages",
            MESSAGES_BODY,
            "content_block_delta",
            lambda data: data["delta"]["text"],
            "message_stop",
        ),
    ],
    ids=["responses", "messages"],
)
async def test_responses_and_messages_stream_their_named_events(
    client: httpx.AsyncClient,
    path: str,
    body: dict[str, Any],
    delta_event: str,
    text_of: Callable[[dict[str, Any]], str],
    last_event: str,
) -> None:
    async with client.stream("POST", path, json={**body, "stream": True}) as response:
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        events = await read_events(response)

    deltas = [text_of(json.loads(data)) for name, data in events if name == delta_event]
    assert "".join(deltas).strip() == "huddle fake response"
    assert len(deltas) > 1, "streaming collapsed into a single chunk"
    assert events[-1][0] == last_event
    assert all(name for name, _ in events), "every event keeps its event: line"


async def test_a_route_that_cannot_stream_answers_in_one_piece(client: httpx.AsyncClient) -> None:
    """Asking to stream from one is not a reason to label JSON an event stream."""
    response = await client.post("/v1/embeddings", json={"input": "hi", "stream": True})
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/json")
    assert response.json()["object"] == "list"


async def test_anthropic_clients_can_send_the_key_as_x_api_key(
    huddle_config: HuddleConfig,
) -> None:
    """Anthropic's SDKs send the key in x-api-key rather than as a bearer token."""
    huddle_config.api.api_key = "s3cret"
    app = create_app(huddle_config)
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://huddle.test") as http:
            await wait_until_running(http)
            assert (await http.post("/v1/messages", json=MESSAGES_BODY)).status_code == 401
            wrong = await http.post(
                "/v1/messages", json=MESSAGES_BODY, headers={"x-api-key": "guess"}
            )
            assert wrong.status_code == 401
            keyed = await http.post(
                "/v1/messages", json=MESSAGES_BODY, headers={"x-api-key": "s3cret"}
            )
            assert keyed.status_code == 200
            assert keyed.json()["content"][0]["text"] == "huddle fake response"


async def test_health_reports_degraded_when_the_head_dies(
    huddle_config: HuddleConfig,
) -> None:
    """A dead cluster must not keep answering "ok" to whatever is watching it."""
    import asyncio
    import os
    import signal

    from huddle.app import create_app as build

    huddle_config.backend.autostart = False
    app = build(huddle_config)
    app.state.cluster.watch_interval = 60.0  # no recovery during this test

    transport = httpx.ASGITransport(app=app)
    http = httpx.AsyncClient(transport=transport, base_url="http://huddle.test")
    async with app.router.lifespan_context(app), http:
        await http.post("/cluster/start")
        assert (await http.get("/health")).json()["status"] == "ok"

        os.kill((await http.get("/agent/backend")).json()["pid"], signal.SIGKILL)
        await asyncio.sleep(1.0)

        body = (await http.get("/health")).json()
        assert body["status"] == "degraded"
        assert "detail" in body
