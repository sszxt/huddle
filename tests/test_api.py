"""Public API tests, driven through the real ASGI app.

The backend is the fake llama-server, so these exercise the whole path: app →
proxy → a real child process on a real port.
"""

from __future__ import annotations

import json

import httpx
import pytest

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


@pytest.mark.parametrize("path", ["/v1/completions", "/v1/embeddings"])
async def test_other_openai_routes_round_trip(client: httpx.AsyncClient, path: str) -> None:
    """Both routes must reach the backend and return its real response."""
    response = await client.post(path, json={"model": "tiny", "prompt": "hi", "input": "hi"})
    assert response.status_code == 200
    assert response.json()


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
