"""Requests that arrive while the cluster is busy doing something else.

Every one of these was found by reading the code, not by an incident: a stop
that arrives mid-load, a request that arrives mid-load, a slow hardware probe,
a head that died before someone pressed Start again. They run against the fake
binaries, with the fake llama-server told to take its time loading.
"""

from __future__ import annotations

import asyncio
import os
import signal
import time
from collections.abc import AsyncIterator
from typing import Any

import httpx
import pytest

from huddle.app import create_app
from huddle.config import HuddleConfig, PeerConfig
from huddle.hardware import NodeHardware
from tests.test_cluster import with_peer

CHAT = {"model": "tiny", "messages": [{"role": "user", "content": "hi"}]}


@pytest.fixture
def slow_load(monkeypatch: pytest.MonkeyPatch) -> None:
    """The fake llama-server waits this long before it answers /health."""
    monkeypatch.setenv("HUDDLE_FAKE_DELAY", "1.5")


@pytest.fixture
async def node(huddle_config: HuddleConfig) -> AsyncIterator[tuple[Any, httpx.AsyncClient]]:
    huddle_config.backend.autostart = False
    app = create_app(huddle_config)
    app.state.cluster.watch_interval = 0.1
    http = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://huddle.test")
    async with app.router.lifespan_context(app), http:
        yield app, http


async def until_loading(app: Any) -> None:
    for _ in range(200):
        if app.state.cluster._lock.locked():
            return
        await asyncio.sleep(0.01)
    raise AssertionError("the load never started")


async def test_a_stop_during_a_load_is_not_undone(
    node: tuple[Any, httpx.AsyncClient], slow_load: None
) -> None:
    """The stop waited for the load's lock, and the load, finishing first, marked
    the cluster wanted again: the stop tore the model down and the supervisor
    brought it straight back. In a handover that left two heads."""
    app, http = node
    load = asyncio.create_task(http.post("/cluster/model", json={"model": "tiny.gguf"}))
    await until_loading(app)

    stopped = await http.post("/cluster/stop")
    assert stopped.status_code == 200
    loaded = await load
    assert loaded.status_code == 409
    assert "stopped while this model was loading" in loaded.json()["detail"]

    # Plenty of supervisor passes (0.1 s each) for a wrongly revived cluster to show.
    await asyncio.sleep(1.0)
    status = (await http.get("/cluster")).json()
    assert status["running"] is False
    assert status["desired"] is False
    assert status["restarts"] == 0
    assert app.state.cluster.state.load().resume_model is None, "not resumed at the next boot"


async def test_a_request_during_a_load_is_told_to_retry(
    node: tuple[Any, httpx.AsyncClient], slow_load: None
) -> None:
    """It used to hear "no model is loaded; pick one", which is untrue and
    has no Retry-After for a client to act on."""
    app, http = node
    load = asyncio.create_task(http.post("/cluster/start"))
    await until_loading(app)

    response = await http.post("/v1/chat/completions", json=CHAT)
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "model_loading"
    assert int(response.headers["retry-after"]) > 0
    assert (await load).status_code == 200


async def test_planning_does_not_stall_other_requests(
    node: tuple[Any, httpx.AsyncClient], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The hardware probe runs llama-server and nvidia-smi. On the event loop,
    every reply and every peer's state poll waited for it."""
    from huddle.hardware import probe as real_probe

    def slow_probe(*args: Any, **kwargs: Any) -> NodeHardware:
        time.sleep(1.0)
        return real_probe(*args, **kwargs)

    monkeypatch.setattr("huddle.coordinator.service.probe", slow_probe)
    _, http = node
    plan = asyncio.create_task(http.get("/cluster/plan"))
    await asyncio.sleep(0.2)

    began = time.monotonic()
    assert (await http.get("/agent/state")).status_code == 200
    assert time.monotonic() - began < 0.5, "the state poll waited on the probe"
    assert (await plan).status_code == 200


async def test_a_leftover_server_on_the_backend_port_is_refused(
    node: tuple[Any, httpx.AsyncClient], huddle_config: HuddleConfig
) -> None:
    """Readiness is "/health answers on this port", which a stray llama-server
    would satisfy while the new one failed to bind."""
    _, http = node
    squatter = await asyncio.start_server(
        lambda reader, writer: writer.close(), "127.0.0.1", huddle_config.backend.port
    )
    try:
        response = await http.post("/agent/backend/start")
    finally:
        squatter.close()
        await squatter.wait_closed()
    assert response.status_code == 409
    assert "already in use" in response.json()["detail"]


async def test_starting_after_the_head_died_does_not_double_the_workers(
    huddle_config: HuddleConfig,
    peer_agent: dict[str, int],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The dead head's workers stayed recorded, and the new start appended to
    them: the same peer twice, renewed and stopped twice."""
    from tests.test_cluster import CONSTRAINED_DEVICES

    monkeypatch.setenv("HUDDLE_FAKE_DEVICES", CONSTRAINED_DEVICES)
    huddle_config.backend.autostart = False
    with_peer(huddle_config, peer_agent)
    app = create_app(huddle_config)
    app.state.cluster.watch_interval = 60.0  # nobody else restarts it
    http = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://huddle.test")

    async with app.router.lifespan_context(app), http:
        assert (await http.post("/cluster/start")).json()["workers"] == ["peer1"]
        os.kill((await http.get("/agent/backend")).json()["pid"], signal.SIGKILL)
        for _ in range(100):
            if not (await http.get("/agent/backend")).json()["running"]:
                break
            await asyncio.sleep(0.05)

        restarted = await http.post("/cluster/start")
        assert restarted.status_code == 200, restarted.text
        assert restarted.json()["workers"] == ["peer1"]
        await http.post("/cluster/stop")


async def test_a_worker_silent_past_its_lease_counts_as_lost(
    huddle_config: HuddleConfig,
    peer_agent: dict[str, int],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A PC that lost power never answers again. Silence alone is not evidence,
    but past the lease the worker's own agent has stopped it anyway, so the
    head is holding layers on nothing; the next request would hang."""
    from tests.test_cluster import CONSTRAINED_DEVICES

    monkeypatch.setenv("HUDDLE_FAKE_DEVICES", CONSTRAINED_DEVICES)
    huddle_config.backend.autostart = False
    huddle_config.rpc.lease_timeout = 0.6
    with_peer(huddle_config, peer_agent)
    app = create_app(huddle_config)
    cluster = app.state.cluster
    cluster.watch_interval = 0.1
    http = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://huddle.test")

    async with app.router.lifespan_context(app), http:
        await http.post("/cluster/start")
        # The worker's agent stops answering for good (port 1 refuses).
        cluster._started_workers = [
            PeerConfig(
                name="peer1", host="127.0.0.1", agent_port=1, rpc_port=peer_agent["rpc_port"]
            )
        ]
        for _ in range(100):
            await asyncio.sleep(0.1)
            if cluster.status().restarts >= 1:
                break
        else:
            raise AssertionError(f"silence past the lease was never acted on: {cluster.status()}")
        await http.post("/cluster/stop")
