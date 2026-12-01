"""Cross-site writes are refused on every route, not only under /api.

The control routes have no authentication by design (the LAN is trusted), but
any page a LAN user's browser opens can send a POST to a LAN address. Several
of those routes take no body at all, so before this check a page could stop a
node's cluster, or the worker another PC was borrowing, with an auto-submitted
form. Nodes, the CLI and OpenAI clients send no Origin and must be unaffected.
"""

from __future__ import annotations

from collections.abc import AsyncIterator

import httpx
import pytest
from starlette.datastructures import Headers

from huddle.agent.app import create_app as create_agent_app
from huddle.app import create_app
from huddle.config import HuddleConfig
from huddle.sameorigin import is_cross_site

HOST = "huddle.test"


@pytest.mark.parametrize(
    ("method", "headers", "refused"),
    [
        ("POST", {"host": HOST, "origin": f"http://{HOST}"}, False),
        ("POST", {"host": HOST, "origin": "http://evil.example"}, True),
        # Another port on the same host is another origin.
        ("POST", {"host": f"{HOST}:8000", "origin": f"http://{HOST}:3000"}, True),
        ("POST", {"host": "Huddle.Test", "origin": f"http://{HOST}"}, False),
        # Sandboxed frames and file:// pages send "null".
        ("POST", {"host": HOST, "origin": "null"}, True),
        # No Origin: a peer, the CLI, curl, an SDK.
        ("POST", {"host": HOST}, False),
        ("DELETE", {"host": HOST, "sec-fetch-site": "cross-site"}, True),
        ("PUT", {"host": HOST, "sec-fetch-site": "same-site"}, True),
        ("POST", {"host": HOST, "sec-fetch-site": "same-origin"}, False),
        ("POST", {"host": HOST, "sec-fetch-site": "none"}, False),
        # Reads are never refused: the browser keeps the answer from the page.
        ("GET", {"host": HOST, "origin": "http://evil.example"}, False),
        ("HEAD", {"host": HOST, "sec-fetch-site": "cross-site"}, False),
    ],
)
def test_is_cross_site(method: str, headers: dict[str, str], refused: bool) -> None:
    assert is_cross_site(method, Headers(headers)) is refused


@pytest.fixture
async def http(huddle_config: HuddleConfig) -> AsyncIterator[httpx.AsyncClient]:
    huddle_config.backend.autostart = False
    app = create_app(huddle_config)
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url=f"http://{HOST}") as client:
            yield client


@pytest.mark.parametrize(
    "path", ["/cluster/stop", "/cluster/start", "/agent/rpc/stop", "/agent/backend/stop"]
)
async def test_a_page_on_another_site_cannot_drive_the_control_routes(
    http: httpx.AsyncClient, path: str
) -> None:
    # What an auto-submitted <form method=post> on a hostile page sends.
    form = "application/x-www-form-urlencoded"
    response = await http.post(
        path, headers={"origin": "http://evil.example", "content-type": form}
    )
    assert response.status_code == 403
    assert response.json()["detail"] == "cross-site request refused"


async def test_the_web_ui_and_other_clients_still_work(http: httpx.AsyncClient) -> None:
    from_the_page = await http.post("/cluster/stop", headers={"origin": f"http://{HOST}"})
    assert from_the_page.status_code == 200
    from_a_script = await http.post("/cluster/stop")
    assert from_a_script.status_code == 200


async def test_cross_site_reads_are_still_answered(http: httpx.AsyncClient) -> None:
    response = await http.get("/health", headers={"origin": "http://evil.example"})
    assert response.status_code == 200


async def test_the_standalone_agent_refuses_cross_site_writes(huddle_config: HuddleConfig) -> None:
    app = create_agent_app(huddle_config)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url=f"http://{HOST}"
        ) as client,
    ):
        refused = await client.post("/agent/rpc/stop", headers={"origin": "http://evil.example"})
        assert refused.status_code == 403
        allowed = await client.post("/agent/rpc/stop")
        assert allowed.status_code == 200
