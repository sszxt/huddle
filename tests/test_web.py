"""The mounted static web UI: the page, and every file it loads, is served."""

from __future__ import annotations

import re

import httpx

from huddle.config import HuddleConfig
from huddle.web import STATIC_DIR


async def test_ui_root_serves_the_page(client: httpx.AsyncClient) -> None:
    response = await client.get("/ui/")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "Huddle" in response.text


async def test_ui_serves_the_app_js(client: httpx.AsyncClient) -> None:
    response = await client.get("/ui/app.js")
    assert response.status_code == 200


async def test_ui_serves_the_stylesheet(client: httpx.AsyncClient) -> None:
    response = await client.get("/ui/style.css")
    assert response.status_code == 200
    assert "text/css" in response.headers["content-type"]


async def test_ui_page_has_the_app_shell(client: httpx.AsyncClient) -> None:
    text = (await client.get("/ui/")).text
    for element_id in ("sidebar", "sidebar-rail", "chat-container", "toaster"):
        assert f'id="{element_id}"' in text


async def test_every_local_file_the_page_references_is_served(client: httpx.AsyncClient) -> None:
    html = (STATIC_DIR / "index.html").read_text()
    paths = re.findall(r'(?:src|href)="(?!https?:)([^"]+)"', html)
    assert "app.js" in paths
    for path in paths:
        response = await client.get(f"/ui/{path}")
        assert response.status_code == 200, path


async def test_every_module_import_resolves_to_javascript(client: httpx.AsyncClient) -> None:
    # Browsers refuse an ES module served under any non-JavaScript type, and a
    # broken import path blanks the whole page with nothing on the server side.
    modules = sorted(STATIC_DIR.glob("*.js"))
    assert modules
    for module in modules:
        for target in re.findall(r'from "\./([^"]+)"', module.read_text()):
            response = await client.get(f"/ui/{target}")
            assert response.status_code == 200, f"{module.name} imports missing {target}"
            assert "javascript" in response.headers["content-type"], target


# -- the contract between the page and the server -------------------------------------

# A template part in a path that takes a few known values, rather than an id.
EXPANSIONS = {"${form.dataset.mode}": ["signin", "signup"]}
CALL = re.compile(
    # api("/path", { method: "X" ... }) and admin.js's send("/path", "X", ...)
    r"""(?P<fn>\bapi|\bsend)\(\s*(?P<q>[`"'])(?P<path>/[^`"']*)(?P=q)"""
    r"""(?:\s*,\s*(?:\{[^}]*?method:\s*"(?P<m1>[A-Z]+)"|"(?P<m2>[A-Z]+)"))?"""
)


def ui_calls() -> list[tuple[str, str, str]]:
    """(module, method, path) for every request the web UI makes."""
    calls = []
    for module in sorted(STATIC_DIR.glob("*.js")):
        for match in CALL.finditer(module.read_text()):
            method = match["m1"] or match["m2"] or "GET"
            path = match["path"].split("?")[0]
            paths = [path]
            for template, values in EXPANSIONS.items():
                if template in path:
                    paths = [path.replace(template, value) for value in values]
            for concrete in paths:
                calls.append((module.name, method, re.sub(r"\$\{[^}]*\}", "x", concrete)))
    return calls


def test_the_ui_makes_the_calls_this_test_expects_to_find() -> None:
    # Guards the regex: if it silently matched nothing, the test below would pass.
    found = {(method, path) for _, method, path in ui_calls()}
    assert ("POST", "/v1/chat/completions") in found
    assert ("PATCH", "/api/users/x") in found
    assert ("POST", "/api/auth/signup") in found
    assert len(found) >= 20


def test_every_request_the_ui_makes_has_a_route(huddle_config: HuddleConfig) -> None:
    """A renamed route or a typo in a path is a blank panel in the browser and
    nothing at all on the server side."""
    from starlette.routing import Match

    from huddle.app import create_app

    app = create_app(huddle_config)
    missing = []
    for module, method, path in ui_calls():
        scope = {"type": "http", "method": method, "path": path, "root_path": ""}
        matched = [route for route in app.router.routes if route.matches(scope)[0] is Match.FULL]
        if not matched:
            missing.append(f"{module}: {method} {path}")
    assert not missing, missing


# -- what the Content-Security-Policy would block ----------------------------------------


def test_the_page_has_no_inline_scripts() -> None:
    """script-src 'self' blocks them: the page would load blank."""
    html = (STATIC_DIR / "index.html").read_text()
    for tag in re.findall(r"<script\b[^>]*>", html):
        assert "src=" in tag, tag


def test_no_markup_uses_inline_event_handlers() -> None:
    """The CSP also blocks onclick="..." and friends, silently."""
    handler = re.compile(r"""<[^>]*\son[a-z]+\s*=\s*["'{]""", re.IGNORECASE)
    for source in [STATIC_DIR / "index.html", *sorted(STATIC_DIR.glob("*.js"))]:
        assert not handler.search(source.read_text()), source.name


async def test_pages_are_served_with_the_security_headers(client: httpx.AsyncClient) -> None:
    page = await client.get("/ui/")
    policy = page.headers["content-security-policy"]
    assert "script-src 'self'" in policy
    assert "frame-ancestors 'none'" in policy
    assert page.headers["x-content-type-options"] == "nosniff"
    api = await client.get("/health")
    assert api.headers["x-content-type-options"] == "nosniff"


PARTS = (b"data: 1\n\n", b"data: 2\n\n", b"data: [DONE]\n\n")


async def test_the_header_middleware_passes_each_chunk_on_as_it_comes() -> None:
    """A streamed reply must reach the browser token by token. (httpx's ASGI
    transport collects bodies, so this drives the middleware directly.)"""
    from starlette.types import Message, Receive, Scope, Send

    from huddle.headers import SecurityHeadersMiddleware

    async def app(scope: Scope, receive: Receive, send: Send) -> None:
        await send({"type": "http.response.start", "status": 200, "headers": []})
        for part in PARTS:
            await send({"type": "http.response.body", "body": part, "more_body": True})
        await send({"type": "http.response.body", "body": b"", "more_body": False})

    sent: list[Message] = []

    async def record(message: Message) -> None:
        sent.append(message)

    async def receive() -> Message:
        return {"type": "http.request", "body": b"", "more_body": False}

    scope = {"type": "http", "method": "POST", "path": "/v1/chat/completions", "headers": []}
    await SecurityHeadersMiddleware(app)(scope, receive, record)

    assert [m["type"] for m in sent] == ["http.response.start"] + ["http.response.body"] * 4
    assert [m["body"] for m in sent[1:4]] == list(PARTS)
    assert (b"x-content-type-options", b"nosniff") in sent[0]["headers"]
