"""Refuse state-changing requests that a browser says came from another site.

Huddle's control routes (``/cluster/*``, ``/agent/*``) have no authentication:
the LAN is trusted. A browser on that LAN is the way around that trust. Any
web page it opens can send a POST to ``http://<a LAN address>:8000/cluster/stop``
without being able to read the answer, and some of these routes take no body,
so nothing about the request gives it away as foreign.

Browsers say where such a request came from (``Origin``, and
``Sec-Fetch-Site``), and nothing else Huddle talks to sends either header: not
the other nodes, not the CLI, not OpenAI client libraries. So a write that a
browser marks as coming from a different origin is refused, and every other
caller is unaffected. Reads are left alone; a browser does not let another
site read the answer.

This does not stop DNS rebinding, where the attacker's page is served from a
name that resolves to the node and so *is* the same origin. That needs either
authentication on the control routes or a check on the ``Host`` header; see
PRODUCTION_READINESS_REPORT.md.
"""

from __future__ import annotations

from urllib.parse import urlsplit

from starlette.datastructures import Headers
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

SAFE_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})
# Sec-Fetch-Site values that mean "not this page": "same-site" covers another
# port on the same host, which is a different origin.
FOREIGN_FETCH_SITES = frozenset({"cross-site", "same-site"})


def is_cross_site(method: str, headers: Headers) -> bool:
    """Whether a browser sent this write from a page with another origin."""
    if method.upper() in SAFE_METHODS:
        return False
    origin = headers.get("origin")
    if origin:
        # "null" (sandboxed frames, file:// pages) has no netloc, so it never
        # matches a Host header.
        return urlsplit(origin).netloc.lower() != headers.get("host", "").lower()
    return headers.get("sec-fetch-site", "").lower() in FOREIGN_FETCH_SITES


class SameOriginMiddleware:
    """ASGI middleware applying ``is_cross_site`` to every route.

    Plain ASGI rather than Starlette's ``BaseHTTPMiddleware``, which wraps
    every response: the streaming chat proxy must pass through untouched.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http" and is_cross_site(scope["method"], Headers(scope=scope)):
            response = JSONResponse({"detail": "cross-site request refused"}, status_code=403)
            await response(scope, receive, send)
            return
        await self.app(scope, receive, send)


__all__ = ["SameOriginMiddleware", "is_cross_site"]
