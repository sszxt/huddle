"""Security headers on every response.

The web UI renders model output, which is untrusted (a pasted document can
carry instructions to the model). Markdown is sanitised with DOMPurify; the
Content-Security-Policy is the second line: scripts only from this node, no
framing (clickjacking), no plugins, and network requests only back to this
node, so even injected markup has nowhere to send a conversation.

What the policy allows, and why:

- ``style-src 'unsafe-inline'``: the UI sets widths and colours with inline
  ``style`` attributes (progress bars, memory meters). Styles cannot run code.
- ``fonts.googleapis.com`` / ``fonts.gstatic.com``: the page's two web fonts.
- ``img-src data:``: avatars are drawn on a canvas and used as data: URLs.
"""

from __future__ import annotations

from starlette.datastructures import MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

CONTENT_SECURITY_POLICY = "; ".join(
    [
        "default-src 'self'",
        "script-src 'self'",
        "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com",
        "font-src 'self' https://fonts.gstatic.com",
        "img-src 'self' data:",
        "connect-src 'self'",
        "object-src 'none'",
        "base-uri 'none'",
        "form-action 'self'",
        "frame-ancestors 'none'",
    ]
)

SECURITY_HEADERS = {
    "Content-Security-Policy": CONTENT_SECURITY_POLICY,
    # A JSON or text response is never reinterpreted as a script or page.
    "X-Content-Type-Options": "nosniff",
    # Links out of a chat do not tell the other site this node's LAN address.
    "Referrer-Policy": "same-origin",
    # For browsers that predate frame-ancestors.
    "X-Frame-Options": "DENY",
}


class SecurityHeadersMiddleware:
    """Plain ASGI, so the streaming chat proxy passes through unbuffered."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        async def with_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = MutableHeaders(scope=message)
                for name, value in SECURITY_HEADERS.items():
                    headers.setdefault(name, value)
            await send(message)

        await self.app(scope, receive, with_headers)


__all__ = ["CONTENT_SECURITY_POLICY", "SECURITY_HEADERS", "SecurityHeadersMiddleware"]
