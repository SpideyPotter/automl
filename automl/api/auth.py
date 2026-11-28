"""Who is calling, for every route.

With AUTOML_AUTH off (the default) nothing changes: the API trusts whoever can
reach it, which is only people with an SSH tunnel while it listens on
127.0.0.1. With it on, every route except the few in OPEN needs a token:
the Android app sends `Authorization: Bearer <token>`, and the web UI sends the
same token in an HttpOnly cookie set by the login page.
"""

from __future__ import annotations

from urllib.parse import quote

from fastapi import HTTPException, Request
from fastapi.responses import JSONResponse, RedirectResponse

from automl.core import users
from automl.core.config import get_settings

COOKIE = "automl_token"
# Reachable without signing in. /metrics stays open for the Prometheus scraper;
# it carries counts and timings, nothing a person typed.
OPEN = {"/healthz", "/auth/token", "/login", "/ui/login", "/metrics", "/favicon.ico"}


class SignInRequired(Exception):
    def __init__(self, request: Request, detail: str = "sign in first"):
        self.request = request
        self.detail = detail


def enabled() -> bool:
    return get_settings().auth


def token_from(request: Request) -> tuple[str | None, bool]:
    """The presented token and whether it came from the cookie."""
    header = request.headers.get("authorization", "")
    scheme, _, value = header.partition(" ")
    if scheme.lower() == "bearer" and value.strip():
        return value.strip(), False
    cookie = request.cookies.get(COOKIE)
    return (cookie, True) if cookie else (None, False)


def authenticate(request: Request) -> None:
    """App-wide dependency: puts the caller's Identity (or None) on request.state."""
    request.state.user = None
    if not enabled() or request.url.path in OPEN:
        return
    token, from_cookie = token_from(request)
    identity = users.identify(token)
    if identity is None:
        raise SignInRequired(request, "sign in first" if token is None else "your sign-in expired; sign in again")
    request.state.user = identity
    request.state.cookie_auth = from_cookie


def current(request: Request) -> users.Identity | None:
    return getattr(request.state, "user", None)


def require_admin(request: Request) -> None:
    """Deciding about generated code and installing in the pod: admins only."""
    if not enabled():
        return
    identity = current(request)
    if identity is None or not identity.is_admin:
        raise HTTPException(403, "only an admin can do this")


def wants_html(request: Request) -> bool:
    return request.method == "GET" and "text/html" in request.headers.get("accept", "")


async def sign_in_required_handler(_request: Request, exc: SignInRequired):
    request = exc.request
    if wants_html(request):
        target = request.url.path + (f"?{request.url.query}" if request.url.query else "")
        response = RedirectResponse(f"/login?next={quote(target)}", status_code=303)
    else:
        response = JSONResponse({"detail": exc.detail}, status_code=401,
                                headers={"WWW-Authenticate": "Bearer"})
    if token_from(request)[1]:
        response.delete_cookie(COOKIE)
    return response


def safe_next(raw: str | None) -> str:
    """Only same-site paths, so the login page can't bounce people elsewhere."""
    if raw and raw.startswith("/") and not raw.startswith("//") and "\\" not in raw:
        return raw
    return "/"
