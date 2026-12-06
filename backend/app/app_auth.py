"""Single-user password login for the dashboard.

Off unless APP_PASSWORD is set. When on, every /api route and WebSocket needs the session
cookie that POST /api/app-auth/login sets. The cookie holds only an expiry and a signature:
    <expiry unix seconds>.<HMAC-SHA256(secret + password, expiry)>
so nothing is stored per session, and changing APP_PASSWORD logs out every device.
"""
import asyncio
from collections import defaultdict, deque
import hashlib
import hmac
import os
from pathlib import Path
import secrets
import time

from fastapi import APIRouter, Request, Response
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from starlette.requests import HTTPConnection

COOKIE = "screener_session"
PREFIX = "/api/app-auth"
# Reachable without logging in: the login itself and "do I need to log in?".
OPEN_PATHS = {f"{PREFIX}/login", f"{PREFIX}/session"}
MAX_FAILURES = 5
FAILURE_WINDOW = 15 * 60
FAILURE_DELAY = 1.0


def load_secret(value, path):
    """APP_SESSION_SECRET, else a random secret kept in a private file next to the app."""
    if value and value.strip():
        return value.strip().encode()
    path = Path(path)
    try:
        return path.read_bytes().strip()
    except FileNotFoundError:
        pass
    secret = secrets.token_hex(32).encode()
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        # Another process created it first; use theirs.
        return path.read_bytes().strip()
    with os.fdopen(fd, "wb") as file:
        file.write(secret + b"\n")
    return secret


class LoginBody(BaseModel):
    password: str


class AppAuth:
    def __init__(self, password, secret=None, secret_path=None, days=30, secure=False, clock=time.time):
        self.password = (password or "").strip()
        self._secret_value = secret
        self._secret_path = secret_path
        self._secret = None
        self.max_age = int(days * 86400)
        self.secure = secure
        self.clock = clock
        self.failures = defaultdict(deque)

    @property
    def enabled(self):
        return bool(self.password)

    def _key(self):
        if self._secret is None:
            self._secret = load_secret(self._secret_value, self._secret_path)
        return self._secret + b"\0" + self.password.encode()

    def _sign(self, expiry):
        return hmac.new(self._key(), str(expiry).encode(), hashlib.sha256).hexdigest()

    def issue(self):
        expiry = int(self.clock()) + self.max_age
        return f"{expiry}.{self._sign(expiry)}"

    def valid(self, token):
        if not self.enabled or not token or token.count(".") != 1:
            return False
        expiry, signature = token.split(".")
        if not expiry.isdigit() or int(expiry) <= self.clock():
            return False
        return hmac.compare_digest(signature, self._sign(int(expiry)))

    def authenticated(self, connection):
        """True when no login is needed or the request carries a valid session cookie."""
        return not self.enabled or self.valid(connection.cookies.get(COOKIE))

    def password_matches(self, attempt):
        # Compare fixed-length digests so the time taken doesn't hint at the password's length.
        digest = lambda text: hashlib.sha256(text.encode()).digest()
        return hmac.compare_digest(digest(attempt), digest(self.password))

    def retry_after(self, client):
        """Seconds until this client may try again, or 0."""
        recent = self.failures[client]
        while recent and recent[0] <= self.clock() - FAILURE_WINDOW:
            recent.popleft()
        if len(recent) < MAX_FAILURES:
            return 0
        return max(1, int(recent[0] + FAILURE_WINDOW - self.clock()))

    def router(self):
        router = APIRouter(prefix=PREFIX)

        @router.get("/session")
        async def session(request: Request):
            return {"required": self.enabled, "authenticated": self.authenticated(request)}

        @router.post("/login", status_code=204)
        async def login(body: LoginBody, request: Request):
            if not self.enabled:
                return Response(status_code=204)
            client = request.client.host if request.client else "unknown"
            wait = self.retry_after(client)
            if wait:
                minutes = (wait + 59) // 60
                return JSONResponse(
                    {"detail": f"Too many wrong passwords. Try again in {minutes} min."},
                    status_code=429, headers={"Retry-After": str(wait)},
                )
            if not self.password_matches(body.password):
                self.failures[client].append(self.clock())
                await asyncio.sleep(FAILURE_DELAY)
                return JSONResponse({"detail": "Wrong password."}, status_code=401)
            self.failures.pop(client, None)
            response = Response(status_code=204)
            response.set_cookie(COOKIE, self.issue(), max_age=self.max_age, httponly=True,
                                secure=self.secure, samesite="lax", path="/")
            return response

        @router.post("/logout", status_code=204)
        async def logout():
            response = Response(status_code=204)
            response.delete_cookie(COOKIE, path="/", httponly=True, secure=self.secure, samesite="lax")
            return response

        return router


class AppAuthGate:
    """ASGI middleware: blocks /api and WebSocket requests without a valid session.

    Add it before CORSMiddleware so CORS wraps it and the browser can read the 401.
    """

    def __init__(self, app, auth: AppAuth):
        self.app = app
        self.auth = auth

    async def __call__(self, scope, receive, send):
        if scope["type"] not in ("http", "websocket") or not self.auth.enabled:
            return await self.app(scope, receive, send)
        path = scope["path"]
        guarded = scope["type"] == "websocket" or (path.startswith("/api/") and path not in OPEN_PATHS)
        if not guarded or scope.get("method") == "OPTIONS" or self.auth.authenticated(HTTPConnection(scope)):
            return await self.app(scope, receive, send)
        if scope["type"] == "websocket":
            await send({"type": "websocket.close", "code": 1008})
            return
        # login_required tells the dashboard this is the app login, not the Kite connection.
        response = JSONResponse({"detail": "Log in to continue.", "login_required": True},
                                status_code=401, headers={"Cache-Control": "no-store"})
        await response(scope, receive, send)
