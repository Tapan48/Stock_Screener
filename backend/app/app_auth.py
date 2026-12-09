"""Password login for the dashboard: one person, or several people who each see their own portfolio.

Off unless a password is set. When on, every /api route and WebSocket needs the session cookie
that POST /api/app-auth/login sets. The cookie holds only the user, an expiry and a signature:
    <user>.<expiry unix seconds>.<HMAC-SHA256(secret + that user's password, "user|expiry")>
so nothing is stored per session, and changing a user's password logs out only that user's devices.
"""
import asyncio
from collections import defaultdict, deque
import hashlib
import hmac
import os
from pathlib import Path
import re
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
USERNAME = re.compile(r"^[a-z0-9_-]{1,32}$")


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
    # Optional when there is only one user.
    username: str = ""
    password: str


def _digest(text):
    return hashlib.sha256(text.encode()).digest()


class AppAuth:
    """`users` is {name: password}, or a single password string for the one-user setup."""

    def __init__(self, users, secret=None, secret_path=None, days=30, secure=False, clock=time.time,
                 default_user="tapan"):
        if not isinstance(users, dict):
            users = {default_user: users}
        self.users = {name: (password or "").strip() for name, password in users.items()}
        for name in self.users:
            if not USERNAME.match(name):
                raise ValueError(f"Invalid user name {name!r}: use lowercase letters, digits, - or _")
        self.default_user = next(iter(self.users))
        self._secret_value = secret
        self._secret_path = secret_path
        self._secret = None
        self.max_age = int(days * 86400)
        self.secure = secure
        self.clock = clock
        self.failures = defaultdict(deque)

    @property
    def enabled(self):
        return any(self.users.values())

    @property
    def multi_user(self):
        return len(self.users) > 1

    @property
    def password(self):
        """The single user's password (kept for the one-user setup and its tests)."""
        return self.users[self.default_user]

    @password.setter
    def password(self, value):
        self.users[self.default_user] = (value or "").strip()

    def _key(self, user):
        if self._secret is None:
            self._secret = load_secret(self._secret_value, self._secret_path)
        return self._secret + b"\0" + self.users[user].encode()

    def _sign(self, user, expiry):
        return hmac.new(self._key(user), f"{user}|{expiry}".encode(), hashlib.sha256).hexdigest()

    def issue(self, user=None):
        user = user or self.default_user
        expiry = int(self.clock()) + self.max_age
        return f"{user}.{expiry}.{self._sign(user, expiry)}"

    def user_of(self, token):
        """The user a session cookie belongs to, or None if it is missing, forged or expired."""
        if not self.enabled or not token or token.count(".") != 2:
            return None
        user, expiry, signature = token.split(".")
        if not self.users.get(user) or not expiry.isdigit() or int(expiry) <= self.clock():
            return None
        return user if hmac.compare_digest(signature, self._sign(user, int(expiry))) else None

    def valid(self, token):
        return self.user_of(token) is not None

    def user(self, connection):
        """Who is asking: the default user when login is off, else the cookie's user (or None)."""
        if not self.enabled:
            return self.default_user
        return self.user_of(connection.cookies.get(COOKIE))

    def authenticated(self, connection):
        """True when no login is needed or the request carries a valid session cookie."""
        return self.user(connection) is not None

    def check(self, username, attempt):
        """The user these credentials belong to, or None. Takes the same time whether or not the name exists."""
        name = (username or "").strip().lower() or (self.default_user if not self.multi_user else "")
        password = self.users.get(name) or ""
        # Compare fixed-length digests so the time taken doesn't hint at the password's length.
        matches = hmac.compare_digest(_digest(attempt), _digest(password or secrets.token_hex(16)))
        return name if matches and password else None

    def password_matches(self, attempt):
        return self.check("", attempt) is not None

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
            user = self.user(request)
            return {
                "required": self.enabled,
                "authenticated": user is not None,
                "user": user if self.enabled else None,
                # The login page asks for a name only when there is more than one person.
                "multi_user": self.multi_user,
            }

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
            user = self.check(body.username, body.password)
            if user is None:
                self.failures[client].append(self.clock())
                await asyncio.sleep(FAILURE_DELAY)
                detail = "Wrong name or password." if self.multi_user else "Wrong password."
                return JSONResponse({"detail": detail}, status_code=401)
            self.failures.pop(client, None)
            response = Response(status_code=204)
            response.set_cookie(COOKIE, self.issue(user), max_age=self.max_age, httponly=True,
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
