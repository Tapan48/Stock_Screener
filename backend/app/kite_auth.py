"""Kite login, one session per person. Broker tokens never leave the backend."""
import asyncio
from datetime import datetime, timedelta
import hashlib
import hmac
import json
import os
from pathlib import Path
import secrets
import tempfile
import time
from urllib.parse import urlencode, urlsplit
from zoneinfo import ZoneInfo

from fastapi import APIRouter, Request
from fastapi.responses import RedirectResponse
from kiteconnect import KiteConnect
from kiteconnect.exceptions import TokenException

IST = ZoneInfo("Asia/Kolkata")
COOKIE = "kite_login_state"
AUTH_PATH = "/api/auth/kite"


def now_ist():
    return datetime.now(IST)


def next_expiry(now=None):
    now = (now or now_ist()).astimezone(IST)
    expiry = now.replace(hour=6, minute=0, second=0, microsecond=0)
    return expiry if now < expiry else expiry + timedelta(days=1)


class KiteSession:
    def __init__(self, *, mode, api_key, api_secret, path, frontend_url, callback_url, legacy_token=None):
        self.mode = mode
        self.api_key = api_key
        self.api_secret = api_secret
        self.path = Path(path)
        self.frontend_url = frontend_url.rstrip("/")
        self.callback_url = callback_url
        for url in (self.frontend_url, self.callback_url):
            parsed = urlsplit(url)
            if parsed.scheme not in {"http", "https"} or not parsed.netloc or parsed.username or parsed.password or parsed.query or parsed.fragment:
                raise ValueError("Frontend and callback URLs must be absolute HTTP(S) URLs without credentials or query parameters")
        if urlsplit(callback_url).path != AUTH_PATH + "/callback":
            raise ValueError("KITE_REDIRECT_URL must end in /api/auth/kite/callback")
        self.legacy_token = legacy_token
        self.client = None
        self.expires_at = None
        self.state = "disconnected"
        self.ready = False
        self.data_error = False
        self.pending = {}
        self.lock = asyncio.Lock()
        self.activate = None
        self.deactivate = None
        self.notify = None

    @property
    def configured(self):
        return bool(self.api_key and self.api_secret)

    @property
    def connected(self):
        return self.client is not None and self.expires_at is not None and now_ist() < self.expires_at

    def status(self):
        state = self.state
        if self.mode == "mock":
            state = "mock"
        elif self.expires_at and now_ist() >= self.expires_at:
            state = "expired"
        elif not self.configured and not self.connected:
            state = "not_configured"
        return {
            "data_mode": self.mode,
            "status": state,
            "connected": self.connected if self.mode == "live" else False,
            "can_connect": self.mode == "live" and self.configured,
            "data_ready": self.mode == "mock" or (self.connected and self.ready),
            "data_error": self.data_error,
            "expires_at": self.expires_at.isoformat() if self.connected else None,
            # Use the callback host for the login cookie even when the UI uses an alias.
            "login_url": self.callback_url.removesuffix("/callback") + "/login",
        }

    def _client(self):
        return KiteConnect(api_key=self.api_key, timeout=10)

    def _save(self, record):
        record["api_key_hash"] = hashlib.sha256((self.api_key or "").encode()).hexdigest()
        fd, temporary = tempfile.mkstemp(prefix=".kite-session-", dir=self.path.parent)
        try:
            os.fchmod(fd, 0o600)
            with os.fdopen(fd, "w") as file:
                json.dump(record, file)
                file.flush()
                os.fsync(file.fileno())
            os.replace(temporary, self.path)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)

    def _stored(self):
        # An expired/corrupt saved session must not resurrect a stale .env token.
        if self.path.exists():
            try:
                record = json.loads(self.path.read_text())
                if not isinstance(record, dict):
                    raise ValueError("Invalid session record")
                expected = hashlib.sha256((self.api_key or "").encode()).hexdigest()
                if record.get("api_key_hash") != expected:
                    return None
                if not record.get("access_token"):
                    self.state = "expired"
                    return None
                if not isinstance(record["access_token"], str):
                    raise ValueError("Invalid token format")
                expiry = datetime.fromisoformat(record["expires_at"])
                if expiry.tzinfo is None or expiry <= now_ist():
                    self.state = "expired"
                    return None
                return record["access_token"], expiry
            except (OSError, ValueError, KeyError, TypeError):
                self.state = "error"
                return None
        if self.legacy_token:
            return self.legacy_token, next_expiry()
        return None

    async def _announce(self):
        if self.notify:
            await self.notify(self.status())

    async def _attach(self, client, expiry):
        if self.deactivate:
            await self.deactivate()
        self.client = client
        self.expires_at = expiry
        self.state = "connected"
        self.ready = False
        self.data_error = False
        await self._announce()
        try:
            if self.activate:
                await self.activate(client)
            if not self.connected:
                await self._expire()
                return
            self.ready = True
        except TokenException:
            await self._expire()
            return
        except Exception:
            # Keep a valid login when data loading fails; do not expose SDK errors.
            self.data_error = True
        await self._announce()

    async def restore(self):
        if self.mode != "live" or not self.api_key:
            return
        async with self.lock:
            record = self._stored()
            if not record:
                if self.state == "expired":
                    await self._expire()
                return
            token, expiry = record
            client = self._client()
            client.set_access_token(token)
            try:
                await asyncio.to_thread(client.profile)
                self._save({"access_token": token, "expires_at": expiry.isoformat()})
            except TokenException:
                await self._expire()
                return
            except Exception:
                self.state = "error"
                return
            await self._attach(client, expiry)

    async def _expire(self):
        self.ready = False
        self.client = None
        self.state = "expired"
        self.data_error = False
        self.legacy_token = None
        try:
            self._save({"expired": True})
        except OSError:
            # The in-memory session remains unusable even if disk cleanup fails.
            pass
        if self.deactivate:
            await self.deactivate()
        await self._announce()

    async def check_expiry(self, verify=False):
        if self.mode != "live" or self.lock.locked():
            return
        async with self.lock:
            if not self.client:
                return
            if not self.connected:
                await self._expire()
            elif verify:
                try:
                    await asyncio.to_thread(self.client.profile)
                except TokenException:
                    await self._expire()
                except Exception:
                    # A temporary outage is not proof that a session was revoked.
                    pass

    async def monitor(self):
        cycles = 0
        while True:
            await asyncio.sleep(15)
            cycles += 1
            await self.check_expiry(verify=cycles % 4 == 0)

    def login(self, request):
        if self.mode != "live" or not self.configured:
            return self._redirect("not_configured")
        clock = time.monotonic()
        self.pending = {key: deadline for key, deadline in self.pending.items() if deadline > clock}
        old = request.cookies.get(COOKIE)
        self.pending.pop(old, None)
        if len(self.pending) >= 20:
            return self._redirect("busy")
        state = secrets.token_urlsafe(32)
        self.pending[state] = clock + 300
        url = self._client().login_url() + "&" + urlencode({"redirect_params": urlencode({"state": state})})
        response = RedirectResponse(url, status_code=303)
        response.set_cookie(COOKIE, state, max_age=300, httponly=True, secure=urlsplit(self.callback_url).scheme == "https", samesite="lax", path=AUTH_PATH)
        response.headers["Cache-Control"] = "no-store"
        response.headers["Referrer-Policy"] = "no-referrer"
        return response

    def _redirect(self, outcome):
        response = RedirectResponse(self.frontend_url + "/?" + urlencode({"kite_auth": outcome}), status_code=303)
        response.delete_cookie(COOKIE, path=AUTH_PATH)
        response.headers["Cache-Control"] = "no-store"
        response.headers["Referrer-Policy"] = "no-referrer"
        return response

    async def callback(self, request):
        params = request.query_params
        state = params.get("state", "")
        cookie = request.cookies.get(COOKIE, "")
        if not state or not cookie or not hmac.compare_digest(state, cookie) or self.pending.get(state, 0) <= time.monotonic():
            return self._redirect("invalid_state")
        self.pending.pop(state, None)  # Consume before I/O: callbacks cannot be replayed.
        if params.get("status") != "success" or not params.get("request_token"):
            return self._redirect("denied")
        if self.mode != "live" or not self.configured:
            return self._redirect("not_configured")
        async with self.lock:
            try:
                client = self._client()
                session = await asyncio.to_thread(client.generate_session, params["request_token"], api_secret=self.api_secret)
                token = session["access_token"]
                client.set_access_token(token)
                await asyncio.to_thread(client.profile)
                expiry = next_expiry()
            except Exception:
                return self._redirect("failed")
            try:
                self._save({"access_token": token, "expires_at": expiry.isoformat()})
            except OSError:
                return self._redirect("storage_error")
            await self._attach(client, expiry)
            return self._redirect("success" if self.connected and self.ready else "data_error" if self.connected else "failed")


def auth_router(session):
    """Kite login routes. `session` is one KiteSession, or a function picking the
    logged-in person's session from the request (each person has their own Kite app)."""
    resolve = session if callable(session) and not isinstance(session, KiteSession) else lambda request: session
    router = APIRouter(prefix=AUTH_PATH)

    @router.get("/status")
    async def status(request: Request):
        current = resolve(request)
        await current.check_expiry()
        return current.status()

    @router.get("/login")
    async def login(request: Request):
        return resolve(request).login(request)

    @router.get("/callback")
    async def callback(request: Request):
        return await resolve(request).callback(request)

    return router
