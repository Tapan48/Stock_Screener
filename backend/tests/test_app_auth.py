"""Password login: cookie signing, the gate on HTTP and WebSockets, and the brute-force guard."""
from pathlib import Path
import stat
import sys
import tempfile
import unittest
from unittest.mock import patch

from fastapi import FastAPI, WebSocket
from fastapi.middleware.cors import CORSMiddleware
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
import app_auth  # noqa: E402
from app_auth import COOKIE, AppAuth, AppAuthGate, load_secret  # noqa: E402

ORIGIN = "http://localhost:3000"


def make_app(auth):
    app = FastAPI()
    app.include_router(auth.router())
    app.add_middleware(AppAuthGate, auth=auth)
    app.add_middleware(CORSMiddleware, allow_origins=[ORIGIN], allow_credentials=True,
                       allow_methods=["GET", "POST", "DELETE"], allow_headers=["*"])

    @app.get("/api/stocks/signals")
    async def signals():
        return {"stocks": ["SBIN"]}

    @app.get("/api/auth/kite/status")
    async def kite_status():
        return {"connected": True}

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    @app.websocket("/ws/live")
    async def live(websocket: WebSocket):
        await websocket.accept()
        await websocket.send_json({"type": "initial_data"})
        await websocket.close()

    return app


class Clock:
    def __init__(self):
        self.now = 1_000_000.0

    def __call__(self):
        return self.now


class AppAuthTests(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        self.auth = AppAuth("right-pass", secret="s3cret", days=30, clock=self.clock)
        self.client = TestClient(make_app(self.auth))
        patcher = patch.object(app_auth, "FAILURE_DELAY", 0)
        patcher.start()
        self.addCleanup(patcher.stop)

    def login(self, password="right-pass"):
        return self.client.post("/api/app-auth/login", json={"password": password}, headers={"origin": ORIGIN})

    def test_off_without_password_leaves_everything_open(self):
        client = TestClient(make_app(AppAuth("")))
        self.assertEqual(client.get("/api/stocks/signals").status_code, 200)
        self.assertEqual(client.get("/api/app-auth/session").json(), {"required": False, "authenticated": True})
        with client.websocket_connect("/ws/live") as ws:
            self.assertEqual(ws.receive_json(), {"type": "initial_data"})

    def test_api_and_websocket_need_a_session(self):
        response = self.client.get("/api/stocks/signals", headers={"origin": ORIGIN})
        self.assertEqual(response.status_code, 401)
        self.assertEqual(response.json(), {"detail": "Log in to continue.", "login_required": True})
        # CORS wraps the gate, so the dashboard can read the 401 and show the login page.
        self.assertEqual(response.headers["access-control-allow-origin"], ORIGIN)
        self.assertEqual(self.client.get("/api/auth/kite/status").status_code, 401)
        with self.assertRaises(WebSocketDisconnect) as closed:
            with self.client.websocket_connect("/ws/live") as ws:
                ws.receive_json()
        self.assertEqual(closed.exception.code, 1008)
        # Open: the session check, the login and paths outside /api.
        self.assertEqual(self.client.get("/api/app-auth/session").json(), {"required": True, "authenticated": False})
        self.assertEqual(self.client.get("/health").status_code, 200)
        self.assertEqual(self.client.options("/api/stocks/signals", headers={
            "origin": ORIGIN, "access-control-request-method": "GET"}).status_code, 200)

    def test_login_logout_round_trip(self):
        self.assertEqual(self.login("wrong").status_code, 401)
        self.assertNotIn(COOKIE, self.client.cookies)
        response = self.login()
        self.assertEqual(response.status_code, 204)
        cookie = response.headers["set-cookie"]
        for part in ("HttpOnly", "SameSite=lax", "Path=/", f"Max-Age={30 * 86400}"):
            self.assertIn(part, cookie)
        self.assertNotIn("right-pass", cookie)
        self.assertEqual(self.client.get("/api/stocks/signals").json(), {"stocks": ["SBIN"]})
        self.assertTrue(self.client.get("/api/app-auth/session").json()["authenticated"])
        with self.client.websocket_connect("/ws/live") as ws:
            self.assertEqual(ws.receive_json(), {"type": "initial_data"})
        self.assertEqual(self.client.post("/api/app-auth/logout").status_code, 204)
        self.assertEqual(self.client.get("/api/stocks/signals").status_code, 401)

    def test_tampered_expired_and_old_password_cookies_are_rejected(self):
        token = self.auth.issue()
        self.assertTrue(self.auth.valid(token))
        expiry, signature = token.split(".")
        self.assertFalse(self.auth.valid(f"{int(expiry) + 1}.{signature}"))
        self.assertFalse(self.auth.valid(f"{expiry}.{'0' * len(signature)}"))
        for junk in ("", "abc", "1.2.3", "x.y"):
            self.assertFalse(self.auth.valid(junk))
        self.clock.now += 30 * 86400 + 1
        self.assertFalse(self.auth.valid(token))
        # Changing the password logs out every device.
        fresh = self.auth.issue()
        self.auth.password = "new-pass"
        self.assertFalse(self.auth.valid(fresh))
        # A different server secret doesn't accept it either.
        self.auth.password = "right-pass"
        self.assertFalse(AppAuth("right-pass", secret="other", clock=self.clock).valid(fresh))

    def test_too_many_wrong_passwords_lock_out_for_a_while(self):
        for _ in range(5):
            self.assertEqual(self.login("wrong").status_code, 401)
        locked = self.login()  # even the right password waits
        self.assertEqual(locked.status_code, 429)
        self.assertEqual(locked.json(), {"detail": "Too many wrong passwords. Try again in 15 min."})
        self.assertEqual(locked.headers["retry-after"], str(15 * 60))
        self.clock.now += 15 * 60
        self.assertEqual(self.login().status_code, 204)
        # A successful login clears the count.
        self.assertEqual(self.auth.retry_after("testclient"), 0)

    def test_secret_file_is_created_once_and_private(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / ".app-session-secret"
            first = load_secret(None, path)
            self.assertEqual(len(first), 64)
            self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)
            self.assertEqual(load_secret("", path), first)
            self.assertEqual(load_secret(" from-env ", path), b"from-env")


if __name__ == "__main__":
    unittest.main()
