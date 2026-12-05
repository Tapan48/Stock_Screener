import asyncio
from datetime import datetime, timedelta
import json
from pathlib import Path
import stat
import sys
import tempfile
import time
import unittest
from unittest.mock import AsyncMock, MagicMock, patch
from urllib.parse import parse_qs, urlsplit

from fastapi import FastAPI
from fastapi.testclient import TestClient
from kiteconnect.exceptions import TokenException

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
from kite_auth import AUTH_PATH, COOKIE, IST, KiteSession, auth_router, next_expiry, now_ist


class KiteAuthTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.path = Path(self.directory.name) / ".kite-session.json"
        self.session = KiteSession(
            mode="live", api_key="test-key", api_secret="test-secret", path=self.path,
            frontend_url="http://localhost:3000", callback_url="http://localhost:8000/api/auth/kite/callback",
        )
        self.provider = MagicMock()
        self.provider.login_url.return_value = "https://kite.zerodha.com/connect/login?v=3&api_key=test-key"
        self.provider.generate_session.return_value = {"access_token": "test-access-token"}
        self.session._client = lambda: self.provider
        self.session.activate = AsyncMock()
        self.session.deactivate = AsyncMock()
        self.session.notify = AsyncMock()
        self.app = FastAPI()
        self.app.include_router(auth_router(self.session))
        self.client = TestClient(self.app)
        self.client.__enter__()

    def tearDown(self):
        self.client.__exit__(None, None, None)
        self.directory.cleanup()

    def begin(self):
        response = self.client.get(AUTH_PATH + "/login", follow_redirects=False)
        self.assertEqual(response.status_code, 303)
        query = parse_qs(urlsplit(response.headers["location"]).query)
        state = parse_qs(query["redirect_params"][0])["state"][0]
        return response, state

    def finish(self, state, **changes):
        params = {"state": state, "status": "success", "request_token": "test-request-token", **changes}
        return self.client.get(AUTH_PATH + "/callback", params=params, follow_redirects=False)

    def test_cookie_bound_login_and_private_persistence(self):
        response, state = self.begin()
        cookie = response.headers["set-cookie"].lower()
        self.assertIn("httponly", cookie)
        self.assertIn("samesite=lax", cookie)
        self.assertIn("max-age=300", cookie)
        self.assertEqual(self.client.cookies[COOKIE], state)
        self.assertEqual(response.headers["cache-control"], "no-store")
        callback = self.finish(state)
        self.assertEqual(callback.headers["location"], "http://localhost:3000/?kite_auth=success")
        self.provider.generate_session.assert_called_once_with("test-request-token", api_secret="test-secret")
        self.session.activate.assert_awaited_once_with(self.provider)
        self.assertEqual(stat.S_IMODE(self.path.stat().st_mode), 0o600)
        self.assertEqual(json.loads(self.path.read_text())["access_token"], "test-access-token")
        status = self.client.get(AUTH_PATH + "/status")
        self.assertTrue(status.json()["connected"])
        self.assertTrue(status.json()["data_ready"])
        for secret in ("test-secret", "test-access-token", "test-request-token"):
            self.assertNotIn(secret, status.text + str(callback.headers))
        self.assertNotIn(COOKIE, self.client.cookies)

    def test_callback_requires_matching_cookie_and_state(self):
        _, state = self.begin()
        self.assertIn("invalid_state", self.finish("wrong").headers["location"])
        # A copied callback in a different browser must not succeed.
        self.client.cookies.clear()
        self.assertIn("invalid_state", self.finish(state).headers["location"])
        self.provider.generate_session.assert_not_called()

    def test_callback_expiry_and_replay(self):
        _, state = self.begin()
        self.session.pending[state] = time.monotonic() - 1
        self.assertIn("invalid_state", self.finish(state).headers["location"])
        _, state = self.begin()
        self.finish(state)
        self.client.cookies.set(COOKIE, state)
        self.assertIn("invalid_state", self.finish(state).headers["location"])
        self.provider.generate_session.assert_called_once()

    def test_denied_or_missing_request_token_never_calls_provider(self):
        for changes in ({"status": "cancelled"}, {"request_token": ""}):
            _, state = self.begin()
            response = self.finish(state, **changes)
            self.assertIn("denied", response.headers["location"])
        self.provider.generate_session.assert_not_called()
        self.assertFalse(self.path.exists())

    def test_exchange_failure_is_sanitized_and_does_not_save(self):
        _, state = self.begin()
        self.provider.generate_session.side_effect = TokenException("secret failure: test-secret")
        response = self.finish(state)
        self.assertIn("kite_auth=failed", response.headers["location"])
        self.assertNotIn("test-secret", response.text + str(response.headers))
        self.assertFalse(self.path.exists())
        self.assertFalse(self.session.connected)

    def test_failed_save_keeps_existing_session_untouched(self):
        _, state = self.begin()
        with patch.object(self.session, "_save", side_effect=OSError("disk unavailable")):
            response = self.finish(state)
        self.assertIn("storage_error", response.headers["location"])
        self.assertFalse(self.session.connected)
        self.session.activate.assert_not_awaited()

    def test_data_failure_keeps_login_and_exposes_retry_state(self):
        _, state = self.begin()
        self.session.activate.side_effect = RuntimeError("provider data error")
        response = self.finish(state)
        self.assertIn("data_error", response.headers["location"])
        self.assertTrue(self.session.connected)
        self.assertFalse(self.session.ready)
        self.assertTrue(self.session.status()["data_error"])

    def test_reconnect_replaces_previous_token_and_connection(self):
        _, state = self.begin()
        self.finish(state)
        self.provider.generate_session.return_value = {"access_token": "replacement-test-token"}
        _, state = self.begin()
        self.finish(state)
        self.assertEqual(json.loads(self.path.read_text())["access_token"], "replacement-test-token")
        self.assertEqual(self.session.deactivate.await_count, 2)
        self.assertEqual(self.session.activate.await_count, 2)

    def test_restore_saved_session_after_restart(self):
        _, state = self.begin()
        self.finish(state)
        self.session.client = None
        self.session.ready = False
        self.client.portal.call(self.session.restore)
        self.provider.set_access_token.assert_called_with("test-access-token")
        self.assertTrue(self.session.connected)
        self.assertTrue(self.session.ready)

    def test_expiry_disables_data_and_clears_disk_token(self):
        _, state = self.begin()
        self.finish(state)
        self.session.expires_at = now_ist() - timedelta(seconds=1)
        status = self.client.get(AUTH_PATH + "/status").json()
        self.assertEqual(status["status"], "expired")
        self.assertFalse(status["connected"])
        self.assertFalse(status["data_ready"])
        self.assertNotIn("access_token", json.loads(self.path.read_text()))
        self.session.legacy_token = "stale-env-token"
        self.assertIsNone(self.session._stored())

    def test_provider_revocation_expires_session_but_outage_does_not(self):
        _, state = self.begin()
        self.finish(state)
        self.provider.profile.side_effect = ConnectionError()
        self.client.portal.call(self.session.check_expiry, True)
        self.assertTrue(self.session.connected)
        self.provider.profile.side_effect = TokenException("expired")
        self.client.portal.call(self.session.check_expiry, True)
        self.assertFalse(self.session.connected)
        self.assertEqual(self.session.status()["status"], "expired")

    def test_corrupt_expired_or_different_app_session_never_uses_env_token(self):
        self.session.legacy_token = "old-token"
        for contents in ("{broken", "[]", "null", '"string"', json.dumps({"api_key_hash": "different"}), json.dumps({})):
            self.path.write_text(contents)
            self.assertIsNone(self.session._stored())
            self.client.portal.call(self.session.restore)
            self.assertFalse(self.session.connected)
        self.provider.set_access_token.assert_not_called()

    def test_unconfigured_and_mock_modes_do_not_start_login(self):
        self.session.api_secret = ""
        self.assertFalse(self.client.get(AUTH_PATH + "/status").json()["can_connect"])
        response = self.client.get(AUTH_PATH + "/login", follow_redirects=False)
        self.assertIn("not_configured", response.headers["location"])
        self.session.mode = "mock"
        self.assertEqual(self.client.get(AUTH_PATH + "/status").json()["status"], "mock")
        self.provider.generate_session.assert_not_called()
        self.provider.profile.assert_not_called()

    def test_expiry_uses_indian_time_boundary(self):
        before = datetime(2026, 12, 5, 5, 59, tzinfo=IST)
        after = datetime(2026, 12, 5, 6, 0, tzinfo=IST)
        self.assertEqual(next_expiry(before), after)
        self.assertEqual(next_expiry(after), after + timedelta(days=1))


if __name__ == "__main__":
    unittest.main()
