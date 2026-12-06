"""Browser-test-only server. All broker calls are fake; never deploy this module."""
import asyncio
import json
import os
from pathlib import Path
import socket
import sys
import tempfile
from urllib.parse import parse_qs, urlencode

from fastapi import Request
from fastapi.responses import HTMLResponse, RedirectResponse

_fixture_dir = tempfile.TemporaryDirectory(prefix="stock-screener-auth-test-")
# Never read or write the developer's saved watchlist: start from the default list.
os.environ["WATCHLIST_FILE"] = str(Path(_fixture_dir.name) / "watchlist.json")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
import main

_catalogue = json.loads((main.APP_DIR / "demo_instruments.json").read_text())
main.APP_DIR = Path(_fixture_dir.name)
main.auth.path = main.APP_DIR / ".kite-session.json"


class FakeKite:
    def __init__(self):
        self.access_token = None

    def login_url(self):
        return "http://127.0.0.1:18001/fake-kite/login?api_key=test-key"

    def generate_session(self, request_token, api_secret):
        if request_token != "approved-test-request" or api_secret != "test-secret":
            raise ValueError("Invalid test exchange")
        return {"access_token": "test-session-token"}

    def set_access_token(self, token):
        self.access_token = token

    def profile(self):
        if self.access_token != "test-session-token":
            raise ValueError("Invalid test session")
        return {"user_id": "demo"}

    def holdings(self):
        return [{**stock, "exchange": "NSE"} for stock in _catalogue if stock["tradingsymbol"] in {"SBIN", "RELIANCE", "HDFCBANK"}]

    def instruments(self, exchange):
        return [{**stock, "exchange": exchange} for stock in _catalogue] if exchange == "NSE" else []

    def historical_data(self, instrument_token, **kwargs):
        symbol = next(stock["tradingsymbol"] for stock in _catalogue if stock["instrument_token"] == instrument_token)
        return main.generate_mock_historical_data(symbol)


class FakeTicker:
    def __init__(self, *args, **kwargs):
        pass

    def close(self):
        pass


main.auth._client = FakeKite
main.KiteTicker = FakeTicker
main.start_kite_ticker = lambda: None
# Fail loudly if any test accidentally attempts a real broker connection.
socket.socket.connect = lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("Unexpected outbound connection"))
app = main.app


@app.get("/fake-kite/login")
async def fake_login(request: Request):
    state = parse_qs(request.query_params["redirect_params"])["state"][0]
    approved = main.auth.callback_url + "?" + urlencode({"state": state, "status": "success", "request_token": "approved-test-request"})
    denied = main.auth.callback_url + "?" + urlencode({"state": state, "status": "cancelled"})
    return HTMLResponse(f'<h1>Fake Kite login for tests</h1><a href="{approved}">Approve test login</a><a href="{denied}">Cancel test login</a>')


@app.post("/test/expire")
async def expire():
    async with main.auth.lock:
        await main.auth._expire()
    return {"expired": True}


@app.post("/test/restore")
async def restore():
    async with main.auth.lock:
        await main.stop_live_session()
        main.auth.client = None
        main.auth.ready = False
    await main.auth.restore()
    return {"restored": main.auth.connected}
