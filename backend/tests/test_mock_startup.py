"""Offline acceptance tests: startup, contracts, history and WebSocket lifecycle."""
import asyncio
import importlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from fastapi.testclient import TestClient
import pandas as pd

APP_DIR = Path(__file__).resolve().parents[1] / "app"
sys.path.insert(0, str(APP_DIR))


class MockStartupTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Ignore any real credentials on the developer's machine.
        cls.environment = patch.dict(os.environ, {
            "DATA_MODE": "mock", "API_KEY_TAPAN": "test-key", "ACCESS_TOKEN_TAPAN": "test-token",
            "ALLOW_LAN": "", "LAN_HOST": "", "TELEGRAM_BOT_TOKEN": "", "TELEGRAM_CHAT_ID": "", "APP_PASSWORD": "", "APP_SESSION_SECRET": "test-secret", "APP_USERS": "",
        })
        cls.environment.start()
        # A successful startup must not open an outbound network connection.
        cls.network = patch.object(socket.socket, "connect", side_effect=AssertionError("Unexpected network access"))
        cls.network.start()
        with patch("pandas.read_csv", side_effect=AssertionError("Mock startup must not need generated CSV files")):
            cls.main = importlib.import_module("main")

    @classmethod
    def tearDownClass(cls):
        cls.network.stop()
        cls.environment.stop()

    def setUp(self):
        self.account = self.main.DEFAULT_ACCOUNT
        self.client = TestClient(self.main.app)
        self.client.__enter__()

    def tearDown(self):
        self.client.__exit__(None, None, None)

    def test_health_and_signal_filters(self):
        status = self.client.get("/health").json()
        self.assertEqual(status["data_mode"], "mock")
        self.assertFalse(status["zerodha_connected"])
        self.assertEqual(status["stocks_monitored"], 10)
        self.assertIsNone(self.account.kite)
        self.assertIsNone(self.account.kws)
        response = self.client.get("/api/stocks/signals")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["data_mode"], "mock")
        symbols = []
        for signal in ("BUY", "SELL", "HOLD"):
            stocks = data[f"{signal.lower()}_signals"]
            self.assertTrue(stocks, f"Demo should exercise {signal} filter")
            for stock in stocks:
                symbols.append(stock["symbol"])
                self.assertEqual(stock["signal"], signal)
                self.assertIsInstance(stock["close"], (int, float))
                self.assertIn(stock["indicators"]["rsi_direction"], ["ASCENDING", "DESCENDING", "CONSTANT"])
        self.assertEqual(len(set(symbols)), 10)
        self.assertEqual(len(symbols), 10)

    def test_history_contract_and_periods(self):
        for days in (30, 60, 90, 100):
            response = self.client.get(f"/api/stocks/INFY/history?days={days}")
            self.assertEqual(response.status_code, 200)
            data = response.json()
            self.assertEqual(data["data_mode"], "mock")
            self.assertEqual(len(data["history"]), days)
            dates = [row["date"] for row in data["history"]]
            self.assertEqual(dates, sorted(dates, reverse=True))
            for row in data["history"]:
                for key in ("open", "high", "low", "close"):
                    self.assertIsInstance(row[key], (int, float))
                self.assertGreaterEqual(row["high"], max(row["open"], row["close"]))
                self.assertLessEqual(row["low"], min(row["open"], row["close"]))
                self.assertIsInstance(row["volume"], int)
                for value in row["indicators"].values():
                    self.assertIsInstance(value, (int, float))
            latest, previous = data["history"][:2]
            self.assertAlmostEqual(latest["change_percent"], (latest["close"] / previous["close"] - 1) * 100)

    def test_errors_and_static_route(self):
        self.assertEqual(self.client.get("/api/stocks/UNKNOWN").status_code, 404)
        self.assertEqual(self.client.get("/api/stocks/UNKNOWN/history").status_code, 404)
        for days in (0, -1, 101, "invalid"):
            self.assertEqual(self.client.get(f"/api/stocks/INFY/history?days={days}").status_code, 422)
        popular = self.client.get("/api/stocks/popular").json()
        self.assertIn("stocks", popular)
        self.assertEqual(popular["data_mode"], "mock")
        holdings = self.client.get("/api/stocks/holdings").json()
        self.assertEqual(len(holdings["holdings"]), 3)
        self.assertEqual(holdings["data_mode"], "mock")

    def test_websocket_snapshot_and_disconnect(self):
        with self.client.websocket_connect("/ws/live") as ws:
            initial = ws.receive_json()
            self.assertEqual(initial["type"], "initial_data")
            self.assertEqual(initial["data"]["data_mode"], "mock")
            snapshot = initial["data"]
            rest = self.client.get("/api/stocks/signals").json()
            for group in ("buy_signals", "sell_signals", "hold_signals"):
                self.assertEqual([s["symbol"] for s in snapshot[group]], [s["symbol"] for s in rest[group]])
            self.assertTrue(self.client.get("/health").json()["websocket_active"])
        self.assertEqual(self.account.manager.active_connections, [])

    def test_signal_reasons_name_the_rule_and_numbers(self):
        def evaluate(rsi, close, ma_44, bb_lower, bb_upper, rsi_dir, ma_dir="CONSTANT"):
            latest = {"rsi": rsi, "close": close, "ma_44": ma_44, "bb_lower": bb_lower, "bb_upper": bb_upper}
            with patch.object(self.main, "get_indicator_directions", return_value={"rsi_direction": rsi_dir, "ma_44_direction": ma_dir}):
                return self.main.evaluate_signal(latest, None)

        self.assertEqual(evaluate(28, 110, 100, 90, 120, "ASCENDING"),
                         ("BUY", "Oversold bounce: RSI 28 and rising, price above MA44 ₹100.00"))
        self.assertEqual(evaluate(40, 80, 100, 85, 120, "DESCENDING"),
                         ("SELL", "Breakdown: price below lower Bollinger band (₹85.00), RSI 40 and falling"))
        self.assertEqual(evaluate(50, 105, 100, 90, 120, "ASCENDING"),
                         ("HOLD", "No buy or sell setup: RSI 50 and rising, price above MA44 ₹100.00"))
        self.assertEqual(evaluate(50, 95, 1500, 90, 120, "CONSTANT")[1],
                         "No buy or sell setup: RSI 50 and flat, price below MA44 ₹1,500.00")

        data = self.client.get("/api/stocks/signals").json()
        stocks = data["buy_signals"] + data["sell_signals"] + data["hold_signals"]
        self.assertTrue(all(stock["reason"] for stock in stocks))
        reasons = {stock["symbol"]: stock["reason"] for stock in stocks}
        self.assertTrue(reasons["INFY"].startswith("Pullback in uptrend"))
        self.assertTrue(reasons["SBIN"].startswith("Stalling at upper Bollinger band"))
        holdings = self.client.get("/api/stocks/holdings").json()["holdings"]
        self.assertTrue(all(stock["reason"] for stock in holdings))

    def test_live_prices_refresh_indicators_and_signals(self):
        from datetime import datetime, timedelta
        from zoneinfo import ZoneInfo
        main = self.main
        self.addCleanup(self.account.initialize_stock_data)
        self.addCleanup(self.account.live_prices.clear)
        sbin = next(s for s in self.account.sell_stocks_list if s["tradingsymbol"] == "SBIN")
        token = sbin["instrument_token"]
        history = self.account.historical_data[token]
        last_day = pd.Timestamp(history.iloc[-1]["date"]).date()
        now = datetime.combine(last_day, datetime.min.time(), ZoneInfo("Asia/Kolkata")).replace(hour=14)

        with patch.object(main, "now_ist", return_value=now):
            # A trade from an earlier day (e.g. a pre-open tick) is ignored.
            self.account.record_tick({"instrument_token": token, "last_price": 1.0, "last_trade_time": now - timedelta(days=1)})
            self.assertNotIn(token, self.account.live_prices)
            # Today's trade is kept, with the day's range from the tick.
            crash = round(float(history.iloc[-2]["close"]) * 0.8, 2)
            self.account.record_tick({"instrument_token": token, "last_price": crash, "volume_traded": 123,
                              "last_trade_time": now.replace(tzinfo=None), "ohlc": {"open": 700, "high": 710, "low": crash}})
            self.assertEqual(self.account.live_prices[token]["price"], crash)

            before = main.evaluate_signal(self.account.indicators[token], history)
            changed = self.account.refresh_live_signals()

        # Today's candle already existed, so it is updated in place, not duplicated.
        refreshed = self.account.historical_data[token]
        self.assertEqual(len(refreshed), len(history))
        self.assertEqual(float(self.account.indicators[token]["close"]), crash)
        self.assertNotEqual(float(self.account.indicators[token]["rsi"]), float(history.iloc[-1]["rsi"]))
        self.assertEqual(int(refreshed.iloc[-1]["volume"]), 123)
        after = main.evaluate_signal(self.account.indicators[token], refreshed)
        self.assertNotEqual(before[0], after[0])
        self.assertEqual(changed, ["SBIN"])
        # The API serves the refreshed price, signal and history.
        signals = self.client.get("/api/stocks/signals").json()
        row = next(s for g in ("buy_signals", "sell_signals", "hold_signals") for s in signals[g] if s["symbol"] == "SBIN")
        self.assertEqual((row["close"], row["signal"]), (crash, after[0]))
        self.assertEqual(self.client.get("/api/stocks/SBIN/history?days=1").json()["history"][0]["close"], crash)

    def test_refresh_loop_pushes_signals_only_with_live_prices(self):
        main = self.main

        async def one_cycle(prices):
            with patch.object(main, "DATA_MODE", "live"), patch.object(self.account.auth, "ready", True), \
                 patch.dict(self.account.live_prices, prices, clear=True), \
                 patch.object(self.account, "refresh_live_signals", return_value=[]) as refresh, \
                 patch.object(self.account.manager, "active_connections", [object()]), \
                 patch.object(self.account.manager, "broadcast", new_callable=AsyncMock) as broadcast, \
                 patch.object(main.asyncio, "sleep", side_effect=[None, asyncio.CancelledError]):
                with self.assertRaises(asyncio.CancelledError):
                    await main.refresh_live_signals_loop()
                return refresh.call_count, broadcast.await_count

        self.assertEqual(asyncio.run(one_cycle({})), (0, 0))
        self.assertEqual(asyncio.run(one_cycle({1: {"price": 1.0}})), (1, 1))

    def test_refresh_loop_sends_telegram_alert_when_a_signal_turns_actionable(self):
        main = self.main
        from types import SimpleNamespace
        from telegram_alerts import SignalWatch

        def signals(signal):
            stock = SimpleNamespace(symbol="TCS", source="watchlist", signal=signal, reason="Bounce", close=3480.25)
            return SimpleNamespace(buy_signals=[], sell_signals=[], hold_signals=[stock])

        bot = MagicMock(enabled=True)
        # Three checks: starting point, a change to BUY, then no change.
        with patch.object(main, "DATA_MODE", "live"), patch.object(self.account.auth, "ready", True), \
             patch.dict(self.account.live_prices, {}, clear=True), \
             patch.object(self.account, "get_stock_signals", side_effect=[signals("HOLD"), signals("BUY"), signals("BUY")]), \
             patch.object(self.account, "telegram", bot), patch.object(self.account, "signal_watch", SignalWatch()), \
             patch.object(main.asyncio, "sleep", side_effect=[None, None, None, asyncio.CancelledError]):
            with self.assertRaises(asyncio.CancelledError):
                asyncio.run(main.refresh_live_signals_loop())
        bot.send_alerts.assert_called_once_with(
            [{"symbol": "TCS", "label": "BUY", "section": "Watchlist stock", "reason": "Bounce", "price": 3480.25}],
            main.ALERT_DASHBOARD_URL, "",
        )
        # Off unless both settings are given (this test run has none).
        self.assertFalse(self.account.telegram.enabled)

    def test_password_login_guards_the_real_app(self):
        main = self.main
        from starlette.websockets import WebSocketDisconnect
        origin = self.account.auth.frontend_url
        # Off in this test run, so the app is open as before.
        self.assertFalse(main.app_auth.enabled)
        self.assertIn("holdings", self.client.get("/health").json())
        with patch.dict(main.app_auth.users, {"tapan": "test-pass"}):
            self.assertEqual(self.client.get("/health").json(), {"status": "ok", "data_mode": "mock"})
            denied = self.client.get("/api/stocks/signals", headers={"origin": origin})
            self.assertEqual(denied.status_code, 401)
            self.assertTrue(denied.json()["login_required"])
            self.assertEqual(denied.headers["access-control-allow-origin"], origin)
            self.assertEqual(self.client.post("/api/watchlist", json={"symbol": "WIPRO"}).status_code, 401)
            self.assertEqual(self.client.get("/api/auth/kite/status").status_code, 401)
            # In live mode without Kite, a stranger still only learns that a login is needed.
            with patch.object(main, "DATA_MODE", "live"), patch.object(type(self.account.auth), "connected", False):
                for path in ("/api/stocks/signals", "/api/watchlist"):
                    self.assertEqual(self.client.get(path).json()["detail"], "Log in to continue.")
            with self.assertRaises(WebSocketDisconnect):
                with self.client.websocket_connect("/ws/live", headers={"origin": origin}) as ws:
                    ws.receive_json()
            self.assertEqual(self.client.post("/api/app-auth/login", json={"password": "test-pass"}).status_code, 204)
            self.assertEqual(self.client.get("/api/stocks/signals").status_code, 200)
            with self.client.websocket_connect("/ws/live", headers={"origin": origin}) as ws:
                self.assertEqual(ws.receive_json()["type"], "initial_data")
        self.client.cookies.clear()

    def test_ticker_subscribes_with_plain_ints(self):
        # Holdings read from a CSV carry numpy ints; Kite's subscribe message is JSON and
        # rejects them, which dropped the live feed with 1006 in live mode.
        import numpy as np
        main = self.main

        class FakeTicker:
            MODE_FULL = "full"

            def __init__(self):
                self.sent = []

            def subscribe(self, tokens):
                self.sent.append(json.dumps({"a": "subscribe", "v": tokens}))

            def set_mode(self, mode, tokens):
                self.sent.append(json.dumps({"a": "mode", "v": [mode, tokens]}))

            def close(self):
                raise AssertionError("ticker closed")

        ticker = FakeTicker()
        holding = {"tradingsymbol": "TATAPOWER", "instrument_token": np.int64(877057), "name": "Tata Power"}
        with patch.object(self.account, "kws", ticker), patch.object(type(self.account.auth), "connected", True), \
                patch.object(self.account, "sell_stocks_list", [holding]):
            self.account.on_connect(ticker, None)
        self.assertIn(877057, json.loads(ticker.sent[0])["v"])

    def test_live_candle_is_appended_on_a_new_day(self):
        main = self.main
        history = next(iter(self.account.historical_data.values()))
        next_day = pd.Timestamp(history.iloc[-1]["date"]).date() + pd.Timedelta(days=1)
        quote = {"price": 123.45, "volume": 10, "open": None, "high": None, "low": None}
        updated = main.with_live_candle(history, quote, next_day)
        self.assertEqual(len(updated), len(history) + 1)
        self.assertEqual(updated.iloc[-1]["date"], next_day.isoformat())
        self.assertEqual(float(updated.iloc[-1]["close"]), 123.45)
        self.assertEqual(float(updated.iloc[-2]["close"]), float(history.iloc[-1]["close"]))
        self.assertTrue(pd.notna(updated.iloc[-1]["rsi"]))
        # The stored history is untouched until the refresh swaps it in.
        self.assertEqual(len(next(iter(self.account.historical_data.values()))), len(history))

    def test_phone_access_settings(self):
        main = self.main
        detect = MagicMock(return_value="192.168.0.8")
        # Off by default: nothing extra is trusted and nothing is looked up.
        self.assertEqual(main.lan_settings(False, None, "http://localhost:3000", detect), (set(), set()))
        detect.assert_not_called()
        self.assertEqual(main.lan_settings(True, None, "http://localhost:3000", detect),
                         ({"192.168.0.8"}, {"http://192.168.0.8:3000"}))
        self.assertEqual(main.lan_settings(True, " 10.0.0.5 ", "http://localhost:3000", detect),
                         ({"10.0.0.5"}, {"http://10.0.0.5:3000"}))
        self.assertEqual(main.lan_settings(True, None, "http://localhost:3000", MagicMock(return_value=None)), (set(), set()))
        # This test run has phone access off, so other origins stay blocked.
        self.assertEqual(main.ALLOWED_ORIGINS, {self.account.auth.frontend_url})
        from starlette.websockets import WebSocketDisconnect
        with self.assertRaises(WebSocketDisconnect):
            with self.client.websocket_connect("/ws/live", headers={"origin": "http://192.168.0.8:3000"}) as ws:
                ws.receive_json()

    def test_watchlist_search_add_and_remove(self):
        def watchlist():
            data = self.client.get("/api/stocks/signals").json()
            return {s["symbol"] for g in ("buy_signals", "sell_signals", "hold_signals") for s in data[g] if s["source"] == "watchlist"}

        with patch.object(self.main, "save_watchlist") as save:
            results = self.client.get("/api/watchlist/search", params={"q": "wip"}).json()["results"]
            self.assertEqual(results[0], {"tradingsymbol": "WIPRO", "name": "WIPRO"})
            # Stocks already shown (watchlist or holdings) are not offered again.
            self.assertEqual(self.client.get("/api/watchlist/search", params={"q": "INFY"}).json()["results"], [])
            self.assertEqual(self.client.get("/api/watchlist/search", params={"q": "SBIN"}).json()["results"], [])

            self.assertEqual(self.client.post("/api/watchlist", json={"symbol": " wipro "}).status_code, 201)
            self.assertIn("WIPRO", watchlist())
            self.assertIn("WIPRO", self.account.buy_stocks_symbols)
            self.client.get("/api/stocks/WIPRO/history?days=30").raise_for_status()
            self.assertEqual(self.client.get("/health").json()["watchlist"], 8)

            self.assertEqual(self.client.post("/api/watchlist", json={"symbol": "WIPRO"}).status_code, 409)
            self.assertEqual(self.client.post("/api/watchlist", json={"symbol": "SBIN"}).status_code, 409)
            missing = self.client.post("/api/watchlist", json={"symbol": "NOPE"})
            self.assertEqual(missing.status_code, 404)
            self.assertIn("not found", missing.json()["detail"])

            self.assertEqual(self.client.delete("/api/watchlist/WIPRO").status_code, 204)
            self.assertNotIn("WIPRO", watchlist())
            self.assertNotIn("WIPRO", self.account.buy_stocks_symbols)
            self.assertEqual(self.client.get("/api/stocks/WIPRO/history?days=30").status_code, 404)
            self.assertEqual(self.client.delete("/api/watchlist/WIPRO").status_code, 404)
            # Mock-mode edits are a demo: they must never overwrite the saved live watchlist.
            save.assert_not_called()
        self.assertEqual(len(self.account.buy_stocks_list), 7)

    def test_live_watchlist_changes_are_saved(self):
        with patch.object(self.main, "DATA_MODE", "live"), \
             patch.object(self.main, "save_watchlist") as save, \
             patch.object(self.account.manager, "broadcast", new_callable=AsyncMock) as broadcast:
            asyncio.run(self.account.watchlist_changed())
        save.assert_called_once_with(self.account.buy_stocks_symbols, self.account.watchlist_path)
        broadcast.assert_awaited_once()

    def test_watchlist_file_round_trip_and_fallback(self):
        import tempfile
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "watchlist.json"
            self.assertEqual(self.main.load_watchlist(path), self.main.DEFAULT_WATCHLIST)
            self.main.save_watchlist(["WIPRO", "LT"], path)
            self.assertEqual(self.main.load_watchlist(path), ["WIPRO", "LT"])
            self.main.save_watchlist([], path)
            self.assertEqual(self.main.load_watchlist(path), [])
            path.write_text("{not json")
            self.assertEqual(self.main.load_watchlist(path), self.main.DEFAULT_WATCHLIST)
            self.assertEqual(sorted(p.name for p in Path(directory).iterdir()), ["watchlist.json"])

    def test_repeatable_initialization(self):
        before = self.client.get("/api/stocks/INFY/history?days=90").json()
        self.account.initialize_stock_data()
        self.assertEqual(before, self.client.get("/api/stocks/INFY/history?days=90").json())
        self.assertEqual(len(self.account.buy_stocks_list), 7)

    def test_live_history_failure_does_not_generate_mock_prices(self):
        with patch.object(self.account, "kite") as kite, patch.object(self.main, "generate_mock_historical_data") as mock:
            kite.historical_data.side_effect = RuntimeError("Unavailable")
            with self.assertRaisesRegex(RuntimeError, "Unable to fetch live history"):
                self.account.fetch_historical_data_for_stocks(self.account.buy_stocks_list[:1], "BUY")
            mock.assert_not_called()

    def test_periodic_snapshot_never_overwrites_live_ticks(self):
        async def one_cycle(mode):
            with patch.object(self.main, "DATA_MODE", mode), \
                 patch.object(self.account.manager, "active_connections", [object()]), \
                 patch.object(self.account.manager, "broadcast", new_callable=AsyncMock) as broadcast, \
                 patch.object(self.main.asyncio, "sleep", side_effect=asyncio.CancelledError):
                with self.assertRaises(asyncio.CancelledError):
                    await self.main.broadcast_live_updates()
                if mode == "live":
                    broadcast.assert_not_called()
                else:
                    broadcast.assert_awaited_once()
        asyncio.run(one_cycle("live"))
        asyncio.run(one_cycle("mock"))

    def test_ticker_reconnect_closes_old_socket_without_stopping_reactor(self):
        from kiteconnect import KiteTicker
        from twisted.internet import reactor
        old = KiteTicker("test-key", "test-token")
        old.factory = MagicMock()
        old.ws = MagicMock()
        with patch.object(self.account, "kws", old), \
             patch.object(reactor, "callFromThread", side_effect=lambda fn: fn()), \
             patch.object(reactor, "stop") as stop:
            asyncio.run(self.account.stop_live_session())
            old.factory.stopTrying.assert_called_once()
            old.ws.sendClose.assert_called_once()
            stop.assert_not_called()
        replacement = MagicMock()
        with patch.object(self.account, "kws", replacement), \
             patch.object(reactor, "running", True), \
             patch.object(reactor, "callFromThread", side_effect=lambda fn: fn()):
            self.account.start_kite_ticker()
            replacement.connect.assert_called_once_with()
            self.assertEqual(replacement.on_ticks, self.account.on_ticks)

    def test_invalid_mode_fails_but_missing_live_token_allows_login(self):
        env = {**os.environ, "DATA_MODE": "invalid", "API_KEY_TAPAN": "", "API_SECRET_TAPAN": "", "ACCESS_TOKEN_TAPAN": ""}
        result = subprocess.run([sys.executable, "-c", "import main"], cwd=APP_DIR, env=env, capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("DATA_MODE must be", result.stderr)
        env["DATA_MODE"] = "live"
        result = subprocess.run([sys.executable, "-c", "import main; auth = main.DEFAULT_ACCOUNT.auth; assert not auth.connected; assert auth.status()['status'] == 'not_configured'"], cwd=APP_DIR, env=env, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)


class TwoPeopleTests(unittest.TestCase):
    """APP_USERS=tapan,mom: one login page, and each person sees only their own portfolio."""

    @classmethod
    def setUpClass(cls):
        import importlib.util
        cls.environment = patch.dict(os.environ, {
            "DATA_MODE": "mock", "APP_USERS": "tapan,mom", "APP_PASSWORD": "",
            "APP_PASSWORD_TAPAN": "tapan-pass", "APP_PASSWORD_MOM": "mom-pass", "APP_SESSION_SECRET": "test-secret",
            "ALLOW_LAN": "", "LAN_HOST": "", "TELEGRAM_BOT_TOKEN": "", "TELEGRAM_CHAT_ID": "",
        })
        cls.environment.start()
        cls.network = patch.object(socket.socket, "connect", side_effect=AssertionError("Unexpected network access"))
        cls.network.start()
        # A separate copy of main.py, so the one-person tests above keep their own app.
        spec = importlib.util.spec_from_file_location("main_two_people", APP_DIR / "main.py")
        cls.main = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.main)

    @classmethod
    def tearDownClass(cls):
        cls.network.stop()
        cls.environment.stop()

    def setUp(self):
        self.tapan_account, self.mom_account = self.main.accounts["tapan"], self.main.accounts["mom"]
        self.tapan, self.mom = TestClient(self.main.app), TestClient(self.main.app)
        self.tapan.__enter__()
        for client, name in ((self.tapan, "tapan"), (self.mom, "mom")):
            response = client.post("/api/app-auth/login", json={"username": name, "password": f"{name}-pass"})
            self.assertEqual(response.status_code, 204)

    def tearDown(self):
        self.tapan.__exit__(None, None, None)

    def watchlist(self, client):
        data = client.get("/api/stocks/signals").json()
        return {s["symbol"] for g in ("buy_signals", "sell_signals", "hold_signals") for s in data[g] if s["source"] == "watchlist"}

    def test_each_person_has_their_own_watchlist(self):
        self.assertEqual(list(self.main.accounts), ["tapan", "mom"])
        self.assertEqual(self.mom.get("/api/app-auth/session").json()["user"], "mom")
        self.assertEqual(self.watchlist(self.tapan), self.watchlist(self.mom))
        self.assertEqual(self.tapan.delete("/api/watchlist/TCS").status_code, 204)
        self.assertNotIn("TCS", self.watchlist(self.tapan))
        self.assertIn("TCS", self.watchlist(self.mom))
        self.assertEqual(self.mom.post("/api/watchlist", json={"symbol": "WIPRO"}).status_code, 201)
        self.assertIn("WIPRO", self.watchlist(self.mom))
        self.assertNotIn("WIPRO", self.watchlist(self.tapan))
        self.assertEqual(self.tapan.get("/api/stocks/WIPRO/history").status_code, 404)
        # Put things back for the other tests.
        self.assertEqual(self.tapan.post("/api/watchlist", json={"symbol": "TCS"}).status_code, 201)
        self.assertEqual(self.mom.delete("/api/watchlist/WIPRO").status_code, 204)
        # Logged out, nobody gets anyone's data.
        stranger = TestClient(self.main.app)
        self.assertEqual(stranger.get("/api/stocks/signals").status_code, 401)

    def test_live_updates_go_to_the_right_person(self):
        with self.tapan.websocket_connect("/ws/live", headers={"origin": self.main.FRONTEND_URL}) as tapan_ws, \
                self.mom.websocket_connect("/ws/live", headers={"origin": self.main.FRONTEND_URL}) as mom_ws:
            self.assertEqual(tapan_ws.receive_json()["type"], "initial_data")
            self.assertEqual(mom_ws.receive_json()["type"], "initial_data")
            self.assertEqual(len(self.tapan_account.manager.active_connections), 1)
            self.assertEqual(len(self.mom_account.manager.active_connections), 1)
            # Mom's watchlist change is pushed to Mom's dashboard only.
            self.assertEqual(self.mom.post("/api/watchlist", json={"symbol": "WIPRO"}).status_code, 201)
            pushed = mom_ws.receive_json()
            self.assertIn("WIPRO", {s["symbol"] for g in ("buy_signals", "sell_signals", "hold_signals") for s in pushed["data"][g]})
            self.assertEqual(self.mom.delete("/api/watchlist/WIPRO").status_code, 204)
            mom_ws.receive_json()
            # Tapan's socket got nothing from Mom's changes: the next message is one sent to him.
            asyncio.run(self.tapan_account.manager.broadcast(json.dumps({"type": "marker"})))
            self.assertEqual(tapan_ws.receive_json(), {"type": "marker"})

    def test_kite_login_uses_the_logged_in_persons_app(self):
        from fastapi.responses import JSONResponse
        with patch.object(self.mom_account.auth, "status", return_value={"who": "mom"}), \
                patch.object(self.mom_account.auth, "callback", AsyncMock(return_value=JSONResponse({"done": "mom"}))) as callback:
            self.assertEqual(self.mom.get("/api/auth/kite/status").json(), {"who": "mom"})
            self.assertNotEqual(self.tapan.get("/api/auth/kite/status").json(), {"who": "mom"})
            self.assertEqual(self.mom.get("/api/auth/kite/callback?state=x").json(), {"done": "mom"})
            callback.assert_awaited_once()
            self.tapan.get("/api/auth/kite/callback?state=x", follow_redirects=False)
            callback.assert_awaited_once()

    def test_alerts_name_whose_portfolio_it_is(self):
        from types import SimpleNamespace
        from telegram_alerts import SignalWatch

        def signals(signal):
            stock = SimpleNamespace(symbol="TCS", source="watchlist", signal=signal, reason="Bounce", close=3480.25)
            return SimpleNamespace(buy_signals=[], sell_signals=[], hold_signals=[stock])

        bot = MagicMock(enabled=True)
        with patch.object(self.mom_account, "telegram", bot), patch.object(self.mom_account, "signal_watch", SignalWatch()):
            asyncio.run(self.mom_account.send_signal_alerts(signals("HOLD")))
            asyncio.run(self.mom_account.send_signal_alerts(signals("BUY")))
        bot.send_alerts.assert_called_once()
        self.assertEqual(bot.send_alerts.call_args.args[2], "Mom")

    def test_first_persons_old_files_move_into_their_folder(self):
        import tempfile
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "watchlist.json").write_text('["WIPRO"]')
            (root / ".kite-session.json").write_text("{}")
            with patch.object(self.main, "DATA_MODE", "live"), patch.object(self.main, "DATA_DIR", root / "data"), \
                    patch.object(self.main, "LEGACY_WATCHLIST_FILE", root / "watchlist.json"), \
                    patch.object(self.main, "LEGACY_SESSION_FILE", root / ".kite-session.json"):
                self.assertEqual(self.main.account_files("tapan"),
                                 (root / "data/tapan/watchlist.json", root / "data/tapan/.kite-session.json"))
                self.assertEqual(self.main.account_files("mom"),
                                 (root / "data/mom/watchlist.json", root / "data/mom/.kite-session.json"))
            self.assertEqual(self.main.load_watchlist(root / "data/tapan/watchlist.json"), ["WIPRO"])
            self.assertTrue((root / "data/tapan/.kite-session.json").exists())
            self.assertFalse((root / "watchlist.json").exists())
            self.assertEqual(list((root / "data/mom").iterdir()), [])
            self.assertEqual(oct((root / "data/mom").stat().st_mode & 0o777), "0o700")

    def test_everyone_needs_a_password(self):
        env = {**os.environ, "DATA_MODE": "mock", "APP_USERS": "tapan,mom", "APP_PASSWORD_MOM": ""}
        result = subprocess.run([sys.executable, "-c", "import main"], cwd=APP_DIR, env=env, capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("APP_PASSWORD_<NAME>", result.stderr)


if __name__ == "__main__":
    unittest.main()
