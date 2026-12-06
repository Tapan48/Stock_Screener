"""Telegram alerts: which signal changes alert, the message, and the Bot API calls (no network)."""
import io
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
import urllib.error

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
from telegram_alerts import SignalWatch, TelegramBot, format_message  # noqa: E402


def stock(symbol, source, signal, reason="why", close=100.0):
    return SimpleNamespace(symbol=symbol, source=source, signal=signal, reason=reason, close=close)


class FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


class SignalWatchTests(unittest.TestCase):
    def test_only_changes_into_sell_add_more_or_buy_alert(self):
        watch = SignalWatch()
        start = [stock("SBIN", "holding", "HOLD"), stock("HDFCBANK", "holding", "HOLD"),
                 stock("TCS", "watchlist", "HOLD"), stock("ITC", "watchlist", "HOLD"),
                 stock("INFY", "watchlist", "BUY")]
        # The first check is the starting point, even with a BUY already showing.
        self.assertEqual(watch.check(start), [])
        alerts = watch.check([
            stock("SBIN", "holding", "SELL", "Breakdown", 702.9),
            stock("HDFCBANK", "holding", "BUY"),
            stock("TCS", "watchlist", "BUY"),
            stock("ITC", "watchlist", "SELL"),   # still "Wait" on the watchlist
            stock("INFY", "watchlist", "HOLD"),  # back to Wait: nothing to do
            stock("WIPRO", "watchlist", "BUY"),  # newly added: no alert
        ])
        self.assertEqual([(a["symbol"], a["label"]) for a in alerts],
                         [("SBIN", "SELL"), ("HDFCBANK", "Add more"), ("TCS", "BUY")])
        self.assertEqual(alerts[0], {"symbol": "SBIN", "label": "SELL", "section": "Holding",
                                     "reason": "Breakdown", "price": 702.9})
        self.assertEqual(alerts[2]["section"], "Watchlist stock")
        # Nothing changed since, so nothing repeats.
        self.assertEqual(watch.check([stock("SBIN", "holding", "SELL"), stock("TCS", "watchlist", "BUY")]), [])

    def test_message_text(self):
        text = format_message([
            {"symbol": "SBIN", "label": "SELL", "section": "Holding", "reason": "Breakdown: price below band", "price": 1702.9},
            {"symbol": "TCS", "label": "BUY", "section": "Watchlist stock", "reason": "Bounce", "price": 3480.25},
        ], "http://192.168.0.8:3000/")
        self.assertEqual(text, "\n".join([
            "🔔 Stock signal alert", "",
            "🔴 SBIN: Holding is now SELL", "₹1,702.90", "Breakdown: price below band",
            "http://192.168.0.8:3000/stock/SBIN", "",
            "🟢 TCS: Watchlist stock is now BUY", "₹3,480.25", "Bounce",
            "http://192.168.0.8:3000/stock/TCS",
        ]))
        self.assertNotIn("http", format_message([{"symbol": "TCS", "label": "BUY", "section": "s", "reason": "r", "price": 1}]))


class TelegramBotTests(unittest.TestCase):
    def test_off_without_token_or_chat(self):
        self.assertFalse(TelegramBot("", "1").enabled)
        self.assertFalse(TelegramBot("token", None).enabled)
        self.assertTrue(TelegramBot(" token ", " 42 ").enabled)

    def test_send_posts_plain_text_to_the_chat(self):
        requests = []

        def urlopen(request, timeout):
            requests.append((request, timeout))
            return FakeResponse(b'{"ok": true}')

        TelegramBot("123:abc", "42", urlopen).send("hello")
        request, timeout = requests[0]
        self.assertEqual(request.full_url, "https://api.telegram.org/bot123:abc/sendMessage")
        self.assertEqual(json.loads(request.data), {"chat_id": "42", "text": "hello", "link_preview_options": {"is_disabled": True}})
        self.assertEqual(timeout, 10)

    def test_errors_never_show_the_token(self):
        def refused(request, timeout):
            raise urllib.error.HTTPError(request.full_url, 400, "Bad Request", {},
                                         io.BytesIO(b'{"ok": false, "description": "Bad Request: chat not found"}'))

        def offline(request, timeout):
            raise urllib.error.URLError(f"cannot reach {request.full_url}")

        with self.assertRaises(RuntimeError) as caught:
            TelegramBot("123:secret", "42", refused).send("hi")
        self.assertEqual(str(caught.exception), "Telegram refused sendMessage (HTTP 400) Bad Request: chat not found")
        with self.assertRaises(RuntimeError) as caught:
            TelegramBot("123:secret", "42", offline).send("hi")
        self.assertNotIn("secret", str(caught.exception))
        self.assertIsNone(caught.exception.__cause__)

    def test_many_alerts_split_and_failures_are_reported(self):
        sent = []

        def urlopen(request, timeout):
            sent.append(json.loads(request.data)["text"])
            return FakeResponse(b'{"ok": true}')

        alerts = [{"symbol": f"S{i}", "label": "BUY", "section": "Watchlist stock", "reason": "r", "price": 1.0} for i in range(12)]
        self.assertTrue(TelegramBot("t", "42", urlopen).send_alerts(alerts))
        self.assertEqual([text.count("is now BUY") for text in sent], [10, 2])

        def offline(request, timeout):
            raise OSError("down")

        self.assertFalse(TelegramBot("t", "42", offline).send_alerts(alerts[:1]))

    def test_chats_lists_who_messaged_the_bot(self):
        body = {"ok": True, "result": [{"message": {"chat": {"id": 42, "first_name": "Sam"}}}, {"edited_message": {}}]}
        bot = TelegramBot("t", "", lambda request, timeout: FakeResponse(json.dumps(body).encode()))
        self.assertEqual(bot.chats(), {"42": "Sam"})


if __name__ == "__main__":
    unittest.main()
