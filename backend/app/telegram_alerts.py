"""Signal alerts on your phone through a Telegram bot.

Setup (once):
  1. In Telegram, message @BotFather, send /newbot and copy the token it gives you.
  2. Put it in backend/app/.env as TELEGRAM_BOT_TOKEN=...
  3. Open your new bot in Telegram and send it any message (e.g. "hi").
  4. Run:  python backend/app/telegram_alerts.py
     It prints your chat id. Put it in .env as TELEGRAM_CHAT_ID=...
  5. Run it again: it sends a test message. Restart the backend.
"""
import json
import os
from pathlib import Path
import urllib.error
import urllib.request

API_URL = "https://api.telegram.org"
# Telegram allows 4096 characters per message; this many alerts fit comfortably.
ALERTS_PER_MESSAGE = 10

# How each section words a signal: the same labels the dashboard shows.
LABELS = {
    "holding": {"SELL": "SELL", "BUY": "Add more", "HOLD": "HOLD"},
    # You can't sell a stock you don't own, so SELL on the watchlist just means "not yet".
    "watchlist": {"BUY": "BUY", "SELL": "Wait", "HOLD": "Wait"},
}
# Labels worth an alert: time to sell or buy. HOLD and Wait mean "nothing to do".
ALERT_LABELS = {"SELL", "Add more", "BUY"}
SECTION_NAMES = {"holding": "Holding", "watchlist": "Watchlist stock"}


class SignalWatch:
    """Remembers each stock's label and reports the ones that turned into something to act on.

    The first check only records the starting point. Stocks seen for the first time (a new
    holding or watchlist entry) and changes back to HOLD/Wait don't alert.
    """

    def __init__(self):
        self.seen = None

    def check(self, stocks):
        current = {stock.symbol: LABELS[stock.source][stock.signal] for stock in stocks}
        before, self.seen = self.seen, current
        if before is None:
            return []
        return [
            {
                "symbol": stock.symbol,
                "label": current[stock.symbol],
                "section": SECTION_NAMES[stock.source],
                "reason": stock.reason,
                "price": float(stock.close),
            }
            for stock in stocks
            if before.get(stock.symbol) not in (None, current[stock.symbol])
            and current[stock.symbol] in ALERT_LABELS
        ]


def format_message(alerts, dashboard_url="", account=""):
    """Plain text, so symbols and reasons never need escaping. `account` names whose portfolio it is."""
    lines = [f"🔔 Stock signal alert · {account}" if account else "🔔 Stock signal alert"]
    for alert in alerts:
        icon = "🔴" if alert["label"] == "SELL" else "🟢"
        lines += [
            "",
            f"{icon} {alert['symbol']}: {alert['section']} is now {alert['label']}",
            f"₹{alert['price']:,.2f}",
            alert["reason"],
        ]
        if dashboard_url:
            lines.append(f"{dashboard_url.rstrip('/')}/stock/{alert['symbol']}")
    return "\n".join(lines)


class TelegramBot:
    def __init__(self, token, chat_id, urlopen=urllib.request.urlopen):
        self.token = (token or "").strip()
        self.chat_id = (chat_id or "").strip()
        self.urlopen = urlopen

    @property
    def enabled(self):
        return bool(self.token and self.chat_id)

    def call(self, method, payload=None):
        """Call the Bot API. Errors never include the URL, which holds the token."""
        request = urllib.request.Request(
            f"{API_URL}/bot{self.token}/{method}",
            data=json.dumps(payload or {}).encode(),
            headers={"Content-Type": "application/json"},
        )
        try:
            with self.urlopen(request, timeout=10) as response:
                return json.load(response)
        except urllib.error.HTTPError as exc:
            try:
                description = json.load(exc).get("description", "")
            except Exception:
                description = ""
            raise RuntimeError(f"Telegram refused {method} (HTTP {exc.code}) {description}".strip()) from None
        except Exception as exc:
            raise RuntimeError(f"Telegram {method} failed: {type(exc).__name__}") from None

    def send(self, text):
        self.call("sendMessage", {
            "chat_id": self.chat_id,
            "text": text,
            "link_preview_options": {"is_disabled": True},
        })

    def send_alerts(self, alerts, dashboard_url="", account=""):
        """One message per batch of alerts. Returns True if every message went out."""
        delivered = True
        for start in range(0, len(alerts), ALERTS_PER_MESSAGE):
            try:
                self.send(format_message(alerts[start:start + ALERTS_PER_MESSAGE], dashboard_url, account))
            except RuntimeError as exc:
                print(f"Telegram alert not sent: {exc}")
                delivered = False
        return delivered

    def chats(self):
        """Chats that have messaged the bot recently: {chat id: name}."""
        found = {}
        for update in self.call("getUpdates").get("result", []):
            chat = (update.get("message") or update.get("my_chat_member") or {}).get("chat")
            if chat:
                found[str(chat["id"])] = chat.get("first_name") or chat.get("title") or chat.get("username") or ""
        return found


def setup():
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parent / ".env")
    bot = TelegramBot(os.getenv("TELEGRAM_BOT_TOKEN"), os.getenv("TELEGRAM_CHAT_ID"))
    if not bot.token:
        print(__doc__)
        return 1
    if not bot.chat_id:
        chats = bot.chats()
        if not chats:
            print("No messages found. Open your bot in Telegram, send it any message, then run this again.")
            return 1
        for chat_id, name in chats.items():
            print(f"Found chat with {name or 'you'}. Add this to backend/app/.env:\n  TELEGRAM_CHAT_ID={chat_id}")
        print("Then run this again to send a test message.")
        return 0
    bot.send("✅ Stock Screener alerts are set up. You'll get a message here when a holding "
             "turns SELL or Add more, or a watchlist stock turns BUY.")
    print("Test message sent. Restart the backend to turn alerts on.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(setup())
    except RuntimeError as exc:
        raise SystemExit(f"{exc}. Check TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID in backend/app/.env.")
