from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import JSONResponse
from urllib.parse import urlsplit
import uvicorn
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import os
import re
from dotenv import load_dotenv
from kiteconnect import KiteTicker
from kiteconnect.exceptions import TokenException
from kite_auth import KiteSession, auth_router, now_ist
from app_auth import AppAuth, AppAuthGate
from telegram_alerts import SignalWatch, TelegramBot
from typing import List, Optional, Literal
import asyncio
from pydantic import BaseModel
import json
import time
from contextlib import asynccontextmanager, suppress
from pathlib import Path
import hashlib
import socket
import tempfile

# Load environment variables
APP_DIR = Path(__file__).resolve().parent
load_dotenv(APP_DIR / ".env")
DATA_MODE = os.getenv("DATA_MODE", "mock").strip().lower()
if DATA_MODE not in {"mock", "live"}:
    raise RuntimeError("DATA_MODE must be mock or live")

# --- PEOPLE ---
# One person by default (Tapan: APP_PASSWORD, API_KEY_TAPAN, API_SECRET_TAPAN, TELEGRAM_CHAT_ID).
# For several, set APP_USERS=tapan,mom and per person APP_PASSWORD_<NAME>, API_KEY_<NAME>,
# API_SECRET_<NAME> and optionally TELEGRAM_CHAT_ID_<NAME>. Each person logs in with their name
# and sees only their own holdings, watchlist and alerts.
APP_USERS = list(dict.fromkeys(name.strip().lower() for name in os.getenv("APP_USERS", "").split(",") if name.strip()))
for _name in APP_USERS:
    if not re.fullmatch(r"[a-z0-9_]{1,32}", _name):
        raise RuntimeError(f"APP_USERS: {_name!r} is not a valid name (use lowercase letters, digits or _)")
MULTI_USER = bool(APP_USERS)
USERS = APP_USERS or ["tapan"]


def user_setting(key, name, first_user_fallback=None):
    """<KEY>_<NAME> from the environment; the first person may fall back to an older single-user key."""
    value = os.getenv(f"{key}_{name.upper()}")
    if not value and first_user_fallback and name == USERS[0]:
        value = os.getenv(first_user_fallback)
    return value


FRONTEND_URL = os.getenv("FRONTEND_URL", "http://localhost:3000")
KITE_REDIRECT_URL = os.getenv("KITE_REDIRECT_URL", "http://localhost:8000/api/auth/kite/callback")
# Single-person file locations, also the source for moving them into the first person's folder.
LEGACY_WATCHLIST_FILE = Path(os.getenv("WATCHLIST_FILE", str(APP_DIR / "watchlist.json")))
LEGACY_SESSION_FILE = Path(os.getenv("KITE_SESSION_FILE", str(APP_DIR / ".kite-session.json")))
# With APP_USERS, each person's files live in DATA_DIR/<name>/.
DATA_DIR = Path(os.getenv("DATA_DIR", str(APP_DIR / "accounts")))

# --- STOCK SELECTION ---
# Starting watchlist (NSE symbols checked for BUY signals). Edit it from the dashboard:
# live-mode changes are saved to the person's watchlist file; mock-mode changes stay in memory.
DEFAULT_WATCHLIST = [
    "RELIANCE",
    "TCS",
    "HDFCBANK",
    "INFY",
    "ICICIBANK",
    "HINDUNILVR",
    "ITC",
    "SBIN",
    "BHARTIARTL",
    "AXISBANK",
]


def load_watchlist(path):
    """Saved watchlist, or the default one if nothing usable is saved."""
    try:
        symbols = json.loads(Path(path).read_text())
        if not isinstance(symbols, list) or not all(isinstance(s, str) and s.strip() for s in symbols):
            raise ValueError("watchlist must be a list of symbols")
        return list(dict.fromkeys(s.strip().upper() for s in symbols))
    except FileNotFoundError:
        return list(DEFAULT_WATCHLIST)
    except (OSError, ValueError) as exc:
        print(f"Ignoring unreadable watchlist file {path}: {exc}")
        return list(DEFAULT_WATCHLIST)


def save_watchlist(symbols, path):
    """Write atomically so a crash never leaves a half-written watchlist."""
    path = Path(path)
    fd, temporary = tempfile.mkstemp(prefix=".watchlist-", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as file:
            json.dump(symbols, file, indent=2)
            file.write("\n")
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def account_files(name):
    """(watchlist file, Kite session file) for one person.

    One person keeps the old locations. With APP_USERS each person gets DATA_DIR/<name>/, and the
    first person's existing files are moved there once, so nobody loses a watchlist or a login.
    """
    if not MULTI_USER:
        return LEGACY_WATCHLIST_FILE, LEGACY_SESSION_FILE
    folder = DATA_DIR / name
    watchlist, session = folder / "watchlist.json", folder / ".kite-session.json"
    if DATA_MODE == "live":
        folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        if name == USERS[0]:
            for old, new in ((LEGACY_WATCHLIST_FILE, watchlist), (LEGACY_SESSION_FILE, session)):
                if old.exists() and not new.exists():
                    os.replace(old, new)
                    print(f"Moved {old.name} into {folder}")
    return watchlist, session


# Live instruments load after authentication, so login works without a CSV/token.
DEMO_INSTRUMENTS = pd.read_json(APP_DIR / "demo_instruments.json") if DATA_MODE == "mock" else None
NO_INSTRUMENTS = pd.DataFrame(columns=["tradingsymbol", "instrument_token", "name"])


# --- INDICATOR FUNCTIONS ---
def calculate_rsi(prices, period=14):
    """Optimized RSI calculation using vectorized operations"""
    delta = prices.diff()
    gains = delta.where(delta > 0, 0)
    losses = -delta.where(delta < 0, 0)
    avg_gains = gains.ewm(span=period, adjust=False).mean()
    avg_losses = losses.ewm(span=period, adjust=False).mean()
    rs = avg_gains / avg_losses
    rsi = 100 - (100 / (1 + rs))
    return rsi

def calculate_sma(prices, period=44):
    return prices.rolling(window=period).mean()

def calculate_bollinger_bands(prices, period=20, std_dev=2):
    sma = prices.rolling(window=period).mean()
    std = prices.rolling(window=period).std()
    upper_band = sma + (std * std_dev)
    lower_band = sma - (std * std_dev)
    return upper_band, sma, lower_band

SIGNAL_REFRESH_SECONDS = float(os.getenv("SIGNAL_REFRESH_SECONDS", "60"))

# Sample positions; each average is the symbol's starting mock price, so demo P&L is repeatable.
MOCK_POSITIONS = {"SBIN": (20, 500.0), "RELIANCE": (5, 1000.0), "HDFCBANK": (10, 500.0)}


def position(holding):
    """Shares owned (T1 shares are bought but not yet settled; Kite counts them) and average cost."""
    return {
        "quantity": int(holding.get("quantity") or 0) + int(holding.get("t1_quantity") or 0),
        "average_price": float(holding.get("average_price") or 0),
    }


def add_indicators(history):
    history["rsi"] = calculate_rsi(history["close"])
    history["ma_44"] = calculate_sma(history["close"])
    history["bb_upper"], history["bb_middle"], history["bb_lower"] = calculate_bollinger_bands(history["close"])
    history["change"] = history["close"].diff()
    history["change_percent"] = history["close"].pct_change() * 100
    return history


def with_live_candle(history, quote, today):
    """Daily history with today's candle set to the live price (updated if present, appended if not)."""
    history = history.copy()
    last_date = history.iloc[-1]["date"]
    price = quote["price"]
    candle = {
        "close": price,
        "open": quote["open"] or price,
        "high": max(quote["high"] or price, price),
        "low": min(quote["low"] or price, price),
        "volume": quote["volume"],
    }
    if pd.Timestamp(last_date).date() == today:
        index = history.index[-1]
        for column, value in candle.items():
            if column in history.columns:
                history.at[index, column] = value
    else:
        if isinstance(last_date, str):
            date = today.isoformat()
        else:
            date = pd.Timestamp(today)
            if pd.Timestamp(last_date).tzinfo:
                date = date.tz_localize(pd.Timestamp(last_date).tzinfo)
        history = pd.concat([history, pd.DataFrame([{"date": date, **candle}])], ignore_index=True)
    return add_indicators(history)


def generate_mock_historical_data(symbol):
    """Repeatable sample candles with sufficient indicator warmup for 90-day history."""
    # Fixed scenarios exercise every filter without changing the trading rules.
    scenario = {"INFY": "demo-142", "SBIN": "demo-32"}.get(symbol, symbol)
    seed = int.from_bytes(hashlib.sha256(scenario.encode()).digest()[:4], "big")
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(end=pd.Timestamp.now().normalize(), periods=160)
    price = 1000 if symbol in ["RELIANCE", "TCS"] else 500
    data = []
    for date in dates:
        open_price = price
        price *= 1 + rng.normal(0, 0.02)
        data.append({
            "date": date.strftime("%Y-%m-%d"),
            "open": round(open_price, 2),
            "high": round(max(open_price, price) * (1 + abs(rng.normal(0, 0.01))), 2),
            "low": round(min(open_price, price) * (1 - abs(rng.normal(0, 0.01))), 2),
            "close": round(price, 2),
            "volume": int(rng.uniform(1000000, 5000000)),
        })
    return data

# --- INDICATOR DIRECTION DETECTION ---
def detect_trend_direction(values, lookback=5, threshold=0.001):
    if len(values) < lookback:
        return "INSUFFICIENT_DATA"

    recent_values = values.tail(lookback)
    x = np.arange(len(recent_values))
    y = recent_values.values
    slope = np.polyfit(x, y, 1)[0]
    mean_value = np.mean(y)
    relative_slope = slope / mean_value if mean_value != 0 else 0

    if abs(relative_slope) < threshold:
        return "CONSTANT"
    elif relative_slope > threshold:
        return "ASCENDING"
    else:
        return "DESCENDING"

def get_indicator_directions(df, lookback=5):
    directions = {}
    indicators = ['rsi', 'ma_44', 'bb_upper', 'bb_middle', 'bb_lower']

    for indicator in indicators:
        if indicator in df.columns:
            directions[f"{indicator}_direction"] = detect_trend_direction(
                df[indicator], lookback=lookback
            )

    return directions

# --- ENHANCED TRADING LOGIC WITH DIRECTION ---
def evaluate_signal(latest, df):
    """BUY/SELL/HOLD plus the plain-English reason: which rule matched, with the numbers behind it."""
    rsi = latest["rsi"]
    close = latest["close"]
    ma_44 = latest["ma_44"]
    bb_upper = latest["bb_upper"]
    bb_lower = latest["bb_lower"]

    directions = get_indicator_directions(df)
    rsi_dir = directions.get("rsi_direction")
    ma_dir = directions.get("ma_44_direction")
    bb_position = (close - bb_lower) / (bb_upper - bb_lower) if (bb_upper - bb_lower) > 0 else 0.5
    r = f"RSI {rsi:.0f}"
    ma = f"MA44 ₹{ma_44:,.2f}"

    # Rules are checked in order; BUY wins over SELL, as before.
    buy_rules = [
        (rsi < 30 and close > ma_44 and rsi_dir == "ASCENDING",
         f"Oversold bounce: {r} and rising, price above {ma}"),
        (rsi < 35 and close <= bb_lower * 1.02 and close > ma_44 * 0.95 and rsi_dir == "ASCENDING"
         and ma_dir in ["ASCENDING", "CONSTANT"],
         f"Bounce off lower Bollinger band (₹{bb_lower:,.2f}): {r} and rising, MA44 not falling"),
        (30 < rsi < 45 and close > ma_44 and bb_position < 0.4 and rsi_dir == "ASCENDING" and ma_dir == "ASCENDING",
         f"Pullback in uptrend: {r} and rising, price above a rising {ma}, low in its Bollinger range"),
        (50 < rsi < 70 and close > bb_upper and close > ma_44 * 1.02 and rsi_dir == "ASCENDING",
         f"Breakout: price above upper Bollinger band (₹{bb_upper:,.2f}), {r} and rising"),
    ]
    sell_rules = [
        (rsi > 70 and close < ma_44 and rsi_dir == "DESCENDING",
         f"Overbought and weakening: {r} and falling, price below {ma}"),
        (rsi > 65 and close >= bb_upper * 0.98 and close < ma_44 * 1.05 and rsi_dir == "DESCENDING"
         and ma_dir in ["DESCENDING", "CONSTANT"],
         f"Stalling at upper Bollinger band (₹{bb_upper:,.2f}): {r} and falling, MA44 not rising"),
        (55 < rsi < 70 and close < ma_44 and bb_position > 0.6 and rsi_dir == "DESCENDING" and ma_dir == "DESCENDING",
         f"Rally fading in downtrend: {r} and falling, price below a falling {ma}"),
        (30 < rsi < 50 and close < bb_lower and close < ma_44 * 0.98 and rsi_dir == "DESCENDING",
         f"Breakdown: price below lower Bollinger band (₹{bb_lower:,.2f}), {r} and falling"),
    ]
    for matched, reason in buy_rules:
        if matched:
            return "BUY", reason
    for matched, reason in sell_rules:
        if matched:
            return "SELL", reason
    trend = {"ASCENDING": "rising", "DESCENDING": "falling"}.get(rsi_dir, "flat")
    side = "above" if close >= ma_44 else "below"
    return "HOLD", f"No buy or sell setup: {r} and {trend}, price {side} {ma}"


# --- PYDANTIC MODELS ---
class StockIndicator(BaseModel):
    rsi: float
    rsi_direction: str
    ma_44: float
    ma_44_direction: str
    bb_upper: float
    bb_upper_direction: str
    bb_lower: float
    bb_lower_direction: str

class StockSignal(BaseModel):
    symbol: str
    name: str
    close: float
    change: Optional[float] = None
    change_percent: Optional[float] = None
    volume: Optional[int] = None
    signal: Literal["BUY", "SELL", "HOLD"]
    reason: str
    source: Literal["holding", "watchlist"]
    indicators: StockIndicator
    timestamp: Optional[str] = None
    # Holdings only.
    quantity: Optional[int] = None
    average_price: Optional[float] = None
    previous_close: Optional[float] = None

class StockSignalsResponse(BaseModel):
    data_mode: Literal["mock", "live"] = DATA_MODE
    buy_signals: List[StockSignal]
    sell_signals: List[StockSignal]
    hold_signals: List[StockSignal]

class SystemStatus(BaseModel):
    data_mode: Literal["mock", "live"] = DATA_MODE
    zerodha_connected: bool
    websocket_active: bool
    stocks_monitored: int
    holdings: int
    watchlist: int

class LiveStockUpdate(BaseModel):
    symbol: str
    price: float
    change: float
    change_percent: float
    volume: int
    signal: str
    reason: Optional[str] = None
    timestamp: str

class WatchlistAdd(BaseModel):
    symbol: str


def stock_indicator(latest, directions):
    return StockIndicator(
        rsi=latest["rsi"],
        rsi_direction=directions.get("rsi_direction", "CONSTANT"),
        ma_44=latest["ma_44"],
        ma_44_direction=directions.get("ma_44_direction", "CONSTANT"),
        bb_upper=latest["bb_upper"],
        bb_upper_direction=directions.get("bb_upper_direction", "CONSTANT"),
        bb_lower=latest["bb_lower"],
        bb_lower_direction=directions.get("bb_lower_direction", "CONSTANT"),
    )


# --- WEBSOCKET CONNECTION MANAGER ---
class ConnectionManager:
    def __init__(self):
        self.active_connections: List[WebSocket] = []

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.append(websocket)

    def disconnect(self, websocket: WebSocket):
        if websocket in self.active_connections:
            self.active_connections.remove(websocket)

    async def broadcast(self, message: str):
        for connection in self.active_connections.copy():
            try:
                await connection.send_text(message)
            except Exception:
                # Remove disconnected websockets
                if connection in self.active_connections:
                    self.active_connections.remove(connection)


# Every person's KiteTicker runs on one shared Twisted reactor. Only the first start may launch
# it; later ones are queued onto it (callFromThread also works before it is fully running).
_reactor_started = False


def run_ticker(ticker):
    global _reactor_started
    from twisted.internet import reactor
    if _reactor_started or reactor.running:
        reactor.callFromThread(ticker.connect)
    else:
        _reactor_started = True
        ticker.connect(threaded=True)


# --- ONE PERSON'S PORTFOLIO ---
class Account:
    """One person's Kite login, holdings, watchlist, live prices, alerts and dashboard connections."""

    def __init__(self, name, *, api_key, api_secret, legacy_token=None, telegram_chat_id=None):
        self.name = name
        self.label = name.capitalize()
        self.watchlist_path, session_path = account_files(name)
        self.auth = KiteSession(
            mode=DATA_MODE,
            api_key=api_key,
            api_secret=api_secret,
            legacy_token=legacy_token,
            path=session_path,
            frontend_url=FRONTEND_URL,
            callback_url=KITE_REDIRECT_URL,
        )
        self.auth.activate = self.activate_live_session
        self.auth.deactivate = self.stop_live_session
        self.auth.notify = self.notify_auth_status
        self.kite = None
        self.kws = None
        self.buy_stocks_symbols = load_watchlist(self.watchlist_path) if DATA_MODE == "live" else list(DEFAULT_WATCHLIST)
        self.df = DEMO_INSTRUMENTS if DATA_MODE == "mock" else NO_INSTRUMENTS
        self.buy_stocks_list = self.df[self.df["tradingsymbol"].isin(self.buy_stocks_symbols)][["tradingsymbol", "instrument_token", "name"]].to_dict("records")
        # Holdings come from kite.holdings() once Kite is connected.
        self.sell_stocks_list = []
        self.historical_data = {}
        self.indicators = {}
        # Latest traded price per instrument token, from live ticks: {"price", "volume", "open", "high", "low"}.
        self.live_prices = {}
        self.manager = ConnectionManager()
        self.signal_watch = SignalWatch()
        self.telegram = TelegramBot(os.getenv("TELEGRAM_BOT_TOKEN"), telegram_chat_id)
        self.watchlist_lock = asyncio.Lock()

    # --- loading ---
    def position_fields(self, stock, token):
        """Position data for a holding's signal; previous_close drives today's P&L."""
        history = self.historical_data[token]
        return {
            "quantity": stock.get("quantity"),
            "average_price": stock.get("average_price"),
            "previous_close": float(history.iloc[-2]["close"]) if len(history) > 1 else None,
        }

    def load_sell_stocks_from_holdings(self):
        """Load sell stocks from kite.holdings()"""
        try:
            if self.kite:
                holdings = self.kite.holdings()
                holdings_stocks = []

                # Handle different possible structures of holdings data
                if isinstance(holdings, dict):
                    holdings_list = holdings.get('net', [])
                elif isinstance(holdings, list):
                    holdings_list = holdings
                else:
                    print(f"Unexpected holdings structure: {type(holdings)}")
                    holdings_list = []

                print(f"[{self.name}] Total holdings found: {len(holdings_list)}")

                # Get all instruments from both NSE and BSE
                try:
                    nse_instruments = self.kite.instruments("NSE")
                    bse_instruments = self.kite.instruments("BSE")
                    all_instruments = nse_instruments + bse_instruments
                except TokenException:
                    raise
                except Exception:
                    print("Could not load exchange instruments")
                    all_instruments = []

                for holding in holdings_list:
                    if isinstance(holding, dict):
                        symbol = holding.get('tradingsymbol')
                        name = holding.get('name', symbol)
                        exchange = holding.get('exchange', 'NSE')  # Default to NSE

                        if symbol:
                            # First try to find the stock in instrument tokens CSV
                            stock_info = self.df[self.df["tradingsymbol"] == symbol]

                            if not stock_info.empty:
                                stock_data = stock_info.iloc[0]
                                holdings_stocks.append({
                                    "tradingsymbol": symbol,
                                    # pandas gives numpy ints, which Kite's subscribe message can't encode.
                                    "instrument_token": int(stock_data["instrument_token"]),
                                    "name": stock_data["name"],
                                    **position(holding),
                                })
                            else:
                                # Stock not in CSV, find it in Kite instruments
                                found_instrument = next(
                                    (i for i in all_instruments if i.get('tradingsymbol') == symbol and i.get('exchange') == exchange),
                                    None,
                                )
                                if found_instrument:
                                    holdings_stocks.append({
                                        "tradingsymbol": symbol,
                                        "instrument_token": int(found_instrument.get('instrument_token')),
                                        "name": name,
                                        **position(holding),
                                    })
                                else:
                                    print(f"❌ Could not find instrument for {symbol} ({exchange})")

                self.sell_stocks_list = holdings_stocks
                print(f"[{self.name}] Loaded {len(self.sell_stocks_list)} stocks from holdings for SELL signals")
            else:
                self.sell_stocks_list = [
                    {**stock, "quantity": MOCK_POSITIONS[stock["tradingsymbol"]][0], "average_price": MOCK_POSITIONS[stock["tradingsymbol"]][1]}
                    for stock in self.df[self.df["tradingsymbol"].isin(MOCK_POSITIONS)].to_dict("records")
                ]
        except TokenException:
            raise
        except Exception as exc:
            raise RuntimeError("Unable to load Kite holdings. Check your access token, or use DATA_MODE=mock.") from exc

    def fetch_historical_data_for_stocks(self, stocks_list, signal_type):
        """Load data once on startup; live failures never become unlabeled sample prices."""
        for i, stock in enumerate(stocks_list):
            token, symbol = stock["instrument_token"], stock["tradingsymbol"]
            if self.kite:
                if i:
                    time.sleep(0.5)
                try:
                    data = self.kite.historical_data(
                        instrument_token=token,
                        from_date=(datetime.now() - timedelta(days=250)).strftime("%Y-%m-%d"),
                        to_date=datetime.now().strftime("%Y-%m-%d"),
                        interval="day",
                    )
                except TokenException:
                    raise
                except Exception as exc:
                    raise RuntimeError(f"Unable to fetch live history for {symbol}. Check Kite access or use DATA_MODE=mock.") from exc
            else:
                data = generate_mock_historical_data(symbol)
            history = pd.DataFrame(data)
            if history.empty or len(history) < 44:
                raise RuntimeError(f"Insufficient historical data for {symbol}; at least 44 candles are required.")
            history = add_indicators(history.sort_values("date").reset_index(drop=True))
            if not np.isfinite(history.iloc[-1][["rsi", "ma_44", "bb_upper", "bb_lower"]].astype(float)).all():
                raise RuntimeError(f"Invalid indicators for {symbol}")
            self.historical_data[token] = history
            self.indicators[token] = history.iloc[-1].copy()

    def initialize_stock_data(self):
        """Load holdings, the watchlist and their price history."""
        print(f"[{self.name}] Initializing stock data...")
        self.historical_data.clear()
        self.indicators.clear()
        if DATA_MODE == "live":
            instrument_path = APP_DIR / "instrument_tokens.csv"
            self.df = pd.read_csv(instrument_path) if instrument_path.exists() else pd.DataFrame(self.kite.instruments("NSE"))
        # An empty watchlist is allowed; holdings are still monitored.
        buy_stocks = self.df[self.df["tradingsymbol"].isin(self.buy_stocks_symbols)].drop_duplicates("tradingsymbol")
        missing = sorted(set(self.buy_stocks_symbols) - set(buy_stocks["tradingsymbol"]))
        if missing:
            print(f"Watchlist symbols not found on NSE (skipped): {missing}")
        watchlist = buy_stocks[["tradingsymbol", "instrument_token", "name"]].to_dict("records")

        self.load_sell_stocks_from_holdings()

        # Stocks you already hold are checked as holdings, not watchlist stocks.
        holdings_symbols = {stock["tradingsymbol"] for stock in self.sell_stocks_list}
        self.buy_stocks_list = [stock for stock in watchlist if stock["tradingsymbol"] not in holdings_symbols]
        filtered_out = [stock["tradingsymbol"] for stock in watchlist if stock["tradingsymbol"] in holdings_symbols]
        if filtered_out:
            print(f"⏭️  Filtered out from buy stocks (already in holdings): {filtered_out}")

        self.fetch_historical_data_for_stocks(self.buy_stocks_list, "BUY")
        self.fetch_historical_data_for_stocks(self.sell_stocks_list, "SELL")
        print(f"[{self.name}] Initialized data for {len(self.historical_data)} stocks "
              f"({len(self.sell_stocks_list)} holdings, {len(self.buy_stocks_list)} watchlist)")

    # --- signals ---
    def stock_signal(self, stock, source):
        token = stock["instrument_token"]
        latest = self.indicators[token]
        history = self.historical_data[token]
        signal, reason = evaluate_signal(latest, history)
        return StockSignal(
            symbol=stock["tradingsymbol"],
            name=stock["name"],
            close=latest["close"],
            change=latest.get("change", 0),
            change_percent=latest.get("change_percent", 0),
            volume=latest.get("volume", 0),
            signal=signal,
            reason=reason,
            source=source,
            **(self.position_fields(stock, token) if source == "holding" else {}),
            indicators=stock_indicator(latest, get_indicator_directions(history)),
            timestamp=datetime.now().isoformat(),
        )

    def get_stock_signals(self):
        """Current signal for every watchlist stock and holding, grouped BUY / SELL / HOLD."""
        groups = {"BUY": [], "SELL": [], "HOLD": []}
        for stocks, source in ((self.buy_stocks_list, "watchlist"), (self.sell_stocks_list, "holding")):
            for stock in stocks:
                if stock["instrument_token"] in self.indicators:
                    signal = self.stock_signal(stock, source)
                    groups[signal.signal].append(signal)
        return StockSignalsResponse(buy_signals=groups["BUY"], sell_signals=groups["SELL"], hold_signals=groups["HOLD"])

    def record_tick(self, tick):
        """Keep the latest price only for trades made today, so pre-open ticks don't fake a new day."""
        traded = tick.get("last_trade_time") or tick.get("exchange_timestamp")
        price = tick.get("last_price")
        if not traded or not price:
            return
        traded = pd.Timestamp(traded)
        today = now_ist()
        if (traded.tz_convert(today.tzinfo) if traded.tzinfo else traded).date() != today.date():
            return
        ohlc = tick.get("ohlc") or {}
        self.live_prices[tick["instrument_token"]] = {
            "price": float(price),
            "volume": int(tick.get("volume_traded") or 0),
            "open": ohlc.get("open"),
            "high": ohlc.get("high"),
            "low": ohlc.get("low"),
        }

    def refresh_live_signals(self):
        """Recompute indicators with the latest live prices. Returns the symbols whose signal changed."""
        today = now_ist().date()
        changed = []
        for stock in self.buy_stocks_list + self.sell_stocks_list:
            token = stock["instrument_token"]
            quote = self.live_prices.get(token)
            if quote is None or token not in self.historical_data:
                continue
            before = evaluate_signal(self.indicators[token], self.historical_data[token])[0]
            history = with_live_candle(self.historical_data[token], quote, today)
            latest = history.iloc[-1]
            if not np.isfinite(latest[["rsi", "ma_44", "bb_upper", "bb_lower"]].astype(float)).all():
                continue
            # Swap whole objects so readers never see a half-updated frame.
            self.historical_data[token] = history
            self.indicators[token] = latest.copy()
            if evaluate_signal(self.indicators[token], history)[0] != before:
                changed.append(stock["tradingsymbol"])
        return changed

    async def send_signal_alerts(self, signals):
        """Message Telegram when a stock turns SELL / Add more / BUY (see telegram_alerts.py)."""
        alerts = self.signal_watch.check(signals.buy_signals + signals.sell_signals + signals.hold_signals)
        if alerts:
            print(f"[{self.name}] Signal alerts: {[(alert['symbol'], alert['label']) for alert in alerts]}")
        if alerts and self.telegram.enabled:
            # Name whose portfolio it is when several people share the app (and maybe the chat).
            await asyncio.to_thread(self.telegram.send_alerts, alerts, ALERT_DASHBOARD_URL,
                                    self.label if len(accounts) > 1 else "")

    async def refresh_cycle(self):
        """One pass of the live refresh: new prices into signals, push them, then alert."""
        if not self.auth.ready:
            return
        if self.live_prices:
            changed = await asyncio.to_thread(self.refresh_live_signals)
            if changed:
                print(f"[{self.name}] Signals changed: {changed}")
        signals = self.get_stock_signals()
        if self.live_prices and self.manager.active_connections:
            await self.manager.broadcast(json.dumps({"type": "initial_data", "data": signals.model_dump()}))
        # Also checked without live prices, so a change from the morning's reload still alerts.
        await self.send_signal_alerts(signals)

    # --- Kite session and live prices ---
    async def stop_live_session(self):
        old, self.kws = self.kws, None
        if old:
            from twisted.internet import reactor
            reactor.callFromThread(old.close)
        self.kite = None
        self.historical_data.clear()
        self.indicators.clear()
        self.live_prices.clear()
        self.buy_stocks_list.clear()
        self.sell_stocks_list.clear()

    async def activate_live_session(self, client):
        self.kite = client
        # SDK calls and data calculations must not block the API's event loop.
        await asyncio.to_thread(self.initialize_stock_data)
        self.kws = KiteTicker(self.auth.api_key, client.access_token)
        self.start_kite_ticker()

    async def notify_auth_status(self, status):
        await self.manager.broadcast(json.dumps({"type": "auth_status", "data": status}))
        if status["data_ready"] and DATA_MODE == "live":
            await self.manager.broadcast(json.dumps({"type": "initial_data", "data": self.get_stock_signals().model_dump()}))

    def start_kite_ticker(self):
        """Start this person's KiteTicker connection."""
        if self.kws:
            self.kws.on_ticks = self.on_ticks
            self.kws.on_connect = self.on_connect
            self.kws.on_close = self.on_close
            self.kws.on_error = self.on_error
            self.kws.on_reconnect = self.on_reconnect
            run_ticker(self.kws)
        else:
            print("Mock mode: KiteTicker disabled")

    def on_ticks(self, ws, ticks):
        """Callback to receive ticks."""
        if ws is not self.kws or not self.auth.connected or not self.auth.ready:
            return
        for tick in ticks:
            try:
                stock = next((s for s in self.buy_stocks_list + self.sell_stocks_list if s["instrument_token"] == tick["instrument_token"]), None)
                if stock is None:
                    continue
                self.record_tick(tick)
                signal, reason = evaluate_signal(self.indicators[stock["instrument_token"]], self.historical_data[stock["instrument_token"]])
                update = LiveStockUpdate(
                    symbol=stock["tradingsymbol"],
                    price=tick.get("last_price", 0),
                    change=tick.get("change", 0),
                    change_percent=tick.get("change_percent", 0),
                    volume=tick.get("volume_traded", 0),
                    signal=signal,
                    reason=reason,
                    timestamp=datetime.now().isoformat()
                )
                asyncio.run_coroutine_threadsafe(self.manager.broadcast(json.dumps({
                    "type": "tick_update",
                    "data": update.model_dump(),
                    "data_mode": DATA_MODE,
                })), app.state.event_loop)
            except Exception as e:
                print(f"Error processing tick: {e}")

    def on_connect(self, ws, response):
        """Callback on successful connect."""
        if ws is not self.kws or not self.auth.connected:
            ws.close()
            return
        print(f"[{self.name}] KiteTicker connected!")
        # Plain ints: a numpy int here makes the subscribe message fail and the ticker drop (1006).
        tokens = [int(stock["instrument_token"]) for stock in self.buy_stocks_list + self.sell_stocks_list]
        ws.subscribe(tokens)
        ws.set_mode(ws.MODE_FULL, tokens)

    def on_close(self, ws, code, reason):
        print(f"[{self.name}] KiteTicker connection closed")

    def on_error(self, ws, code, reason):
        print(f"[{self.name}] KiteTicker connection error ({code})")
        if ws is self.kws and (code == 403 or "403" in str(reason)):
            asyncio.run_coroutine_threadsafe(self.auth.check_expiry(verify=True), app.state.event_loop)

    def on_reconnect(self, ws, attempts_count):
        print(f"[{self.name}] KiteTicker reconnecting: {attempts_count} attempts")

    def ticker_update(self, method, token):
        """Subscribe/unsubscribe one token on the running ticker; a reconnect resubscribes everything anyway."""
        ticker = self.kws
        if not ticker or not ticker.is_connected():
            return
        from twisted.internet import reactor

        token = int(token)

        def apply():
            if method == "subscribe":
                ticker.subscribe([token])
                ticker.set_mode(ticker.MODE_FULL, [token])
            else:
                ticker.unsubscribe([token])
        reactor.callFromThread(apply)

    # --- watchlist ---
    def holding_symbols(self):
        return {stock["tradingsymbol"] for stock in self.sell_stocks_list}

    def watched_symbols(self):
        return {stock["tradingsymbol"] for stock in self.buy_stocks_list}

    def find_instrument(self, symbol):
        match = self.df[self.df["tradingsymbol"] == symbol]
        if match.empty:
            return None
        row = match.iloc[0]
        return {"tradingsymbol": symbol, "instrument_token": int(row["instrument_token"]), "name": str(row["name"])}

    async def watchlist_changed(self):
        if DATA_MODE == "live":
            save_watchlist(self.buy_stocks_symbols, self.watchlist_path)
        await self.manager.broadcast(json.dumps({"type": "initial_data", "data": self.get_stock_signals().model_dump()}))

    def find_stock(self, symbol):
        return next((s for s in self.buy_stocks_list + self.sell_stocks_list if s["tradingsymbol"] == symbol), None)


# --- SETTINGS SHARED BY EVERYONE ---
def detect_lan_ip():
    """This Mac's Wi-Fi/LAN address. Connecting a UDP socket sends no packets; it only picks a route."""
    probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        probe.connect(("10.255.255.255", 1))
        return probe.getsockname()[0]
    except OSError:
        return None
    finally:
        probe.close()


def lan_settings(allow_lan, lan_host, frontend_url, detect=detect_lan_ip):
    """Extra trusted hosts and browser origins so a phone on the same Wi-Fi can open the dashboard."""
    if not allow_lan:
        return set(), set()
    host = (lan_host or "").strip() or detect()
    if not host:
        print("ALLOW_LAN is on, but this machine's Wi-Fi address was not found. Set LAN_HOST in .env.")
        return set(), set()
    frontend = urlsplit(frontend_url)
    port = f":{frontend.port}" if frontend.port else ""
    return {host}, {f"{frontend.scheme}://{host}{port}"}


accounts = {
    name: Account(
        name,
        api_key=user_setting("API_KEY", name),
        api_secret=user_setting("API_SECRET", name),
        legacy_token=user_setting("ACCESS_TOKEN", name),
        telegram_chat_id=user_setting("TELEGRAM_CHAT_ID", name, "TELEGRAM_CHAT_ID") if MULTI_USER else os.getenv("TELEGRAM_CHAT_ID"),
    )
    for name in USERS
}
DEFAULT_ACCOUNT = accounts[USERS[0]]

ALLOW_LAN = os.getenv("ALLOW_LAN", "").strip().lower() in {"1", "true", "yes"}
LAN_HOSTS, LAN_ORIGINS = lan_settings(ALLOW_LAN, os.getenv("LAN_HOST"), DEFAULT_ACCOUNT.auth.frontend_url)
ALLOWED_ORIGINS = {DEFAULT_ACCOUNT.auth.frontend_url} | LAN_ORIGINS
if LAN_ORIGINS:
    print(f"Phone access on: open {sorted(LAN_ORIGINS)[0]} on a device on this Wi-Fi.")

# Telegram alerts (optional): links open the dashboard address the phone can reach.
ALERT_DASHBOARD_URL = sorted(LAN_ORIGINS)[0] if LAN_ORIGINS else DEFAULT_ACCOUNT.auth.frontend_url
for _account in accounts.values():
    if _account.telegram.enabled:
        print(f"Telegram alerts on for {_account.label}." if DATA_MODE == "live" else "Telegram alerts need DATA_MODE=live: demo signals never change.")

# Password login: with a password set, the dashboard, API and WebSockets need it.
_passwords = {name: user_setting("APP_PASSWORD", name) for name in USERS} if MULTI_USER else {USERS[0]: os.getenv("APP_PASSWORD")}
if len(USERS) > 1 and not all((password or "").strip() for password in _passwords.values()):
    raise RuntimeError("With several people in APP_USERS, set APP_PASSWORD_<NAME> for each of them.")
app_auth = AppAuth(
    _passwords,
    secret=os.getenv("APP_SESSION_SECRET"),
    secret_path=APP_DIR / ".app-session-secret",
    days=float(os.getenv("APP_SESSION_DAYS", "30")),
    secure=urlsplit(FRONTEND_URL).scheme == "https",
)
if app_auth.enabled:
    print(f"Password login on for: {', '.join(USERS)}.")
elif LAN_ORIGINS:
    print("Warning: phone access is on without APP_PASSWORD, so anyone on this Wi-Fi can open the dashboard.")


def account_for(connection):
    """The logged-in person's account (everyone shares the first one when login is off)."""
    user = app_auth.user(connection)
    return accounts.get(user) if user else None


def current_account(request: Request) -> Account:
    account = account_for(request)
    if account is None:
        raise HTTPException(status_code=401, detail="Log in to continue.")
    return account


# --- FASTAPI APP ---
@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.event_loop = asyncio.get_running_loop()
    if DATA_MODE == "mock":
        for account in accounts.values():
            account.initialize_stock_data()
    tasks = [asyncio.create_task(broadcast_live_updates())]
    if DATA_MODE == "live":
        for account in accounts.values():
            tasks.extend([asyncio.create_task(account.auth.restore()), asyncio.create_task(account.auth.monitor())])
        tasks.append(asyncio.create_task(refresh_live_signals_loop()))
    try:
        yield
    finally:
        # Let an in-flight activation finish before tearing down shared state.
        # Cancellation of to_thread would otherwise leave its worker mutating data.
        if DATA_MODE == "live":
            for account in accounts.values():
                async with account.auth.lock:
                    await account.stop_live_session()
        for task in tasks:
            task.cancel()
        for task in tasks:
            with suppress(asyncio.CancelledError):
                await task


app = FastAPI(title="Stock Screener API", version="1.0.0", lifespan=lifespan)
# Each person connects their own Kite app; the callback goes to whoever is logged in.
app.include_router(auth_router(lambda request: current_account(request).auth))
app.include_router(app_auth.router())
# Added before CORS so CORS wraps it: the browser can then read its 401 and show the login page.
app.add_middleware(AppAuthGate, auth=app_auth)
app.add_middleware(
    CORSMiddleware,
    allow_origins=sorted(ALLOWED_ORIGINS),
    allow_credentials=True,
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["*"],
)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=list({
    "localhost", "127.0.0.1", "[::1]", "testserver",
    urlsplit(KITE_REDIRECT_URL).hostname, urlsplit(FRONTEND_URL).hostname,
} | LAN_HOSTS))


@app.middleware("http")
async def session_gate(request, call_next):
    # Logged-out requests skip this so the login gate answers first and the Kite state stays private.
    account = account_for(request) if request.url.path.startswith(("/api/stocks", "/api/watchlist")) and DATA_MODE == "live" else None
    if account:
        await account.auth.check_expiry()
        if not account.auth.connected:
            return JSONResponse({"detail": "Connect Kite to load live stocks."}, status_code=401, headers={"Cache-Control": "no-store"})
        if not account.auth.ready:
            message = "Kite is connected, but stock data could not be loaded. Reconnect to retry." if account.auth.data_error else "Kite is connected. Loading stock data…"
            return JSONResponse({"detail": message}, status_code=503, headers={"Cache-Control": "no-store"})
    response = await call_next(request)
    if request.url.path.startswith("/api/auth/"):
        # Uvicorn formats its access log from scope when the response is sent.
        # Strip the callback query after FastAPI has consumed it, before sending.
        request.scope["query_string"] = b""
        response.headers["Cache-Control"] = "no-store"
        response.headers["Referrer-Policy"] = "no-referrer"
    return response


# --- API ENDPOINTS ---
@app.get("/")
async def root():
    return {"message": "Stock Screener API is running"}

@app.get("/health")
async def health_check():
    # With a password set, /health stays open but no longer reveals holdings or watchlist sizes.
    if app_auth.enabled:
        return {"status": "ok", "data_mode": DATA_MODE}
    account = DEFAULT_ACCOUNT
    return SystemStatus(
        zerodha_connected=account.auth.connected if DATA_MODE == "live" else False,
        websocket_active=len(account.manager.active_connections) > 0,
        stocks_monitored=len(account.historical_data),
        holdings=len(account.sell_stocks_list),
        watchlist=len(account.buy_stocks_list),
    )

@app.get("/api/stocks/signals")
async def get_stock_signals_endpoint(account: Account = Depends(current_account)):
    return account.get_stock_signals()

@app.get("/api/stocks/holdings")
async def get_holdings_stocks(account: Account = Depends(current_account)):
    """Holdings with their signals."""
    holdings = [account.stock_signal(stock, "holding") for stock in account.sell_stocks_list
                if stock["instrument_token"] in account.indicators]
    return {"holdings": holdings, "data_mode": DATA_MODE}

@app.get("/api/stocks/popular")
async def get_popular_stocks(account: Account = Depends(current_account)):
    return {"stocks": account.buy_stocks_list, "data_mode": DATA_MODE}


# --- WATCHLIST EDITING ---
@app.get("/api/watchlist/search")
async def search_instruments(q: str = Query(..., min_length=1, max_length=40), account: Account = Depends(current_account)):
    """Stocks that could be added: matches on symbol or name, excluding ones already shown."""
    query = q.strip().upper()
    df = account.df
    shown = account.holding_symbols() | account.watched_symbols()
    symbols = df["tradingsymbol"].astype(str)
    names = df["name"].astype(str).str.upper()
    matches = df[(symbols.str.startswith(query) | names.str.contains(query, regex=False)) & ~symbols.isin(shown)]
    # Exact and prefix symbol matches first.
    matches = matches.assign(_rank=(symbols[matches.index] != query).astype(int) + (~symbols[matches.index].str.startswith(query)).astype(int))
    matches = matches.sort_values(["_rank", "tradingsymbol"]).drop_duplicates("tradingsymbol").head(10)
    return {"results": matches[["tradingsymbol", "name"]].to_dict("records")}


@app.post("/api/watchlist", status_code=201)
async def add_to_watchlist(body: WatchlistAdd, account: Account = Depends(current_account)):
    symbol = body.symbol.strip().upper()
    async with account.watchlist_lock:
        if symbol in account.holding_symbols():
            raise HTTPException(status_code=409, detail=f"{symbol} is already in your holdings.")
        if symbol in account.watched_symbols():
            raise HTTPException(status_code=409, detail=f"{symbol} is already on your watchlist.")
        stock = account.find_instrument(symbol)
        if stock is None:
            raise HTTPException(status_code=404, detail=f"{symbol} was not found on NSE.")
        try:
            await asyncio.to_thread(account.fetch_historical_data_for_stocks, [stock], "BUY")
        except TokenException:
            raise HTTPException(status_code=401, detail="Kite session expired. Reconnect Kite and try again.")
        except RuntimeError as exc:
            raise HTTPException(status_code=502, detail=f"Could not load price history for {symbol}: {exc}")
        account.buy_stocks_list.append(stock)
        if symbol not in account.buy_stocks_symbols:
            account.buy_stocks_symbols.append(symbol)
        account.ticker_update("subscribe", stock["instrument_token"])
        await account.watchlist_changed()
    return {"symbol": symbol, "name": stock["name"]}


@app.delete("/api/watchlist/{symbol}", status_code=204)
async def remove_from_watchlist(symbol: str, account: Account = Depends(current_account)):
    symbol = symbol.strip().upper()
    async with account.watchlist_lock:
        stock = next((s for s in account.buy_stocks_list if s["tradingsymbol"] == symbol), None)
        if stock is None:
            raise HTTPException(status_code=404, detail=f"{symbol} is not on your watchlist.")
        account.buy_stocks_list.remove(stock)
        if symbol in account.buy_stocks_symbols:
            account.buy_stocks_symbols.remove(symbol)
        token = stock["instrument_token"]
        if symbol not in account.holding_symbols():
            account.historical_data.pop(token, None)
            account.indicators.pop(token, None)
            account.ticker_update("unsubscribe", token)
        await account.watchlist_changed()
    return Response(status_code=204)


@app.get("/api/stocks/{symbol}")
async def get_stock_details(symbol: str, account: Account = Depends(current_account)):
    stock = account.find_stock(symbol)
    if not stock:
        raise HTTPException(status_code=404, detail="Stock not found")
    token = stock["instrument_token"]
    if token not in account.indicators:
        raise HTTPException(status_code=404, detail="Stock data not available")
    latest = account.indicators[token]
    return {
        "symbol": symbol,
        "data_mode": DATA_MODE,
        "name": stock["name"],
        "close": latest["close"],
        "indicators": {
            "rsi": latest["rsi"],
            "ma_44": latest["ma_44"],
            "bb_upper": latest["bb_upper"],
            "bb_lower": latest["bb_lower"]
        }
    }

@app.get("/api/stocks/{symbol}/history")
async def get_stock_history(symbol: str, days: int = Query(30, ge=1, le=100), account: Account = Depends(current_account)):
    stock = account.find_stock(symbol)
    if not stock or stock["instrument_token"] not in account.historical_data:
        raise HTTPException(status_code=404, detail="Stock history not found")
    history = account.historical_data[stock["instrument_token"]]
    records = []
    for _, row in history.tail(days).iloc[::-1].iterrows():
        def number(key):
            return None if pd.isna(row[key]) else float(row[key])
        records.append({
            "date": pd.Timestamp(row["date"]).isoformat(),
            **{key: number(key) for key in ["open", "high", "low", "close", "change", "change_percent"]},
            "volume": int(row["volume"]),
            "indicators": {key: number(key) for key in ["rsi", "ma_44", "bb_upper", "bb_lower"]},
        })
    return {"symbol": symbol, "days": days, "data_mode": DATA_MODE, "history": records}


# --- WEBSOCKET ENDPOINTS ---
async def open_socket(websocket: WebSocket):
    """The person's account for this socket, or None after refusing it."""
    origin = websocket.headers.get("origin")
    account = account_for(websocket)
    if (origin and origin not in ALLOWED_ORIGINS) or account is None:
        await websocket.close(code=1008)
        return None
    await account.manager.connect(websocket)
    return account


@app.websocket("/ws/live")
async def websocket_live_data(websocket: WebSocket):
    account = await open_socket(websocket)
    if account is None:
        return
    try:
        # Send initial stock data
        if DATA_MODE == "mock" or (account.auth.connected and account.auth.ready):
            await websocket.send_json({"type": "initial_data", "data": account.get_stock_signals().model_dump()})
        else:
            await websocket.send_json({"type": "auth_status", "data": account.auth.status()})
        # Keep the connection open; the dashboard sends nothing.
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        account.manager.disconnect(websocket)

@app.websocket("/ws/signals")
async def websocket_signals(websocket: WebSocket):
    account = await open_socket(websocket)
    if account is None:
        return
    try:
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        account.manager.disconnect(websocket)


# --- BACKGROUND TASKS ---
async def refresh_live_signals_loop():
    """While live data is ready, re-check every person's signals with the latest prices."""
    while True:
        await asyncio.sleep(SIGNAL_REFRESH_SECONDS)
        if DATA_MODE != "live":
            continue
        for account in accounts.values():
            try:
                await account.refresh_cycle()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                print(f"[{account.name}] Live signal refresh failed: {exc}")


async def broadcast_live_updates():
    """Demo mode: re-send each open dashboard its sample prices every 30 seconds."""
    while True:
        try:
            for account in accounts.values():
                if DATA_MODE != "mock" or not account.manager.active_connections:
                    continue
                live_updates = []
                for stock in (account.buy_stocks_list + account.sell_stocks_list)[:10]:  # Limit to 10 stocks
                    token = stock["instrument_token"]
                    if token in account.indicators:
                        latest = account.indicators[token]
                        signal, reason = evaluate_signal(latest, account.historical_data[token])
                        live_updates.append(LiveStockUpdate(
                            symbol=stock["tradingsymbol"],
                            price=latest["close"],
                            change=latest.get("change", 0),
                            change_percent=latest.get("change_percent", 0),
                            volume=latest.get("volume", 0),
                            signal=signal,
                            reason=reason,
                            timestamp=datetime.now().isoformat()
                        ))
                await account.manager.broadcast(json.dumps({
                    "type": "live_updates",
                    "data_mode": DATA_MODE,
                    "data": [update.model_dump() for update in live_updates],
                }))
        except Exception as e:
            print(f"Error in broadcast_live_updates: {e}")

        await asyncio.sleep(30)  # Update every 30 seconds

# --- MAIN EXECUTION ---
if __name__ == "__main__":
    import uvicorn
    # Listen on the Wi-Fi network only when phone access is switched on.
    uvicorn.run(app, host="0.0.0.0" if LAN_HOSTS else "127.0.0.1", port=8000)
