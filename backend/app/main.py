from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect, Query, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import JSONResponse
from urllib.parse import urlsplit
import uvicorn
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import os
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

# --- CONFIGURATION ---
api_key_tapan = os.getenv("API_KEY_TAPAN")
api_secret_tapan = os.getenv("API_SECRET_TAPAN")
access_token_tapan = os.getenv("ACCESS_TOKEN_TAPAN")

# --- STOCK SELECTION ---
# Starting watchlist (NSE symbols checked for BUY signals). Edit it from the dashboard:
# live-mode changes are saved to WATCHLIST_FILE; mock-mode changes stay in memory.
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
WATCHLIST_FILE = Path(os.getenv("WATCHLIST_FILE", str(APP_DIR / "watchlist.json")))


def load_watchlist(path=WATCHLIST_FILE):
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


def save_watchlist(symbols, path=WATCHLIST_FILE):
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


buy_stocks_symbols = load_watchlist() if DATA_MODE == "live" else list(DEFAULT_WATCHLIST)

# Live instruments load after authentication, so login works without a CSV/token.
df = pd.read_json(APP_DIR / "demo_instruments.json") if DATA_MODE == "mock" else pd.DataFrame(columns=["tradingsymbol", "instrument_token", "name"])
buy_stocks = df[df["tradingsymbol"].isin(buy_stocks_symbols)]
buy_stocks_list = buy_stocks[["tradingsymbol", "instrument_token", "name"]].to_dict("records")

# Sell stocks will be loaded from kite.holdings() dynamically
sell_stocks_list = []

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

# --- HISTORICAL DATA & INDICATOR STORAGE ---
historical_data = {}
indicators = {}
# Latest traded price per instrument token, from live ticks: {"price", "volume", "open", "high", "low"}.
live_prices = {}
SIGNAL_REFRESH_SECONDS = float(os.getenv("SIGNAL_REFRESH_SECONDS", "60"))

# One local user, one backend worker. Tokens are stored outside source-controlled files.
kite = None
kws = None
auth = KiteSession(
    mode=DATA_MODE,
    api_key=api_key_tapan,
    api_secret=api_secret_tapan,
    legacy_token=access_token_tapan,
    path=os.getenv("KITE_SESSION_FILE", str(APP_DIR / ".kite-session.json")),
    frontend_url=os.getenv("FRONTEND_URL", "http://localhost:3000"),
    callback_url=os.getenv("KITE_REDIRECT_URL", "http://localhost:8000/api/auth/kite/callback"),
)

# Sample positions; each average is the symbol's starting mock price, so demo P&L is repeatable.
MOCK_POSITIONS = {"SBIN": (20, 500.0), "RELIANCE": (5, 1000.0), "HDFCBANK": (10, 500.0)}


def position(holding):
    """Shares owned (T1 shares are bought but not yet settled; Kite counts them) and average cost."""
    return {
        "quantity": int(holding.get("quantity") or 0) + int(holding.get("t1_quantity") or 0),
        "average_price": float(holding.get("average_price") or 0),
    }


def position_fields(stock, token):
    """Position data for a holding's signal; previous_close drives today's P&L."""
    history = historical_data[token]
    return {
        "quantity": stock.get("quantity"),
        "average_price": stock.get("average_price"),
        "previous_close": float(history.iloc[-2]["close"]) if len(history) > 1 else None,
    }


def load_sell_stocks_from_holdings():
    """Load sell stocks from kite.holdings()"""
    global sell_stocks_list
    try:
        if kite:
            holdings = kite.holdings()
            holdings_stocks = []
            
            # Handle different possible structures of holdings data
            if isinstance(holdings, dict):
                # If holdings is a dictionary with 'net' key
                holdings_list = holdings.get('net', [])
            elif isinstance(holdings, list):
                # If holdings is directly a list
                holdings_list = holdings
            else:
                print(f"Unexpected holdings structure: {type(holdings)}")
                holdings_list = []
            
            print(f"Total holdings found: {len(holdings_list)}")
            
            # Get all instruments from both NSE and BSE
            try:
                nse_instruments = kite.instruments("NSE")
                bse_instruments = kite.instruments("BSE")
                all_instruments = nse_instruments + bse_instruments
                print(f"Loaded {len(all_instruments)} instruments from Kite API")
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
                        stock_info = df[df["tradingsymbol"] == symbol]
                        
                        if not stock_info.empty:
                            # Stock found in CSV
                            stock_data = stock_info.iloc[0]
                            holdings_stocks.append({
                                "tradingsymbol": symbol,
                                # pandas gives numpy ints, which Kite's subscribe message can't encode.
                                "instrument_token": int(stock_data["instrument_token"]),
                                "name": stock_data["name"],
                                **position(holding),
                            })
                            print(f"✅ Found {symbol} in instrument tokens CSV")
                        else:
                            # Stock not in CSV, find it in Kite instruments
                            found_instrument = None
                            
                            # Search in all instruments
                            for instrument in all_instruments:
                                if (instrument.get('tradingsymbol') == symbol and 
                                    instrument.get('exchange') == exchange):
                                    found_instrument = instrument
                                    break
                            
                            if found_instrument:
                                holdings_stocks.append({
                                    "tradingsymbol": symbol,
                                    "instrument_token": int(found_instrument.get('instrument_token')),
                                    "name": name,
                                    **position(holding),
                                })
                                print(f"✅ Found {symbol} via Kite API ({exchange})")
                            else:
                                print(f"❌ Could not find instrument for {symbol} ({exchange})")
            
            sell_stocks_list = holdings_stocks
            print(f"Loaded {len(sell_stocks_list)} stocks from holdings for SELL signals")
        else:
            sell_stocks_list = [
                {**stock, "quantity": MOCK_POSITIONS[stock["tradingsymbol"]][0], "average_price": MOCK_POSITIONS[stock["tradingsymbol"]][1]}
                for stock in df[df["tradingsymbol"].isin(MOCK_POSITIONS)].to_dict("records")
            ]
    except TokenException:
        raise
    except Exception as exc:
        raise RuntimeError("Unable to load Kite holdings. Check your access token, or use DATA_MODE=mock.") from exc

def fetch_historical_data_for_stocks(stocks_list, signal_type):
    """Load data once on startup; live failures never become unlabeled sample prices."""
    for i, stock in enumerate(stocks_list):
        token, symbol = stock["instrument_token"], stock["tradingsymbol"]
        if kite:
            if i:
                time.sleep(0.5)
            try:
                data = kite.historical_data(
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
        historical_data[token] = history
        indicators[token] = history.iloc[-1].copy()


def add_indicators(history):
    history["rsi"] = calculate_rsi(history["close"])
    history["ma_44"] = calculate_sma(history["close"])
    history["bb_upper"], history["bb_middle"], history["bb_lower"] = calculate_bollinger_bands(history["close"])
    history["change"] = history["close"].diff()
    history["change_percent"] = history["close"].pct_change() * 100
    return history


def record_tick(tick):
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
    live_prices[tick["instrument_token"]] = {
        "price": float(price),
        "volume": int(tick.get("volume_traded") or 0),
        "open": ohlc.get("open"),
        "high": ohlc.get("high"),
        "low": ohlc.get("low"),
    }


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


def refresh_live_signals():
    """Recompute indicators with the latest live prices. Returns the symbols whose signal changed."""
    today = now_ist().date()
    changed = []
    for stock in buy_stocks_list + sell_stocks_list:
        token = stock["instrument_token"]
        quote = live_prices.get(token)
        if quote is None or token not in historical_data:
            continue
        before = evaluate_signal(indicators[token], historical_data[token])[0]
        history = with_live_candle(historical_data[token], quote, today)
        latest = history.iloc[-1]
        if not np.isfinite(latest[["rsi", "ma_44", "bb_upper", "bb_lower"]].astype(float)).all():
            continue
        # Swap whole objects so readers never see a half-updated frame.
        historical_data[token] = history
        indicators[token] = latest.copy()
        if evaluate_signal(indicators[token], history)[0] != before:
            changed.append(stock["tradingsymbol"])
    return changed


async def send_signal_alerts(signals):
    """Message Telegram when a stock turns SELL / Add more / BUY (see telegram_alerts.py)."""
    alerts = signal_watch.check(signals.buy_signals + signals.sell_signals + signals.hold_signals)
    if alerts:
        print(f"Signal alerts: {[(alert['symbol'], alert['label']) for alert in alerts]}")
    if alerts and telegram.enabled:
        await asyncio.to_thread(telegram.send_alerts, alerts, ALERT_DASHBOARD_URL)


async def refresh_live_signals_loop():
    """While live data is ready, re-check every stock's signal with the latest price."""
    while True:
        await asyncio.sleep(SIGNAL_REFRESH_SECONDS)
        try:
            if DATA_MODE != "live" or not auth.ready:
                continue
            if live_prices:
                changed = await asyncio.to_thread(refresh_live_signals)
                if changed:
                    print(f"Signals changed: {changed}")
            signals = get_stock_signals()
            if live_prices and manager.active_connections:
                await manager.broadcast(json.dumps({"type": "initial_data", "data": signals.model_dump()}))
            # Also checked without live prices, so a change from the morning's reload still alerts.
            await send_signal_alerts(signals)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            print(f"Live signal refresh failed: {exc}")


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

manager = ConnectionManager()

# --- FASTAPI APP ---
async def stop_live_session():
    global kite, kws
    old, kws = kws, None
    if old:
        from twisted.internet import reactor
        reactor.callFromThread(old.close)
    kite = None
    historical_data.clear()
    indicators.clear()
    live_prices.clear()
    buy_stocks_list.clear()
    sell_stocks_list.clear()


async def activate_live_session(client):
    global kite, df, buy_stocks, kws
    kite = client
    # SDK calls and data calculations must not block the API's event loop.
    await asyncio.to_thread(initialize_stock_data)
    kws = KiteTicker(api_key_tapan, client.access_token)
    start_kite_ticker()


async def notify_auth_status(status):
    await manager.broadcast(json.dumps({"type": "auth_status", "data": status}))
    if status["data_ready"] and DATA_MODE == "live":
        await manager.broadcast(json.dumps({"type": "initial_data", "data": get_stock_signals().model_dump()}))


auth.activate = activate_live_session
auth.deactivate = stop_live_session
auth.notify = notify_auth_status


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.event_loop = asyncio.get_running_loop()
    if DATA_MODE == "mock":
        initialize_stock_data()
    tasks = [asyncio.create_task(broadcast_live_updates())]
    if DATA_MODE == "live":
        tasks.extend([
            asyncio.create_task(auth.restore()),
            asyncio.create_task(auth.monitor()),
            asyncio.create_task(refresh_live_signals_loop()),
        ])
    try:
        yield
    finally:
        # Let an in-flight activation finish before tearing down shared state.
        # Cancellation of to_thread would otherwise leave its worker mutating data.
        if DATA_MODE == "live":
            async with auth.lock:
                await stop_live_session()
        for task in tasks:
            task.cancel()
        for task in tasks:
            with suppress(asyncio.CancelledError):
                await task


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


ALLOW_LAN = os.getenv("ALLOW_LAN", "").strip().lower() in {"1", "true", "yes"}
LAN_HOSTS, LAN_ORIGINS = lan_settings(ALLOW_LAN, os.getenv("LAN_HOST"), auth.frontend_url)
ALLOWED_ORIGINS = {auth.frontend_url} | LAN_ORIGINS
if LAN_ORIGINS:
    print(f"Phone access on: open {sorted(LAN_ORIGINS)[0]} on a device on this Wi-Fi.")

# Telegram alerts (optional): links open the dashboard address the phone can reach.
telegram = TelegramBot(os.getenv("TELEGRAM_BOT_TOKEN"), os.getenv("TELEGRAM_CHAT_ID"))
signal_watch = SignalWatch()
ALERT_DASHBOARD_URL = sorted(LAN_ORIGINS)[0] if LAN_ORIGINS else auth.frontend_url
if telegram.enabled:
    print("Telegram alerts on." if DATA_MODE == "live" else "Telegram alerts need DATA_MODE=live: demo signals never change.")

# Password login (optional): with APP_PASSWORD set, the dashboard, API and WebSockets need it.
app_auth = AppAuth(
    os.getenv("APP_PASSWORD"),
    secret=os.getenv("APP_SESSION_SECRET"),
    secret_path=APP_DIR / ".app-session-secret",
    days=float(os.getenv("APP_SESSION_DAYS", "30")),
    secure=urlsplit(auth.frontend_url).scheme == "https",
)
if app_auth.enabled:
    print("Password login on.")
elif LAN_ORIGINS:
    print("Warning: phone access is on without APP_PASSWORD, so anyone on this Wi-Fi can open the dashboard.")

app = FastAPI(title="Stock Screener API", version="1.0.0", lifespan=lifespan)
app.include_router(auth_router(auth))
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
    urlsplit(auth.callback_url).hostname, urlsplit(auth.frontend_url).hostname,
} | LAN_HOSTS))


@app.middleware("http")
async def session_gate(request, call_next):
    # Logged-out requests skip this so the login gate answers first and the Kite state stays private.
    if (request.url.path.startswith(("/api/stocks", "/api/watchlist")) and DATA_MODE == "live"
            and app_auth.authenticated(request)):
        await auth.check_expiry()
        if not auth.connected:
            return JSONResponse({"detail": "Connect Kite to load live stocks."}, status_code=401, headers={"Cache-Control": "no-store"})
        if not auth.ready:
            message = "Kite is connected, but stock data could not be loaded. Reconnect to retry." if auth.data_error else "Kite is connected. Loading stock data…"
            return JSONResponse({"detail": message}, status_code=503, headers={"Cache-Control": "no-store"})
    response = await call_next(request)
    if request.url.path.startswith("/api/auth/"):
        # Uvicorn formats its access log from scope when the response is sent.
        # Strip the callback query after FastAPI has consumed it, before sending.
        request.scope["query_string"] = b""
        response.headers["Cache-Control"] = "no-store"
        response.headers["Referrer-Policy"] = "no-referrer"
    return response

# --- INITIALIZATION ---
def initialize_stock_data():
    """Initialize stock data on startup"""
    global historical_data, indicators, buy_stocks_list, buy_stocks, df
    
    print("Initializing stock data...")
    
    historical_data.clear()
    indicators.clear()
    if DATA_MODE == "live":
        instrument_path = APP_DIR / "instrument_tokens.csv"
        df = pd.read_csv(instrument_path) if instrument_path.exists() else pd.DataFrame(kite.instruments("NSE"))
    # An empty watchlist is allowed; holdings are still monitored.
    buy_stocks = df[df["tradingsymbol"].isin(buy_stocks_symbols)].drop_duplicates("tradingsymbol")
    missing = sorted(set(buy_stocks_symbols) - set(buy_stocks["tradingsymbol"]))
    if missing:
        print(f"Watchlist symbols not found on NSE (skipped): {missing}")
    buy_stocks_list = buy_stocks[["tradingsymbol", "instrument_token", "name"]].to_dict("records")

    # Load sell stocks from holdings first
    load_sell_stocks_from_holdings()
    
    # Filter buy stocks to exclude any that are already in holdings
    holdings_symbols = [stock["tradingsymbol"] for stock in sell_stocks_list]
    original_buy_stocks = buy_stocks_list.copy()
    
    buy_stocks_list = [stock for stock in original_buy_stocks if stock["tradingsymbol"] not in holdings_symbols]
    
    filtered_out = [stock["tradingsymbol"] for stock in original_buy_stocks if stock["tradingsymbol"] in holdings_symbols]
    if filtered_out:
        print(f"⏭️  Filtered out from buy stocks (already in holdings): {filtered_out}")
    
    print(f"Buy stocks after filtering: {len(buy_stocks_list)} stocks")
    print(f"Sell stocks from holdings: {len(sell_stocks_list)} stocks")
    
    # Fetch historical data for buy stocks
    fetch_historical_data_for_stocks(buy_stocks_list, "BUY")
    
    # Fetch historical data for sell stocks
    fetch_historical_data_for_stocks(sell_stocks_list, "SELL")
    
    print(f"Initialized data for {len(historical_data)} stocks")

def get_stock_signals():
    """Get current stock signals"""
    buy_signals = []
    sell_signals = []
    hold_signals = []
    
    # Process buy stocks
    for stock in buy_stocks_list:
        token = stock["instrument_token"]
        if token in indicators:
            latest = indicators[token]
            df = historical_data[token]
            signal, reason = evaluate_signal(latest, df)
            directions = get_indicator_directions(df)
            
            stock_signal = StockSignal(
                symbol=stock["tradingsymbol"],
                name=stock["name"],
                close=latest["close"],
                change=latest.get("change", 0),
                change_percent=latest.get("change_percent", 0),
                volume=latest.get("volume", 0),
                signal=signal,
                reason=reason,
                source="watchlist",
                indicators=StockIndicator(
                    rsi=latest["rsi"],
                    rsi_direction=directions.get("rsi_direction", "CONSTANT"),
                    ma_44=latest["ma_44"],
                    ma_44_direction=directions.get("ma_44_direction", "CONSTANT"),
                    bb_upper=latest["bb_upper"],
                    bb_upper_direction=directions.get("bb_upper_direction", "CONSTANT"),
                    bb_lower=latest["bb_lower"],
                    bb_lower_direction=directions.get("bb_lower_direction", "CONSTANT")
                ),
                timestamp=datetime.now().isoformat()
            )
            
            if signal == "BUY":
                buy_signals.append(stock_signal)
            elif signal == "SELL":
                sell_signals.append(stock_signal)
            else:
                hold_signals.append(stock_signal)
    
    # Process sell stocks (from holdings)
    for stock in sell_stocks_list:
        token = stock["instrument_token"]
        if token in indicators:
            latest = indicators[token]
            df = historical_data[token]
            signal, reason = evaluate_signal(latest, df)
            directions = get_indicator_directions(df)
            
            stock_signal = StockSignal(
                symbol=stock["tradingsymbol"],
                name=stock["name"],
                close=latest["close"],
                change=latest.get("change", 0),
                change_percent=latest.get("change_percent", 0),
                volume=latest.get("volume", 0),
                signal=signal,
                reason=reason,
                source="holding",
                **position_fields(stock, token),
                indicators=StockIndicator(
                    rsi=latest["rsi"],
                    rsi_direction=directions.get("rsi_direction", "CONSTANT"),
                    ma_44=latest["ma_44"],
                    ma_44_direction=directions.get("ma_44_direction", "CONSTANT"),
                    bb_upper=latest["bb_upper"],
                    bb_upper_direction=directions.get("bb_upper_direction", "CONSTANT"),
                    bb_lower=latest["bb_lower"],
                    bb_lower_direction=directions.get("bb_lower_direction", "CONSTANT")
                ),
                timestamp=datetime.now().isoformat()
            )
            
            if signal == "SELL":
                sell_signals.append(stock_signal)
            elif signal == "BUY":
                buy_signals.append(stock_signal)
            else:
                hold_signals.append(stock_signal)
    
    return StockSignalsResponse(
        buy_signals=buy_signals,
        sell_signals=sell_signals,
        hold_signals=hold_signals
    )

# --- API ENDPOINTS ---
@app.get("/")
async def root():
    return {"message": "Stock Screener API is running"}

@app.get("/health")
async def health_check():
    # With a password set, /health stays open but no longer reveals holdings or watchlist sizes.
    if app_auth.enabled:
        return {"status": "ok", "data_mode": DATA_MODE}
    return SystemStatus(
        zerodha_connected=auth.connected if DATA_MODE == "live" else False,
        websocket_active=len(manager.active_connections) > 0,
        stocks_monitored=len(historical_data),
        holdings=len(sell_stocks_list),
        watchlist=len(buy_stocks_list),
    )

@app.get("/api/stocks/signals")
async def get_stock_signals_endpoint():
    return get_stock_signals()

@app.get("/api/stocks/holdings")
async def get_holdings_stocks():
    """Get holdings stocks with their details"""
    holdings_signals = []
    
    print(f"Total sell_stocks_list: {len(sell_stocks_list)}")
    print(f"Available indicators: {len(indicators)}")
    print(f"sell_stocks_list symbols: {[s['tradingsymbol'] for s in sell_stocks_list]}")
    print(f"Available indicator tokens: {list(indicators.keys())}")
    
    for stock in sell_stocks_list:
        token = stock["instrument_token"]
        symbol = stock["tradingsymbol"]
        name = stock["name"]
        
        print(f"Processing {symbol} (token: {token})")
        
        if token in indicators:
            print(f"✅ {symbol} has indicators")
            indicator_data = indicators[token]
            
            # Get directions
            directions = get_indicator_directions(historical_data[token])
            
            # Create stock indicator
            stock_indicator = StockIndicator(
                rsi=indicator_data["rsi"],
                rsi_direction=directions.get("rsi_direction", "CONSTANT"),
                ma_44=indicator_data["ma_44"],
                ma_44_direction=directions.get("ma_44_direction", "CONSTANT"),
                bb_upper=indicator_data["bb_upper"],
                bb_upper_direction=directions.get("bb_upper_direction", "CONSTANT"),
                bb_lower=indicator_data["bb_lower"],
                bb_lower_direction=directions.get("bb_lower_direction", "CONSTANT")
            )
            
            # Apply trading logic
            signal_result, reason = evaluate_signal(indicator_data, historical_data[token])
            
            # Create stock signal
            stock_signal = StockSignal(
                symbol=symbol,
                name=name,
                close=indicator_data["close"],
                change=indicator_data.get("change", 0),
                change_percent=indicator_data.get("change_percent", 0),
                volume=indicator_data.get("volume", 0),
                signal=signal_result,  # signal_result is already a string
                reason=reason,
                source="holding",
                **position_fields(stock, token),
                indicators=stock_indicator,
                timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            )
            
            holdings_signals.append(stock_signal)
            print(f"✅ Added {symbol} to holdings signals")
        else:
            print(f"❌ {symbol} missing indicators (token: {token})")
    
    print(f"Returning {len(holdings_signals)} holdings signals")
    return {"holdings": holdings_signals, "data_mode": DATA_MODE}

@app.get("/api/stocks/popular")
async def get_popular_stocks():
    return {"stocks": buy_stocks_list, "data_mode": DATA_MODE}

# --- WATCHLIST EDITING ---
watchlist_lock = asyncio.Lock()


class WatchlistAdd(BaseModel):
    symbol: str


def holding_symbols():
    return {stock["tradingsymbol"] for stock in sell_stocks_list}


def watched_symbols():
    return {stock["tradingsymbol"] for stock in buy_stocks_list}


def find_instrument(symbol):
    match = df[df["tradingsymbol"] == symbol]
    if match.empty:
        return None
    row = match.iloc[0]
    return {"tradingsymbol": symbol, "instrument_token": int(row["instrument_token"]), "name": str(row["name"])}


def ticker_update(method, token):
    """Subscribe/unsubscribe one token on the running ticker; a reconnect resubscribes everything anyway."""
    ticker = kws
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


async def watchlist_changed():
    if DATA_MODE == "live":
        save_watchlist(buy_stocks_symbols)
    await manager.broadcast(json.dumps({"type": "initial_data", "data": get_stock_signals().model_dump()}))


@app.get("/api/watchlist/search")
async def search_instruments(q: str = Query(..., min_length=1, max_length=40)):
    """Stocks that could be added: matches on symbol or name, excluding ones already shown."""
    query = q.strip().upper()
    shown = holding_symbols() | watched_symbols()
    symbols = df["tradingsymbol"].astype(str)
    names = df["name"].astype(str).str.upper()
    matches = df[(symbols.str.startswith(query) | names.str.contains(query, regex=False)) & ~symbols.isin(shown)]
    # Exact and prefix symbol matches first.
    matches = matches.assign(_rank=(symbols[matches.index] != query).astype(int) + (~symbols[matches.index].str.startswith(query)).astype(int))
    matches = matches.sort_values(["_rank", "tradingsymbol"]).drop_duplicates("tradingsymbol").head(10)
    return {"results": matches[["tradingsymbol", "name"]].to_dict("records")}


@app.post("/api/watchlist", status_code=201)
async def add_to_watchlist(body: WatchlistAdd):
    symbol = body.symbol.strip().upper()
    async with watchlist_lock:
        if symbol in holding_symbols():
            raise HTTPException(status_code=409, detail=f"{symbol} is already in your holdings.")
        if symbol in watched_symbols():
            raise HTTPException(status_code=409, detail=f"{symbol} is already on your watchlist.")
        stock = find_instrument(symbol)
        if stock is None:
            raise HTTPException(status_code=404, detail=f"{symbol} was not found on NSE.")
        try:
            await asyncio.to_thread(fetch_historical_data_for_stocks, [stock], "BUY")
        except TokenException:
            raise HTTPException(status_code=401, detail="Kite session expired. Reconnect Kite and try again.")
        except RuntimeError as exc:
            raise HTTPException(status_code=502, detail=f"Could not load price history for {symbol}: {exc}")
        buy_stocks_list.append(stock)
        if symbol not in buy_stocks_symbols:
            buy_stocks_symbols.append(symbol)
        ticker_update("subscribe", stock["instrument_token"])
        await watchlist_changed()
    return {"symbol": symbol, "name": stock["name"]}


@app.delete("/api/watchlist/{symbol}", status_code=204)
async def remove_from_watchlist(symbol: str):
    symbol = symbol.strip().upper()
    async with watchlist_lock:
        stock = next((s for s in buy_stocks_list if s["tradingsymbol"] == symbol), None)
        if stock is None:
            raise HTTPException(status_code=404, detail=f"{symbol} is not on your watchlist.")
        buy_stocks_list.remove(stock)
        if symbol in buy_stocks_symbols:
            buy_stocks_symbols.remove(symbol)
        token = stock["instrument_token"]
        if symbol not in holding_symbols():
            historical_data.pop(token, None)
            indicators.pop(token, None)
            ticker_update("unsubscribe", token)
        await watchlist_changed()
    return Response(status_code=204)


@app.get("/api/stocks/{symbol}")
async def get_stock_details(symbol: str):
    # Find stock by symbol
    all_stocks = buy_stocks_list + sell_stocks_list
    stock = next((s for s in all_stocks if s["tradingsymbol"] == symbol), None)
    
    if not stock:
        raise HTTPException(status_code=404, detail="Stock not found")
    
    token = stock["instrument_token"]
    if token not in indicators:
        raise HTTPException(status_code=404, detail="Stock data not available")
    
    latest = indicators[token]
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
async def get_stock_history(symbol: str, days: int = Query(30, ge=1, le=100)):
    stock = next((s for s in buy_stocks_list + sell_stocks_list if s["tradingsymbol"] == symbol), None)
    if not stock or stock["instrument_token"] not in historical_data:
        raise HTTPException(status_code=404, detail="Stock history not found")
    history = historical_data[stock["instrument_token"]]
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

def on_ticks(ws, ticks):
    """Callback to receive ticks."""
    if ws is not kws or not auth.connected or not auth.ready:
        return
    for tick in ticks:
        # Convert tick data to LiveStockUpdate format
        try:
            stock = next((s for s in buy_stocks_list + sell_stocks_list if s["instrument_token"] == tick["instrument_token"]), None)
            if stock is None:
                continue
            record_tick(tick)
            signal, reason = evaluate_signal(indicators[stock["instrument_token"]], historical_data[stock["instrument_token"]])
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
            # Broadcast to all connected clients
            asyncio.run_coroutine_threadsafe(manager.broadcast(json.dumps({
                "type": "tick_update",
                "data": update.model_dump(),
                "data_mode": DATA_MODE,
            })), app.state.event_loop)
        except Exception as e:
            print(f"Error processing tick: {e}")

def on_connect(ws, response):
    """Callback on successful connect."""
    if ws is not kws or not auth.connected:
        ws.close()
        return
    print("KiteTicker connected!")
    # Subscribe to all instrument tokens from buy_stocks_list and sell_stocks_list
    # Plain ints: a numpy int here makes the subscribe message fail and the ticker drop (1006).
    tokens = [int(stock["instrument_token"]) for stock in buy_stocks_list + sell_stocks_list]
    ws.subscribe(tokens)
    ws.set_mode(ws.MODE_FULL, tokens)

def on_close(ws, code, reason):
    """On connection close callback."""
    print("KiteTicker connection closed")

def on_error(ws, code, reason):
    """On connection error callback."""
    print(f"KiteTicker connection error ({code})")
    if ws is kws and (code == 403 or "403" in str(reason)):
        asyncio.run_coroutine_threadsafe(auth.check_expiry(verify=True), app.state.event_loop)

def on_reconnect(ws, attempts_count):
    """On reconnection callback."""
    print(f"KiteTicker reconnecting: {attempts_count} attempts")

def start_kite_ticker():
    """Start KiteTicker connection"""
    if kws:
        # Assign the callbacks
        kws.on_ticks = on_ticks
        kws.on_connect = on_connect
        kws.on_close = on_close
        kws.on_error = on_error
        kws.on_reconnect = on_reconnect
        
        from twisted.internet import reactor
        if reactor.running:
            reactor.callFromThread(kws.connect)
        else:
            kws.connect(threaded=True)
    else:
        print("Mock mode: KiteTicker disabled")

@app.websocket("/ws/live")
async def websocket_live_data(websocket: WebSocket):
    origin = websocket.headers.get("origin")
    if origin and origin not in ALLOWED_ORIGINS:
        await websocket.close(code=1008)
        return
    await manager.connect(websocket)
    try:
        # Send initial stock data
        if DATA_MODE == "mock" or (auth.connected and auth.ready):
            await websocket.send_json({"type": "initial_data", "data": get_stock_signals().model_dump()})
        else:
            await websocket.send_json({"type": "auth_status", "data": auth.status()})
        
        # Keep connection alive and handle incoming messages
        while True:
            data = await websocket.receive_text()
            # Handle any incoming messages if needed
    except WebSocketDisconnect:
        manager.disconnect(websocket)

@app.websocket("/ws/signals")
async def websocket_signals(websocket: WebSocket):
    origin = websocket.headers.get("origin")
    if origin and origin not in ALLOWED_ORIGINS:
        await websocket.close(code=1008)
        return
    await manager.connect(websocket)
    try:
        while True:
            data = await websocket.receive_text()
            # Handle any incoming messages if needed
    except WebSocketDisconnect:
        manager.disconnect(websocket)

# --- BACKGROUND TASKS ---
async def broadcast_live_updates():
    """Background task to broadcast live updates"""
    while True:
        try:
            if DATA_MODE == "mock" and manager.active_connections:
                # Get current signals
                signals = get_stock_signals()  # This is now a regular function
                
                # Create live updates from current data
                live_updates = []
                all_stocks = buy_stocks_list + sell_stocks_list
                
                for stock in all_stocks[:10]:  # Limit to 10 stocks for live updates
                    token = stock["instrument_token"]
                    if token in indicators:
                        latest = indicators[token]
                        df = historical_data[token]
                        signal, reason = evaluate_signal(latest, df)

                        live_update = LiveStockUpdate(
                            symbol=stock["tradingsymbol"],
                            price=latest["close"],
                            change=latest.get("change", 0),
                            change_percent=latest.get("change_percent", 0),
                            volume=latest.get("volume", 0),
                            signal=signal,
                            reason=reason,
                            timestamp=datetime.now().isoformat()
                        )
                        live_updates.append(live_update)
                
                # Broadcast to all connected clients
                await manager.broadcast(json.dumps({
                    "type": "live_updates",
                    "data_mode": DATA_MODE,
                    "data": [update.model_dump() for update in live_updates]  # Use model_dump instead of dict
                }))
                
                print(f"Broadcasted {len(live_updates)} live updates to {len(manager.active_connections)} clients")
            else:
                print("No active WebSocket connections")
                
        except Exception as e:
            print(f"Error in broadcast_live_updates: {e}")
        
        await asyncio.sleep(30)  # Update every 30 seconds

# --- MAIN EXECUTION ---
if __name__ == "__main__":
    import uvicorn
    # Listen on the Wi-Fi network only when phone access is switched on.
    uvicorn.run(app, host="0.0.0.0" if LAN_HOSTS else "127.0.0.1", port=8000)
