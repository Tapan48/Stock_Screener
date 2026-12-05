from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect, Query
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import os
from dotenv import load_dotenv
from kiteconnect import KiteConnect, KiteTicker
from typing import List, Optional, Literal
import asyncio
from pydantic import BaseModel
import json
import time
from contextlib import asynccontextmanager, suppress
from pathlib import Path
import hashlib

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
# Well-known NSE stocks for BUY signals
buy_stocks_symbols = [
    "RELIANCE",
    "TCS",
    "HDFCBANK",
    "INFY",
    "ICICIBANK",
    "HINDUNILVR",
    "ITC",
    "SBIN",
    "BHARTIARTL",
    "AXISBANK"        ####  add important stocks here  nse and bse both
]

# Mock mode uses a bundled catalogue, so a fresh checkout needs no generated CSV.
# Live mode requires a current instrument file produced by the data preparation scripts.
if DATA_MODE == "mock":
    df = pd.read_json(APP_DIR / "demo_instruments.json")
else:
    if not api_key_tapan or not access_token_tapan:
        raise RuntimeError("Live mode requires API_KEY_TAPAN and ACCESS_TOKEN_TAPAN in backend/app/.env")
    instrument_path = APP_DIR / "instrument_tokens.csv"
    if not instrument_path.exists():
        raise RuntimeError("Missing instrument_tokens.csv. Run clean_nse_data.py and extract_instrument_tokens.py from backend/app using a current NSE instrument dump, or use DATA_MODE=mock.")
    df = pd.read_csv(instrument_path)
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

# Initialize Kite connection
kite = None
if DATA_MODE == "live":
    kite = KiteConnect(api_key=api_key_tapan)
    kite.set_access_token(access_token_tapan)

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
            except Exception as api_error:
                print(f"Error loading instruments from Kite API: {api_error}")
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
                                "instrument_token": stock_data["instrument_token"],
                                "name": stock_data["name"]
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
                                    "instrument_token": found_instrument.get('instrument_token'),
                                    "name": name
                                })
                                print(f"✅ Found {symbol} via Kite API ({exchange})")
                            else:
                                print(f"❌ Could not find instrument for {symbol} ({exchange})")
            
            sell_stocks_list = holdings_stocks
            print(f"Loaded {len(sell_stocks_list)} stocks from holdings for SELL signals")
        else:
            sell_stocks_list = df[df["tradingsymbol"].isin(["SBIN", "RELIANCE", "HDFCBANK"])].to_dict("records")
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
            except Exception as exc:
                raise RuntimeError(f"Unable to fetch live history for {symbol}. Check Kite access or use DATA_MODE=mock.") from exc
        else:
            data = generate_mock_historical_data(symbol)
        history = pd.DataFrame(data)
        if history.empty or len(history) < 44:
            raise RuntimeError(f"Insufficient historical data for {symbol}; at least 44 candles are required.")
        history = history.sort_values("date").reset_index(drop=True)
        history["rsi"] = calculate_rsi(history["close"])
        history["ma_44"] = calculate_sma(history["close"])
        history["bb_upper"], history["bb_middle"], history["bb_lower"] = calculate_bollinger_bands(history["close"])
        history["change"] = history["close"].diff()
        history["change_percent"] = history["close"].pct_change() * 100
        if not np.isfinite(history.iloc[-1][["rsi", "ma_44", "bb_upper", "bb_lower"]].astype(float)).all():
            raise RuntimeError(f"Invalid indicators for {symbol}")
        historical_data[token] = history
        indicators[token] = history.iloc[-1].copy()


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
def apply_trading_logic_with_direction(latest, df):
    rsi = latest["rsi"]
    close = latest["close"]
    ma_44 = latest["ma_44"]
    bb_upper = latest["bb_upper"]
    bb_lower = latest["bb_lower"]
    
    directions = get_indicator_directions(df)
    bb_position = (close - bb_lower) / (bb_upper - bb_lower) if (bb_upper - bb_lower) > 0 else 0.5
    
    # Enhanced BUY CONDITIONS
    buy_conditions = [
        rsi < 30 and close > ma_44 and directions.get("rsi_direction") == "ASCENDING",
        rsi < 35 and close <= bb_lower * 1.02 and close > ma_44 * 0.95 and 
        directions.get("rsi_direction") == "ASCENDING" and 
        directions.get("ma_44_direction") in ["ASCENDING", "CONSTANT"],
        rsi > 30 and rsi < 45 and close > ma_44 and bb_position < 0.4 and
        directions.get("rsi_direction") == "ASCENDING" and
        directions.get("ma_44_direction") == "ASCENDING",
        rsi > 50 and rsi < 70 and close > bb_upper and close > ma_44 * 1.02 and
        directions.get("rsi_direction") == "ASCENDING"
    ]
    
    # Enhanced SELL CONDITIONS
    sell_conditions = [
        rsi > 70 and close < ma_44 and directions.get("rsi_direction") == "DESCENDING",
        rsi > 65 and close >= bb_upper * 0.98 and close < ma_44 * 1.05 and
        directions.get("rsi_direction") == "DESCENDING" and
        directions.get("ma_44_direction") in ["DESCENDING", "CONSTANT"],
        rsi < 70 and rsi > 55 and close < ma_44 and bb_position > 0.6 and
        directions.get("rsi_direction") == "DESCENDING" and
        directions.get("ma_44_direction") == "DESCENDING",
        rsi < 50 and rsi > 30 and close < bb_lower and close < ma_44 * 0.98 and
        directions.get("rsi_direction") == "DESCENDING"
    ]
    
    if any(buy_conditions):
        return "BUY"
    elif any(sell_conditions):
        return "SELL"
    else:
        return "HOLD"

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
    indicators: StockIndicator
    timestamp: Optional[str] = None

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

class LiveStockUpdate(BaseModel):
    symbol: str
    price: float
    change: float
    change_percent: float
    volume: int
    signal: str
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
@asynccontextmanager
async def lifespan(app: FastAPI):
    initialize_stock_data()
    app.state.event_loop = asyncio.get_running_loop()
    start_kite_ticker()
    task = asyncio.create_task(broadcast_live_updates())
    try:
        yield
    finally:
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task
        if kws:
            kws.close()


app = FastAPI(title="Stock Screener API", version="1.0.0", lifespan=lifespan)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- INITIALIZATION ---
def initialize_stock_data():
    """Initialize stock data on startup"""
    global historical_data, indicators, buy_stocks_list
    
    print("Initializing stock data...")
    
    historical_data.clear()
    indicators.clear()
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
            signal = apply_trading_logic_with_direction(latest, df)
            directions = get_indicator_directions(df)
            
            stock_signal = StockSignal(
                symbol=stock["tradingsymbol"],
                name=stock["name"],
                close=latest["close"],
                change=latest.get("change", 0),
                change_percent=latest.get("change_percent", 0),
                volume=latest.get("volume", 0),
                signal=signal,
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
            signal = apply_trading_logic_with_direction(latest, df)
            directions = get_indicator_directions(df)
            
            stock_signal = StockSignal(
                symbol=stock["tradingsymbol"],
                name=stock["name"],
                close=latest["close"],
                change=latest.get("change", 0),
                change_percent=latest.get("change_percent", 0),
                volume=latest.get("volume", 0),
                signal=signal,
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
    return SystemStatus(
        zerodha_connected=kite is not None,
        websocket_active=len(manager.active_connections) > 0,
        stocks_monitored=len(historical_data)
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
            signal_result = apply_trading_logic_with_direction(indicator_data, historical_data[token])
            
            # Create stock signal
            stock_signal = StockSignal(
                symbol=symbol,
                name=name,
                close=indicator_data["close"],
                change=indicator_data.get("change", 0),
                change_percent=indicator_data.get("change_percent", 0),
                volume=indicator_data.get("volume", 0),
                signal=signal_result,  # signal_result is already a string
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
# KiteTicker instance
kws = None
if DATA_MODE == "live":
    kws = KiteTicker(api_key_tapan, access_token_tapan)

def on_ticks(ws, ticks):
    """Callback to receive ticks."""
    for tick in ticks:
        # Convert tick data to LiveStockUpdate format
        try:
            stock = next((s for s in buy_stocks_list + sell_stocks_list if s["instrument_token"] == tick["instrument_token"]), None)
            if stock is None:
                continue
            update = LiveStockUpdate(
                symbol=stock["tradingsymbol"],
                price=tick.get("last_price", 0),
                change=tick.get("change", 0),
                change_percent=tick.get("change_percent", 0),
                volume=tick.get("volume", 0),
                signal=apply_trading_logic_with_direction(indicators[stock["instrument_token"]], historical_data[stock["instrument_token"]]),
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
    print("KiteTicker connected!")
    # Subscribe to all instrument tokens from buy_stocks_list and sell_stocks_list
    tokens = [stock["instrument_token"] for stock in buy_stocks_list + sell_stocks_list]
    ws.subscribe(tokens)
    ws.set_mode(ws.MODE_FULL, tokens)

def on_close(ws, code, reason):
    """On connection close callback."""
    print(f"KiteTicker connection closed: {reason}")

def on_error(ws, code, reason):
    """On connection error callback."""
    print(f"KiteTicker error: {code} - {reason}")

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
        
        # Connect in a separate thread
        import threading
        ticker_thread = threading.Thread(target=kws.connect, kwargs={"threaded": True})
        ticker_thread.daemon = True
        ticker_thread.start()
        print("KiteTicker thread started")
    else:
        print("Mock mode: KiteTicker disabled")

@app.websocket("/ws/live")
async def websocket_live_data(websocket: WebSocket):
    await manager.connect(websocket)
    try:
        # Send initial stock data
        signals = get_stock_signals()
        await websocket.send_json({
            "type": "initial_data",
            "data": signals.model_dump()
        })
        
        # Keep connection alive and handle incoming messages
        while True:
            data = await websocket.receive_text()
            # Handle any incoming messages if needed
    except WebSocketDisconnect:
        manager.disconnect(websocket)

@app.websocket("/ws/signals")
async def websocket_signals(websocket: WebSocket):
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
                        signal = apply_trading_logic_with_direction(latest, df)
                        
                        live_update = LiveStockUpdate(
                            symbol=stock["tradingsymbol"],
                            price=latest["close"],
                            change=latest.get("change", 0),
                            change_percent=latest.get("change_percent", 0),
                            volume=latest.get("volume", 0),
                            signal=signal,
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
    uvicorn.run(app, host="127.0.0.1", port=8000)
