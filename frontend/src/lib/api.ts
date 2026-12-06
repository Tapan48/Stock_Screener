// Without NEXT_PUBLIC_API_URL, the API is port 8000 on whatever host served this page, so a
// phone that opens the dashboard at http://<Mac's Wi-Fi IP>:3000 calls the Mac, not itself.
export function apiBaseUrl(): string {
  const configured = process.env.NEXT_PUBLIC_API_URL;
  if (configured) return configured.replace(/\/$/, "");
  if (typeof window === "undefined") return "http://localhost:8000";
  return `${window.location.protocol}//${window.location.hostname}:8000`;
}
export function wsBaseUrl(): string {
  return apiBaseUrl().replace(/^http/, "ws");
}

export type DataMode = "mock" | "live";
export type Signal = "BUY" | "SELL" | "HOLD";
export type StockSource = "holding" | "watchlist";
export type Direction = "ASCENDING" | "DESCENDING" | "CONSTANT" | "INSUFFICIENT_DATA";
export interface IndicatorValues {
  rsi: number;
  ma_44: number;
  bb_upper: number;
  bb_lower: number;
}
export interface StockData {
  symbol: string;
  name: string;
  close: number;
  change: number;
  change_percent: number;
  volume: number;
  timestamp: string;
  signal: Signal;
  // Plain-English rule behind the signal, e.g. "Breakdown: price below lower Bollinger band…".
  reason: string;
  source: StockSource;
  // Holdings only.
  quantity?: number | null;
  average_price?: number | null;
  previous_close?: number | null;
  indicators: IndicatorValues & {
    rsi_direction: Direction;
    ma_44_direction: Direction;
    bb_upper_direction: Direction;
    bb_lower_direction: Direction;
  };
}
export interface StockSignals {
  data_mode: DataMode;
  buy_signals: StockData[];
  sell_signals: StockData[];
  hold_signals: StockData[];
}
export interface HistoricalDataPoint {
  date: string;
  open: number;
  high: number;
  low: number;
  close: number;
  change: number | null;
  change_percent: number | null;
  volume: number;
  indicators: { [K in keyof IndicatorValues]: number | null };
}
export interface HistoricalDataResponse {
  symbol: string;
  days: number;
  data_mode: DataMode;
  history: HistoricalDataPoint[];
}

async function failure(response: Response): Promise<Error> {
  const body = await response.json().catch(() => null);
  return new Error(typeof body?.detail === "string" ? body.detail : `Request failed (${response.status})`);
}
async function request<T>(path: string, signal?: AbortSignal): Promise<T> {
  const response = await fetch(`${apiBaseUrl()}${path}`, { signal });
  if (!response.ok) throw await failure(response);
  return response.json();
}
async function send(path: string, method: "POST" | "DELETE", body?: unknown): Promise<void> {
  const response = await fetch(`${apiBaseUrl()}${path}`, {
    method,
    headers: body === undefined ? undefined : { "Content-Type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  if (!response.ok) throw await failure(response);
}

export interface InstrumentMatch {
  tradingsymbol: string;
  name: string;
}
export function searchInstruments(query: string, signal?: AbortSignal): Promise<{ results: InstrumentMatch[] }> {
  return request(`/api/watchlist/search?q=${encodeURIComponent(query)}`, signal);
}
export function addToWatchlist(symbol: string): Promise<void> {
  return send("/api/watchlist", "POST", { symbol });
}
export function removeFromWatchlist(symbol: string): Promise<void> {
  return send(`/api/watchlist/${encodeURIComponent(symbol)}`, "DELETE");
}
export function fetchStockSignals(signal?: AbortSignal): Promise<StockSignals> {
  return request("/api/stocks/signals", signal);
}
export function fetchStockHistory(symbol: string, days: number, signal?: AbortSignal): Promise<HistoricalDataResponse> {
  return request(`/api/stocks/${encodeURIComponent(symbol)}/history?days=${days}`, signal);
}

export interface KiteStatus {
  data_mode: DataMode;
  status: "mock" | "disconnected" | "connected" | "expired" | "not_configured" | "error";
  connected: boolean;
  can_connect: boolean;
  data_ready: boolean;
  data_error: boolean;
  expires_at: string | null;
  login_url: string;
}

export function fetchKiteStatus(signal?: AbortSignal): Promise<KiteStatus> {
  return request("/api/auth/kite/status", signal);
}
