export const API_BASE_URL = (
  process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000"
).replace(/\/$/, "");
export const WS_BASE_URL = API_BASE_URL.replace(/^http/, "ws");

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

async function request<T>(path: string, signal?: AbortSignal): Promise<T> {
  const response = await fetch(`${API_BASE_URL}${path}`, { signal });
  if (!response.ok) {
    const body = await response.json().catch(() => null);
    throw new Error(typeof body?.detail === "string" ? body.detail : `Request failed (${response.status})`);
  }
  return response.json();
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
