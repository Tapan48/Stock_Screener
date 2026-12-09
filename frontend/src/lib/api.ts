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

// The app's own password login (APP_PASSWORD) is missing or expired: not the Kite connection.
export class LoginRequired extends Error {}

async function failure(response: Response): Promise<Error> {
  const body = await response.json().catch(() => null);
  const message = typeof body?.detail === "string" ? body.detail : `Request failed (${response.status})`;
  if (response.status === 401 && body?.login_required) {
    // Any page whose session runs out goes to the login page.
    if (typeof window !== "undefined" && window.location.pathname !== "/login") window.location.assign("/login");
    return new LoginRequired(message);
  }
  return new Error(message);
}
// credentials: "include" sends the login cookie to the API on port 8000.
async function request<T>(path: string, signal?: AbortSignal): Promise<T> {
  const response = await fetch(`${apiBaseUrl()}${path}`, { signal, credentials: "include" });
  if (!response.ok) throw await failure(response);
  return response.json();
}
async function send(path: string, method: "POST" | "DELETE", body?: unknown): Promise<void> {
  const response = await fetch(`${apiBaseUrl()}${path}`, {
    method,
    credentials: "include",
    headers: body === undefined ? undefined : { "Content-Type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  if (!response.ok) throw await failure(response);
}

export interface AppSession {
  // False when no APP_PASSWORD is set: the dashboard is open.
  required: boolean;
  authenticated: boolean;
  // Who is logged in, e.g. "mom", when login is on.
  user?: string | null;
  // Several people (APP_USERS) share the app, each with their own portfolio: log in with a name.
  multi_user?: boolean;
}
export function fetchSession(signal?: AbortSignal): Promise<AppSession> {
  return request("/api/app-auth/session", signal);
}
export async function login(password: string, username = ""): Promise<void> {
  const response = await fetch(`${apiBaseUrl()}/api/app-auth/login`, {
    method: "POST",
    credentials: "include",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ username, password }),
  });
  if (!response.ok) {
    const body = await response.json().catch(() => null);
    throw new Error(typeof body?.detail === "string" ? body.detail : `Login failed (${response.status})`);
  }
}
export function logout(): Promise<void> {
  return send("/api/app-auth/logout", "POST");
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
