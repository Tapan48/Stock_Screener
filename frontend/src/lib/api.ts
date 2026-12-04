const API_BASE_URL = "http://localhost:8000";

export interface StockData {
  symbol: string;
  instrument_token: number;
  close: number;
  change: number;
  change_percent: number;
  volume: number;
  timestamp: string;
  signal: "BUY" | "SELL" | "HOLD";
  indicators: {
    rsi: number;
    ma_44: number;
    bb_upper: number;
    bb_lower: number;
    rsi_direction: "up" | "down" | "neutral";
    ma_44_direction: "up" | "down" | "neutral";
    bb_upper_direction: "up" | "down" | "neutral";
    bb_lower_direction: "up" | "down" | "neutral";
  };
}

export interface StockSignals {
  buy_signals: StockData[];
  sell_signals: StockData[];
  hold_signals: StockData[];
}

export interface HistoricalDataPoint {
  date: string;
  open: string;
  high: string;
  low: string;
  close: string;
  volume: number;
  indicators?: {
    rsi: number;
    ma_44: number;
    bb_upper: number;
    bb_lower: number;
    rsi_direction: "up" | "down" | "neutral";
    ma_44_direction: "up" | "down" | "neutral";
    bb_upper_direction: "up" | "down" | "neutral";
    bb_lower_direction: "up" | "down" | "neutral";
  };
}

export interface HistoricalDataResponse {
  symbol: string;
  days: number;
  history: HistoricalDataPoint[];
}

export async function fetchStockSignals(): Promise<StockSignals> {
  try {
    const response = await fetch(`${API_BASE_URL}/api/stocks/signals`);
    if (!response.ok) {
      const errorData = await response.json();
      throw new Error(errorData.detail || "Failed to fetch stock signals");
    }
    return response.json();
  } catch (error) {
    console.error("Error fetching stock signals:", error);
    throw error;
  }
}

export async function fetchStockHistory(
  symbol: string,
  days: number
): Promise<HistoricalDataResponse> {
  try {
    console.log(`API: Fetching history for ${symbol} for ${days} days`);
    const response = await fetch(
      `${API_BASE_URL}/api/stocks/${symbol}/history?days=${days}`
    );
    if (!response.ok) {
      const errorData = await response.json();
      throw new Error(errorData.detail || "Failed to fetch stock history");
    }
    const data = await response.json();
    console.log("Received historical data:", data);
    return data;
  } catch (error) {
    console.error("Error fetching stock history:", error);
    throw error;
  }
}

export async function healthCheck(): Promise<boolean> {
  try {
    const response = await fetch(`${API_BASE_URL}/health`);
    return response.ok;
  } catch (error) {
    console.error("Health check failed:", error);
    return false;
  }
}
