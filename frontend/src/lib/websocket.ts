import { DataMode, KiteStatus, Signal, StockSignals, WS_BASE_URL } from "./api";

export interface StockUpdate {
  symbol: string;
  price: number;
  volume: number;
  timestamp: string;
  signal: Signal;
  reason?: string | null;
}
export type StockMessage =
  | { type: "auth_status"; data: KiteStatus }
  | { type: "initial_data"; data: StockSignals }
  | { type: "tick_update"; data: StockUpdate; data_mode: DataMode }
  | { type: "live_updates"; data: StockUpdate[]; data_mode: DataMode };

export class WebSocketManager {
  private socket: WebSocket | null = null;
  private retryTimer: ReturnType<typeof setTimeout> | null = null;
  private connectionTimer: ReturnType<typeof setTimeout> | null = null;
  private attempts = 0;
  private stopped = false;

  constructor(
    private onData: (data: StockMessage) => void,
    private onError: (message: string) => void,
  ) {}

  public connect() {
    if (this.stopped || this.socket) return;
    const socket = new WebSocket(`${WS_BASE_URL}/ws/live`);
    this.socket = socket;
    this.connectionTimer = setTimeout(() => socket.close(), 5000);
    socket.onopen = () => {
      this.clearConnectionTimer();
      this.attempts = 0;
      this.onError("");
    };
    socket.onmessage = (event) => {
      try {
        const message = JSON.parse(event.data);
        if (["initial_data", "tick_update", "live_updates", "auth_status"].includes(message.type)) {
          this.onData(message as StockMessage);
        }
      } catch {
        this.onError("Unable to read stock updates. Refresh to reconnect.");
      }
    };
    socket.onerror = () => this.onError("Stock update connection unavailable. Retrying…");
    socket.onclose = () => {
      this.clearConnectionTimer();
      this.socket = null;
      if (this.stopped) return;
      if (this.attempts >= 5) {
        this.onError("Unable to reconnect. Check the backend and refresh this page.");
        return;
      }
      this.onError("Stock update connection lost. Reconnecting…");
      this.retryTimer = setTimeout(() => {
        this.retryTimer = null;
        this.connect();
      }, 1000 * 2 ** this.attempts++);
    };
  }

  private clearConnectionTimer() {
    if (this.connectionTimer) clearTimeout(this.connectionTimer);
    this.connectionTimer = null;
  }

  public disconnect() {
    this.stopped = true;
    if (this.retryTimer) clearTimeout(this.retryTimer);
    this.clearConnectionTimer();
    if (this.socket) {
      this.socket.onopen = null;
      this.socket.onmessage = null;
      this.socket.onerror = null;
      this.socket.onclose = null;
      this.socket.close();
      this.socket = null;
    }
  }
}
