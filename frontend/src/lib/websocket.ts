export class WebSocketManager {
  private liveSocket: WebSocket | null = null;
  private reconnectAttempts = 0;
  private maxReconnectAttempts = 5;
  private reconnectInterval = 3000; // 3 seconds
  private isConnecting = false;
  private healthCheckInterval: NodeJS.Timeout | null = null;

  public onLiveDataUpdate: ((data: any) => void) | null = null;
  public onSystemStatusUpdate: ((status: any) => void) | null = null;
  public onConnectionError: ((error: string) => void) | null = null;

  constructor() {
    this.connectWithHealthCheck();
  }

  private async checkBackendHealth(): Promise<boolean> {
    try {
      const response = await fetch("http://localhost:8000/health");
      return response.ok;
    } catch (error) {
      console.warn("Backend health check failed:", error);
      return false;
    }
  }

  private async connectWithHealthCheck() {
    if (this.isConnecting) {
      return;
    }

    this.isConnecting = true;

    try {
      // Check if backend is available first
      const isHealthy = await this.checkBackendHealth();
      if (!isHealthy) {
        throw new Error("Backend server is not responding");
      }

      await this.connectLiveSocket();

      // Start periodic health checks
      if (this.healthCheckInterval) {
        clearInterval(this.healthCheckInterval);
      }
      this.healthCheckInterval = setInterval(async () => {
        const isHealthy = await this.checkBackendHealth();
        if (!isHealthy && this.liveSocket) {
          console.warn("Backend health check failed, reconnecting...");
          this.reconnect();
        }
      }, 30000); // Check every 30 seconds
    } catch (error) {
      const errorMessage =
        error instanceof Error ? error.message : "Failed to connect to backend";
      console.warn("Connection attempt failed:", errorMessage);

      if (this.onConnectionError) {
        this.onConnectionError(errorMessage);
      }

      // Try to reconnect if we haven't exceeded the limit
      if (this.reconnectAttempts < this.maxReconnectAttempts) {
        const delay =
          this.reconnectInterval * Math.pow(2, this.reconnectAttempts);
        console.log(
          `Attempting to reconnect in ${delay / 1000} seconds... (${
            this.reconnectAttempts + 1
          }/${this.maxReconnectAttempts})`
        );

        setTimeout(() => {
          this.reconnectAttempts++;
          this.connectWithHealthCheck();
        }, delay);
      } else {
        console.error("Max reconnection attempts reached");
      }
    } finally {
      this.isConnecting = false;
    }
  }

  private async connectLiveSocket(): Promise<void> {
    return new Promise((resolve, reject) => {
      try {
        this.liveSocket = new WebSocket("ws://localhost:8000/ws/live");

        this.liveSocket.onopen = () => {
          console.log("WebSocket connected successfully");
          this.reconnectAttempts = 0;
          if (this.onConnectionError) {
            this.onConnectionError(""); // Clear any error message
          }
          resolve();
        };

        this.liveSocket.onmessage = (event) => {
          try {
            const data = JSON.parse(event.data);
            switch (data.type) {
              case "connection":
                console.log("Live data connection:", data.message);
                break;
              case "tick_update":
              case "initial_data":
              case "live_updates":
                if (this.onLiveDataUpdate) {
                  this.onLiveDataUpdate(data);
                }
                break;
              case "system_status":
                if (this.onSystemStatusUpdate) {
                  this.onSystemStatusUpdate(data.data);
                }
                break;
              case "pong":
                break;
              default:
                console.log("Unknown message type:", data.type);
            }
          } catch (error) {
            console.warn("Error parsing WebSocket message:", error);
          }
        };

        this.liveSocket.onclose = (event) => {
          const reason = event.reason || "Connection closed";
          console.warn("WebSocket connection closed:", reason);
          this.reconnect();
        };

        this.liveSocket.onerror = () => {
          const error = "WebSocket connection failed";
          console.warn(error);
          reject(new Error(error));
        };

        // Set a connection timeout
        setTimeout(() => {
          if (this.liveSocket?.readyState !== WebSocket.OPEN) {
            reject(new Error("WebSocket connection timeout"));
          }
        }, 5000);
      } catch (error) {
        reject(error);
      }
    });
  }

  private reconnect() {
    if (this.reconnectAttempts < this.maxReconnectAttempts) {
      const delay =
        this.reconnectInterval * Math.pow(2, this.reconnectAttempts);
      console.log(
        `Reconnecting in ${delay / 1000} seconds... (${
          this.reconnectAttempts + 1
        }/${this.maxReconnectAttempts})`
      );

      if (this.onConnectionError) {
        this.onConnectionError(
          `Connection lost. Reconnecting... (${this.reconnectAttempts + 1}/${
            this.maxReconnectAttempts
          })`
        );
      }

      setTimeout(() => {
        this.reconnectAttempts++;
        this.connectWithHealthCheck();
      }, delay);
    } else {
      const error =
        "Max WebSocket reconnect attempts reached. Please refresh the page.";
      console.error(error);
      if (this.onConnectionError) {
        this.onConnectionError(error);
      }
    }
  }

  public disconnect() {
    if (this.healthCheckInterval) {
      clearInterval(this.healthCheckInterval);
      this.healthCheckInterval = null;
    }

    if (this.liveSocket) {
      this.liveSocket.close();
      this.liveSocket = null;
    }
  }
}
