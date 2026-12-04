"use client";

import { Badge } from "@/components/ui/badge";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group";
import { StockSignals, fetchStockSignals } from "@/lib/api";
import { WebSocketManager } from "@/lib/websocket";
import { Minus, TrendingDown, TrendingUp } from "lucide-react";
import { useRouter } from "next/navigation";
import { useCallback, useEffect, useState } from "react";

interface StockUpdate {
  symbol: string;
  price?: number;
  last_price?: number;
  volume?: number;
  timestamp?: string;
  signal?: string;
}

export default function Home() {
  const router = useRouter();
  const [stockSignals, setStockSignals] = useState<StockSignals>({
    buy_signals: [],
    sell_signals: [],
    hold_signals: [],
  });
  const [selectedSignal, setSelectedSignal] = useState<string>("all");
  const [lastUpdate, setLastUpdate] = useState<string>("");
  const [connectionError, setConnectionError] = useState<string>("");
  const [wsManager] = useState(() => new WebSocketManager());

  useEffect(() => {
    const loadStockSignals = async () => {
      try {
        const signals = await fetchStockSignals();
        setStockSignals(signals);
      } catch (error) {
        console.error("Failed to fetch stock signals:", error);
      }
    };

    loadStockSignals();

    wsManager.onLiveDataUpdate = (data) => handleLiveDataUpdate(data);
    wsManager.onSystemStatusUpdate = (status) =>
      console.log("System status:", status);
    wsManager.onConnectionError = (error) => setConnectionError(error);

    return () => {
      wsManager.disconnect();
    };
  }, [wsManager]);

  const handleLiveDataUpdate = useCallback((data: any) => {
    const now = new Date().toLocaleTimeString();

    if (data.type === "initial_data") {
      console.log(`[${now}] 📊 Received initial data`);
      setStockSignals(data.data);
      return;
    }

    if (data.type === "tick_update" && data.data) {
      const tickData = data.data;
      console.log(`[${now}] 🔄 Tick Update:`, {
        symbol: tickData.symbol,
        price: tickData.price || tickData.last_price,
        volume: tickData.volume,
      });

      // Update state for single tick
      setStockSignals((prevSignals) => {
        const newSignals = { ...prevSignals };
        let updated = false;

        ["buy_signals", "sell_signals", "hold_signals"].forEach(
          (signalType) => {
            const signals = newSignals[signalType as keyof StockSignals];
            if (!signals) return;

            const stockIndex = signals.findIndex(
              (s) => s.symbol === tickData.symbol
            );
            if (stockIndex !== -1) {
              const currentStock = signals[stockIndex];
              console.log(
                `Updating ${currentStock.symbol} with new price: ${
                  tickData.price || tickData.last_price
                }`
              );

              signals[stockIndex] = {
                ...currentStock,
                close:
                  tickData.price || tickData.last_price || currentStock.close,
                volume: tickData.volume || currentStock.volume,
                timestamp: tickData.timestamp || new Date().toISOString(),
                signal: tickData.signal || currentStock.signal,
                indicators: currentStock.indicators,
              };
              updated = true;
            }
          }
        );

        return updated ? newSignals : prevSignals;
      });
    }

    if (data.type === "live_updates" && data.data) {
      const updates = Array.isArray(data.data) ? data.data : [data.data];
      console.log(
        `[${now}] 📊 Batch Update - ${updates.length} stocks:`,
        updates.map((stock: StockUpdate) => ({
          symbol: stock.symbol,
          price: stock.price || stock.last_price,
          volume: stock.volume,
        }))
      );

      // Update state for batch updates
      setStockSignals((prevSignals) => {
        const newSignals = { ...prevSignals };
        let updated = false;

        ["buy_signals", "sell_signals", "hold_signals"].forEach(
          (signalType) => {
            if (!newSignals[signalType as keyof StockSignals]) return;

            const signals = newSignals[signalType as keyof StockSignals];
            if (!signals) return;

            // Process each update in the batch
            updates.forEach((update: StockUpdate) => {
              const stockIndex = signals.findIndex(
                (s) => s.symbol === update.symbol
              );
              if (stockIndex !== -1) {
                const currentStock = signals[stockIndex];
                console.log(
                  `Updating ${currentStock.symbol} with new price: ${
                    update.price || update.last_price
                  }`
                );

                signals[stockIndex] = {
                  ...currentStock,
                  close:
                    update.price || update.last_price || currentStock.close,
                  volume: update.volume || currentStock.volume,
                  timestamp: update.timestamp || new Date().toISOString(),
                  signal: (update.signal || currentStock.signal) as "BUY" | "SELL" | "HOLD",
                  indicators: currentStock.indicators,
                };
                updated = true;
              }
            });
          }
        );

        return updated ? newSignals : prevSignals;
      });

      setLastUpdate(new Date().toLocaleTimeString());
    }
  }, []);

  const getDisplayStocks = () => {
    switch (selectedSignal) {
      case "buy":
        return stockSignals.buy_signals;
      case "sell":
        return stockSignals.sell_signals;
      case "hold":
        return stockSignals.hold_signals;
      default:
        return [
          ...stockSignals.buy_signals,
          ...stockSignals.sell_signals,
          ...stockSignals.hold_signals,
        ];
    }
  };

  const handleRowClick = (symbol: string) => {
    router.push(`/stock/${symbol}`);
  };

  return (
    <main className="container mx-auto p-4">
      <Card>
        <CardHeader className="flex flex-row items-center justify-between space-y-0 pb-2">
          <CardTitle className="text-2xl font-bold">Stock Signals</CardTitle>
          <div className="text-sm text-gray-500">
            Last update: {lastUpdate || "N/A"}
          </div>
        </CardHeader>
        <CardContent>
          <div className="space-y-4">
            {connectionError && (
              <div className="bg-yellow-50 border border-yellow-200 text-yellow-800 rounded-md p-4 mb-4">
                <p className="text-sm">{connectionError}</p>
              </div>
            )}
            <div className="flex justify-between items-center">
              <ToggleGroup
                type="single"
                value={selectedSignal}
                onValueChange={setSelectedSignal}
              >
                <ToggleGroupItem
                  value="buy"
                  className="px-6 py-2 data-[state=on]:bg-blue-100 data-[state=on]:text-blue-800"
                >
                  <TrendingUp className="w-4 h-4 mr-2 group-data-[state=on]:text-blue-800" />
                  Buy Signals ({stockSignals.buy_signals?.length || 0})
                </ToggleGroupItem>
                <ToggleGroupItem
                  value="sell"
                  className="px-6 py-2 data-[state=on]:bg-blue-100 data-[state=on]:text-blue-800"
                >
                  <TrendingDown className="w-4 h-4 mr-2 group-data-[state=on]:text-blue-800" />
                  Sell Signals ({stockSignals.sell_signals?.length || 0})
                </ToggleGroupItem>
                <ToggleGroupItem
                  value="hold"
                  className="px-6 py-2 data-[state=on]:bg-blue-100 data-[state=on]:text-blue-800"
                >
                  <Minus className="w-4 h-4 mr-2 group-data-[state=on]:text-blue-800" />
                  Hold Signals ({stockSignals.hold_signals?.length || 0})
                </ToggleGroupItem>
                <ToggleGroupItem
                  value="all"
                  className="px-6 py-2 data-[state=on]:bg-blue-100 data-[state=on]:text-blue-800"
                >
                  <TrendingUp className="w-4 h-4 mr-2 group-data-[state=on]:text-blue-800" />
                  All Signals (
                  {(stockSignals.buy_signals?.length || 0) +
                    (stockSignals.sell_signals?.length || 0) +
                    (stockSignals.hold_signals?.length || 0)}
                  )
                </ToggleGroupItem>
              </ToggleGroup>
            </div>
            <div className="rounded-md border overflow-x-auto">
              <Table>
                <TableHeader>
                  <TableRow>
                    <TableHead>Symbol</TableHead>
                    <TableHead>Signal</TableHead>
                    <TableHead>Price</TableHead>
                    <TableHead>Volume</TableHead>
                    <TableHead>RSI</TableHead>
                    <TableHead>MA44</TableHead>
                    <TableHead>BB Upper</TableHead>
                    <TableHead>BB Lower</TableHead>
                  </TableRow>
                </TableHeader>
                <TableBody>
                  {getDisplayStocks().map((stock) => (
                    <TableRow
                      key={stock.symbol}
                      className="cursor-pointer hover:bg-gray-50"
                      onClick={() => handleRowClick(stock.symbol)}
                    >
                      <TableCell className="font-medium">
                        {stock.symbol}
                      </TableCell>
                      <TableCell>
                        <Badge
                          variant={
                            stock.signal === "BUY"
                              ? "default"
                              : stock.signal === "SELL"
                              ? "destructive"
                              : "secondary"
                          }
                        >
                          {stock.signal}
                        </Badge>
                      </TableCell>
                      <TableCell>
                        ₹{(stock.close || 0).toLocaleString("en-IN")}
                      </TableCell>
                      <TableCell>
                        {(stock.volume || 0).toLocaleString("en-IN")}
                      </TableCell>
                      <TableCell>
                        <div className="flex items-center space-x-1">
                          <span>{(stock.indicators?.rsi || 0).toFixed(1)}</span>
                          {stock.indicators?.rsi_direction === "up" ? (
                            <TrendingUp className="w-4 h-4 text-green-500" />
                          ) : (
                            <TrendingDown className="w-4 h-4 text-red-500" />
                          )}
                        </div>
                      </TableCell>
                      <TableCell>
                        ₹
                        {(stock.indicators?.ma_44 || 0).toLocaleString("en-IN")}
                      </TableCell>
                      <TableCell>
                        ₹
                        {(stock.indicators?.bb_upper || 0).toLocaleString(
                          "en-IN"
                        )}
                      </TableCell>
                      <TableCell>
                        ₹
                        {(stock.indicators?.bb_lower || 0).toLocaleString(
                          "en-IN"
                        )}
                      </TableCell>
                    </TableRow>
                  ))}
                </TableBody>
              </Table>
            </div>
          </div>
        </CardContent>
      </Card>
    </main>
  );
}
