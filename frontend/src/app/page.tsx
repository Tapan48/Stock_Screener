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
import { useKiteStatusUpdate } from "@/components/kite-connection";
import { DataModeNotice } from "@/components/data-mode-notice";
import Link from "next/link";
import { WebSocketManager } from "@/lib/websocket";
import { Minus, TrendingDown, TrendingUp } from "lucide-react";
import { useEffect, useState } from "react";

export default function Home() {
  const updateKiteStatus = useKiteStatusUpdate();
  const [stockSignals, setStockSignals] = useState<StockSignals>({
    data_mode: "mock", buy_signals: [], sell_signals: [], hold_signals: [],
  });
  const [selectedSignal, setSelectedSignal] = useState("all");
  const [lastUpdate, setLastUpdate] = useState("");
  const [loading, setLoading] = useState(true);
  const [loadError, setLoadError] = useState("");
  const [connectionError, setConnectionError] = useState("");

  useEffect(() => {
    const controller = new AbortController();
    const showSignals = (signals: StockSignals) => {
      setStockSignals(signals);
      setLoading(false);
      setLoadError("");
      setLastUpdate(new Date().toLocaleTimeString());
    };
    // Start the socket after the HTTP snapshot so an older fetch cannot overwrite ticks.
    const manager = new WebSocketManager((message) => {
      if (message.type === "auth_status") {
        updateKiteStatus(message.data);
        return;
      }
      if (message.type === "initial_data") {
        showSignals(message.data);
        return;
      }
      const updates = message.type === "tick_update" ? [message.data] : message.data;
      setStockSignals((previous) => {
        const stocks = [...previous.buy_signals, ...previous.sell_signals, ...previous.hold_signals].map((stock) => {
          const update = updates.find((item) => item.symbol === stock.symbol);
          return update ? { ...stock, close: update.price, volume: update.volume, timestamp: update.timestamp, signal: update.signal } : stock;
        });
        return {
          data_mode: message.data_mode,
          buy_signals: stocks.filter((stock) => stock.signal === "BUY"),
          sell_signals: stocks.filter((stock) => stock.signal === "SELL"),
          hold_signals: stocks.filter((stock) => stock.signal === "HOLD"),
        };
      });
      setLastUpdate(new Date().toLocaleTimeString());
    }, setConnectionError);
    fetchStockSignals(controller.signal).then(showSignals).catch(() => {
      if (!controller.signal.aborted) {
        setLoadError("Unable to load stocks. Check that the backend is running on port 8000, then refresh.");
        setLoading(false);
      }
    }).finally(() => {
      if (!controller.signal.aborted) manager.connect();
    });
    return () => {
      controller.abort();
      manager.disconnect();
    };
  }, [updateKiteStatus]);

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
            {lastUpdate && <DataModeNotice mode={stockSignals.data_mode} />}
            {loading && <p role="status">Loading stock signals…</p>}
            {loadError && <p role="alert" className="text-red-600">{loadError}</p>}
            {connectionError && (
              <div className="bg-yellow-50 border border-yellow-200 text-yellow-800 rounded-md p-4 mb-4">
                <p className="text-sm">{connectionError}</p>
              </div>
            )}
            <div className="flex justify-between items-center">
              <ToggleGroup
                type="single"
                value={selectedSignal}
                onValueChange={(value) => value && setSelectedSignal(value)}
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
                  {!loading && !loadError && getDisplayStocks().length === 0 && (
                    <TableRow><TableCell colSpan={8} className="text-center">No stocks match this signal.</TableCell></TableRow>
                  )}
                  {getDisplayStocks().map((stock) => (
                    <TableRow
                      key={stock.symbol}
                      className="cursor-pointer hover:bg-gray-50"
                    >
                      <TableCell className="font-medium">
                        <Link href={`/stock/${stock.symbol}`} className="text-blue-700 underline">{stock.symbol}</Link>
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
                          {stock.indicators?.rsi_direction === "ASCENDING" ? (
                            <TrendingUp className="w-4 h-4 text-green-500" />
                          ) : stock.indicators?.rsi_direction === "DESCENDING" ? (
                            <TrendingDown className="w-4 h-4 text-red-500" />
                          ) : <Minus className="w-4 h-4 text-gray-500" />}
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
