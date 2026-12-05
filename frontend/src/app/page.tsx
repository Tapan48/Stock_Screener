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
import { Signal, StockData, StockSignals, StockSource, fetchStockSignals } from "@/lib/api";
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group";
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

  const allStocks = [
    ...stockSignals.buy_signals,
    ...stockSignals.sell_signals,
    ...stockSignals.hold_signals,
  ];
  const showTables = !loading && !loadError;

  return (
    <main className="container mx-auto p-4 space-y-4">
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
              <div className="bg-yellow-50 border border-yellow-200 text-yellow-800 rounded-md p-4">
                <p className="text-sm">{connectionError}</p>
              </div>
            )}
            {showTables && (
              <p className="text-sm text-gray-600">
                Holdings come from your Kite account and are checked for SELL signals.
                Watchlist stocks you don&apos;t own yet are checked for BUY signals.
              </p>
            )}
          </div>
        </CardContent>
      </Card>
      {showTables && SECTIONS.map((section) => (
        <StockSection
          key={section.source}
          section={section}
          stocks={allStocks.filter((stock) => stock.source === section.source)}
        />
      ))}
    </main>
  );
}

type Label = "SELL" | "HOLD" | "Add more" | "BUY" | "Wait";
type Section = {
  source: StockSource;
  title: string;
  empty: string;
  // The signal rules are the same for every stock; each section words them for its own context.
  labels: Record<Signal, Label>;
  order: Label[];
  showPosition?: boolean;
};

type Position = { qty: number; avg: number; invested: number; value: number; pnl: number; pnlPercent: number; day: number | null };

// P&L uses the live `close`, so it moves with every price tick.
function getPosition(stock: StockData): Position | null {
  const qty = stock.quantity;
  const avg = stock.average_price;
  if (!qty || !avg) return null;
  const invested = qty * avg;
  const value = qty * stock.close;
  const day = stock.previous_close ? qty * (stock.close - stock.previous_close) : null;
  return { qty, avg, invested, value, pnl: value - invested, pnlPercent: ((value - invested) / invested) * 100, day };
}

const inr = (value: number) =>
  `₹${value.toLocaleString("en-IN", { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;
const signedInr = (value: number) => `${value >= 0 ? "+" : "-"}${inr(Math.abs(value))}`;
const pnlClass = (value: number) => (value >= 0 ? "text-green-700" : "text-red-600");

function PositionSummary({ positions }: { positions: Position[] }) {
  const invested = positions.reduce((sum, p) => sum + p.invested, 0);
  const value = positions.reduce((sum, p) => sum + p.value, 0);
  const pnl = value - invested;
  const days = positions.flatMap((p) => (p.day === null ? [] : [p.day]));
  const day = days.reduce((sum, d) => sum + d, 0);
  const items = [
    { label: "Invested", value: inr(invested) },
    { label: "Current value", value: inr(value) },
    { label: "Total P&L", value: `${signedInr(pnl)} (${invested ? ((pnl / invested) * 100).toFixed(2) : "0.00"}%)`, tone: pnlClass(pnl) },
    { label: "Today's P&L", value: days.length ? signedInr(day) : "—", tone: days.length ? pnlClass(day) : "" },
  ];
  return (
    <dl className="grid grid-cols-2 md:grid-cols-4 gap-4 mb-4">
      {items.map((item) => (
        <div key={item.label} className="rounded-md border p-3">
          <dt className="text-sm text-gray-500">{item.label}</dt>
          <dd className={`text-lg font-semibold ${item.tone ?? ""}`}>{item.value}</dd>
        </div>
      ))}
    </dl>
  );
}

const SECTIONS: Section[] = [
  {
    source: "holding",
    title: "My holdings",
    empty: "No holdings found.",
    labels: { SELL: "SELL", HOLD: "HOLD", BUY: "Add more" },
    order: ["SELL", "Add more", "HOLD"],
    showPosition: true,
  },
  {
    source: "watchlist",
    title: "Watchlist",
    empty: "No watchlist stocks.",
    // You can't sell a stock you don't own, so SELL here just means "not yet".
    labels: { BUY: "BUY", HOLD: "Wait", SELL: "Wait" },
    order: ["BUY", "Wait"],
  },
];

function badgeVariant(label: Label) {
  if (label === "SELL") return "destructive";
  if (label === "BUY" || label === "Add more") return "default";
  return "secondary";
}

function StockSection({ section, stocks }: { section: Section; stocks: StockData[] }) {
  const [filter, setFilter] = useState("all");
  const rows = stocks
    .map((stock) => ({ stock, label: section.labels[stock.signal] }))
    .sort((a, b) => section.order.indexOf(a.label) - section.order.indexOf(b.label) || a.stock.symbol.localeCompare(b.stock.symbol));
  const visible = filter === "all" ? rows : rows.filter((row) => row.label === filter);
  const count = (label: Label) => rows.filter((row) => row.label === label).length;
  const itemClass = "px-4 py-2 data-[state=on]:bg-blue-100 data-[state=on]:text-blue-800";

  return (
    <Card>
      <CardHeader className="flex flex-row flex-wrap items-center justify-between gap-2 space-y-0 pb-2">
        <h2 className="text-xl font-semibold">{section.title} ({stocks.length})</h2>
        <ToggleGroup
          type="single"
          value={filter}
          onValueChange={(value) => value && setFilter(value)}
          aria-label={`Filter ${section.title}`}
        >
          <ToggleGroupItem value="all" className={itemClass}>All ({rows.length})</ToggleGroupItem>
          {section.order.map((label) => (
            <ToggleGroupItem key={label} value={label} className={itemClass}>
              {label} ({count(label)})
            </ToggleGroupItem>
          ))}
        </ToggleGroup>
      </CardHeader>
      <CardContent>
        {section.showPosition && (
          <PositionSummary positions={stocks.flatMap((stock) => getPosition(stock) ?? [])} />
        )}
        <div className="rounded-md border overflow-x-auto">
          <Table>
            <TableHeader>
              <TableRow>
                <TableHead>Symbol</TableHead>
                <TableHead>Signal</TableHead>
                <TableHead>Price</TableHead>
                {section.showPosition && (
                  <>
                    <TableHead>Qty</TableHead>
                    <TableHead>Avg cost</TableHead>
                    <TableHead>P&amp;L</TableHead>
                  </>
                )}
                <TableHead>Volume</TableHead>
                <TableHead>RSI</TableHead>
                <TableHead>MA44</TableHead>
                <TableHead>BB Upper</TableHead>
                <TableHead>BB Lower</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {visible.length === 0 && (
                <TableRow>
                  <TableCell colSpan={section.showPosition ? 11 : 8} className="text-center">
                    {rows.length === 0 ? section.empty : "No stocks match this filter."}
                  </TableCell>
                </TableRow>
              )}
              {visible.map(({ stock, label }) => (
                <TableRow key={stock.symbol} className="hover:bg-gray-50">
                  <TableCell className="font-medium">
                    <Link href={`/stock/${stock.symbol}`} className="text-blue-700 underline">{stock.symbol}</Link>
                  </TableCell>
                  <TableCell>
                    <Badge variant={badgeVariant(label)}>{label}</Badge>
                  </TableCell>
                  <TableCell>₹{(stock.close || 0).toLocaleString("en-IN")}</TableCell>
                  {section.showPosition && <PositionCells position={getPosition(stock)} />}
                  <TableCell>{(stock.volume || 0).toLocaleString("en-IN")}</TableCell>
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
                  <TableCell>₹{(stock.indicators?.ma_44 || 0).toLocaleString("en-IN")}</TableCell>
                  <TableCell>₹{(stock.indicators?.bb_upper || 0).toLocaleString("en-IN")}</TableCell>
                  <TableCell>₹{(stock.indicators?.bb_lower || 0).toLocaleString("en-IN")}</TableCell>
                </TableRow>
              ))}
            </TableBody>
          </Table>
        </div>
      </CardContent>
    </Card>
  );
}

function PositionCells({ position }: { position: Position | null }) {
  if (!position) {
    return (
      <>
        <TableCell>—</TableCell>
        <TableCell>—</TableCell>
        <TableCell>—</TableCell>
      </>
    );
  }
  return (
    <>
      <TableCell>{position.qty.toLocaleString("en-IN")}</TableCell>
      <TableCell>{inr(position.avg)}</TableCell>
      <TableCell className={pnlClass(position.pnl)}>
        <div>{signedInr(position.pnl)}</div>
        <div className="text-xs">{position.pnlPercent >= 0 ? "+" : ""}{position.pnlPercent.toFixed(2)}%</div>
      </TableCell>
    </>
  );
}
