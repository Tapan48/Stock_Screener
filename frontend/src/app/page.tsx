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
import {
  InstrumentMatch, Signal, StockData, StockSignals, StockSource,
  addToWatchlist, fetchStockSignals, removeFromWatchlist, searchInstruments,
} from "@/lib/api";
import { Button } from "@/components/ui/button";
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group";
import { useKiteStatusUpdate } from "@/components/kite-connection";
import { DataModeNotice } from "@/components/data-mode-notice";
import { SignalAlert, SignalAlerts, chime } from "@/components/signal-alerts";
import Link from "next/link";
import { WebSocketManager } from "@/lib/websocket";
import { Minus, TrendingDown, TrendingUp, X } from "lucide-react";
import { FormEvent, useCallback, useEffect, useRef, useState } from "react";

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
          return update ? { ...stock, close: update.price, volume: update.volume, timestamp: update.timestamp, signal: update.signal, reason: update.reason ?? stock.reason } : stock;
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

  // Watchlist edits also arrive over the WebSocket; refetching keeps the page right if it is down.
  const refreshSignals = useCallback(async () => {
    const signals = await fetchStockSignals();
    setStockSignals(signals);
    setLastUpdate(new Date().toLocaleTimeString());
  }, []);

  const allStocks = [
    ...stockSignals.buy_signals,
    ...stockSignals.sell_signals,
    ...stockSignals.hold_signals,
  ];
  const showTables = !loading && !loadError;

  // Alert when a stock's signal turns into something to act on. The first load, newly added
  // stocks and changes back to HOLD/Wait don't alert.
  const [alerts, setAlerts] = useState<SignalAlert[]>([]);
  const seenLabels = useRef<Map<string, Label> | null>(null);
  useEffect(() => {
    const stocks = [...stockSignals.buy_signals, ...stockSignals.sell_signals, ...stockSignals.hold_signals];
    if (stocks.length === 0) return;
    const current = new Map(stocks.map((stock) => [stock.symbol, labelOf(stock)]));
    const before = seenLabels.current;
    seenLabels.current = current;
    if (!before) return;
    const time = new Date().toLocaleTimeString();
    const fresh = stocks.flatMap((stock) => {
      const was = before.get(stock.symbol);
      const label = labelOf(stock);
      if (was === undefined || was === label || !ALERT_LABELS.includes(label)) return [];
      const section = SECTIONS.find((item) => item.source === stock.source)!;
      return [{
        id: `${stock.symbol}-${Date.now()}`, symbol: stock.symbol, label, section: section.alertName,
        reason: stock.reason, price: stock.close, time,
      }];
    });
    if (fresh.length === 0) return;
    // Newest first; a stock keeps only its latest alert.
    setAlerts((previous) => [...fresh, ...previous.filter((alert) => !fresh.some((item) => item.symbol === alert.symbol))].slice(0, 5));
    chime();
  }, [stockSignals]);

  return (
    <main className="container mx-auto space-y-3 px-3 py-3 sm:space-y-4 sm:p-4">
      <Card>
        <CardHeader className="flex flex-row flex-wrap items-center justify-between gap-2 space-y-0 pb-2">
          <CardTitle className="text-xl font-bold sm:text-2xl">Stock Signals</CardTitle>
          <div className="text-sm text-muted-foreground">
            Last update: {lastUpdate || "N/A"}
          </div>
        </CardHeader>
        <CardContent>
          <div className="space-y-4">
            {lastUpdate && <DataModeNotice mode={stockSignals.data_mode} />}
            {loading && <p role="status">Loading stock signals…</p>}
            {loadError && <p role="alert" className="text-red-400">{loadError}</p>}
            {connectionError && (
              <div className="bg-amber-500/10 border border-amber-500/30 text-amber-200 rounded-md p-4">
                <p className="text-sm">{connectionError}</p>
              </div>
            )}
            {showTables && (
              <p className="text-sm text-muted-foreground">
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
          onChange={refreshSignals}
        />
      ))}
      <SignalAlerts
        alerts={alerts}
        onDismiss={(id) => setAlerts((previous) => previous.filter((alert) => alert.id !== id))}
        onDismissAll={() => setAlerts([])}
      />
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
  editable?: boolean;
  // How an alert names the section, e.g. "Holding is now SELL".
  alertName: string;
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
const pnlClass = (value: number) => (value >= 0 ? "text-green-400" : "text-red-400");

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
          <dt className="text-sm text-muted-foreground">{item.label}</dt>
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
    alertName: "Holding",
    empty: "No holdings found.",
    labels: { SELL: "SELL", HOLD: "HOLD", BUY: "Add more" },
    order: ["SELL", "Add more", "HOLD"],
    showPosition: true,
  },
  {
    source: "watchlist",
    title: "Watchlist",
    alertName: "Watchlist stock",
    empty: "No watchlist stocks.",
    // You can't sell a stock you don't own, so SELL here just means "not yet".
    labels: { BUY: "BUY", HOLD: "Wait", SELL: "Wait" },
    order: ["BUY", "Wait"],
    editable: true,
  },
];

// Labels worth an alert: time to sell or buy. HOLD and Wait are "nothing to do".
const ALERT_LABELS: Label[] = ["SELL", "Add more", "BUY"];
const labelOf = (stock: StockData): Label =>
  SECTIONS.find((section) => section.source === stock.source)!.labels[stock.signal];

function badgeVariant(label: Label) {
  if (label === "SELL") return "destructive";
  if (label === "BUY" || label === "Add more") return "success";
  return "secondary";
}

function StockSection({ section, stocks, onChange }: { section: Section; stocks: StockData[]; onChange: () => Promise<void> }) {
  const [filter, setFilter] = useState("all");
  const [removing, setRemoving] = useState("");
  const [removeError, setRemoveError] = useState("");
  const columns = 8 + (section.showPosition ? 3 : 0) + (section.editable ? 1 : 0);
  const remove = async (symbol: string) => {
    setRemoving(symbol);
    setRemoveError("");
    try {
      await removeFromWatchlist(symbol);
      await onChange();
    } catch (error) {
      setRemoveError(error instanceof Error ? error.message : `Could not remove ${symbol}.`);
    } finally {
      setRemoving("");
    }
  };
  const rows = stocks
    .map((stock) => ({ stock, label: section.labels[stock.signal] }))
    .sort((a, b) => section.order.indexOf(a.label) - section.order.indexOf(b.label) || a.stock.symbol.localeCompare(b.stock.symbol));
  const visible = filter === "all" ? rows : rows.filter((row) => row.label === filter);
  const count = (label: Label) => rows.filter((row) => row.label === label).length;
  const itemClass = "px-3 py-2 sm:px-4 data-[state=on]:bg-blue-500/20 data-[state=on]:text-blue-300";
  const removeButton = (symbol: string) => (
    <Button
      variant="ghost"
      size="icon"
      aria-label={`Remove ${symbol} from watchlist`}
      title={`Remove ${symbol} from watchlist`}
      disabled={removing === symbol}
      onClick={() => remove(symbol)}
    >
      <X className="w-4 h-4" />
    </Button>
  );
  const emptyText = rows.length === 0 ? section.empty : "No stocks match this filter.";

  return (
    <Card>
      <CardHeader className="flex flex-row flex-wrap items-center justify-between gap-2 space-y-0 pb-2">
        <h2 className="text-xl font-semibold">{section.title} ({stocks.length})</h2>
        <ToggleGroup
          type="single"
          value={filter}
          onValueChange={(value) => value && setFilter(value)}
          aria-label={`Filter ${section.title}`}
          className="flex-wrap"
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
        {section.editable && <WatchlistAdd onAdded={onChange} />}
        {removeError && <p className="mb-2 text-sm text-red-400" aria-live="polite">{removeError}</p>}
        {/* Phones: one card per stock. Larger screens: the full table. */}
        <ul aria-label={`${section.title} list`} className="space-y-3 md:hidden">
          {visible.length === 0 && <li className="rounded-lg border p-4 text-center text-sm">{emptyText}</li>}
          {visible.map(({ stock, label }) => (
            <StockCard
              key={stock.symbol}
              stock={stock}
              label={label}
              position={section.showPosition ? getPosition(stock) : undefined}
              action={section.editable ? removeButton(stock.symbol) : null}
            />
          ))}
        </ul>
        <div className="hidden rounded-md border overflow-x-auto md:block">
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
                {section.editable && <TableHead><span className="sr-only">Remove</span></TableHead>}
              </TableRow>
            </TableHeader>
            <TableBody>
              {visible.length === 0 && (
                <TableRow>
                  <TableCell colSpan={columns} className="text-center">
                    {emptyText}
                  </TableCell>
                </TableRow>
              )}
              {visible.map(({ stock, label }) => (
                <TableRow key={stock.symbol} className="hover:bg-muted/50">
                  <TableCell className="font-medium">
                    <Link href={`/stock/${stock.symbol}`} className="text-blue-400 underline">{stock.symbol}</Link>
                  </TableCell>
                  <TableCell className="max-w-72 whitespace-normal">
                    <Badge variant={badgeVariant(label)}>{label}</Badge>
                    {stock.reason && <p className="mt-1 text-xs text-muted-foreground">{stock.reason}</p>}
                  </TableCell>
                  <TableCell>₹{(stock.close || 0).toLocaleString("en-IN")}</TableCell>
                  {section.showPosition && <PositionCells position={getPosition(stock)} />}
                  <TableCell>{(stock.volume || 0).toLocaleString("en-IN")}</TableCell>
                  <TableCell>
                    <div className="flex items-center space-x-1">
                      <span>{(stock.indicators?.rsi || 0).toFixed(1)}</span>
                      {stock.indicators?.rsi_direction === "ASCENDING" ? (
                        <TrendingUp className="w-4 h-4 text-green-400" />
                      ) : stock.indicators?.rsi_direction === "DESCENDING" ? (
                        <TrendingDown className="w-4 h-4 text-red-400" />
                      ) : <Minus className="w-4 h-4 text-muted-foreground" />}
                    </div>
                  </TableCell>
                  <TableCell>₹{(stock.indicators?.ma_44 || 0).toLocaleString("en-IN")}</TableCell>
                  <TableCell>₹{(stock.indicators?.bb_upper || 0).toLocaleString("en-IN")}</TableCell>
                  <TableCell>₹{(stock.indicators?.bb_lower || 0).toLocaleString("en-IN")}</TableCell>
                  {section.editable && (
                    <TableCell>{removeButton(stock.symbol)}</TableCell>
                  )}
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

function WatchlistAdd({ onAdded }: { onAdded: () => Promise<void> }) {
  const [query, setQuery] = useState("");
  const [matches, setMatches] = useState<InstrumentMatch[]>([]);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    const text = query.trim();
    if (!text) {
      setMatches([]);
      return;
    }
    const controller = new AbortController();
    const timer = setTimeout(() => {
      searchInstruments(text, controller.signal).then((data) => setMatches(data.results)).catch(() => {});
    }, 200);
    return () => {
      clearTimeout(timer);
      controller.abort();
    };
  }, [query]);

  const submit = async (event: FormEvent) => {
    event.preventDefault();
    const symbol = query.trim().toUpperCase();
    if (!symbol) return;
    setBusy(true);
    setError("");
    try {
      await addToWatchlist(symbol);
      setQuery("");
      setMatches([]);
      await onAdded();
    } catch (failure) {
      setError(failure instanceof Error ? failure.message : `Could not add ${symbol}.`);
    } finally {
      setBusy(false);
    }
  };

  return (
    <form onSubmit={submit} className="mb-4 flex flex-wrap items-center gap-2">
      <label htmlFor="watchlist-add" className="text-sm font-medium">Add stock</label>
      <input
        id="watchlist-add"
        list="watchlist-matches"
        value={query}
        onChange={(event) => setQuery(event.target.value)}
        placeholder="NSE symbol or company, e.g. WIPRO"
        autoComplete="off"
        className="w-full rounded-md border px-3 py-2 text-sm sm:w-72"
      />
      <datalist id="watchlist-matches">
        {matches.map((match) => (
          <option key={match.tradingsymbol} value={match.tradingsymbol}>{match.name}</option>
        ))}
      </datalist>
      <Button type="submit" disabled={busy || !query.trim()}>{busy ? "Adding…" : "Add"}</Button>
      {error && <p className="w-full text-sm text-red-400" aria-live="polite">{error}</p>}
    </form>
  );
}

function RsiTrend({ direction }: { direction?: string }) {
  if (direction === "ASCENDING") return <TrendingUp className="w-4 h-4 text-green-400" aria-label="rising" />;
  if (direction === "DESCENDING") return <TrendingDown className="w-4 h-4 text-red-400" aria-label="falling" />;
  return <Minus className="w-4 h-4 text-muted-foreground" aria-label="flat" />;
}

function StockCard({ stock, label, position, action }: {
  stock: StockData;
  label: Label;
  position?: Position | null;
  action: React.ReactNode;
}) {
  const change = stock.change_percent ?? 0;
  return (
    <li className="rounded-lg border p-4">
      <div className="flex items-start justify-between gap-3">
        <div className="min-w-0 space-y-1.5">
          <Link href={`/stock/${stock.symbol}`} className="block text-base font-semibold text-blue-400 underline">
            {stock.symbol}
          </Link>
          <Badge variant={badgeVariant(label)}>{label}</Badge>
        </div>
        <div className="text-right">
          <p className="text-base font-semibold">{inr(stock.close || 0)}</p>
          <p className={`text-xs ${pnlClass(change)}`}>{change >= 0 ? "+" : ""}{change.toFixed(2)}% today</p>
        </div>
      </div>
      {stock.reason && <p className="mt-3 text-sm leading-snug text-muted-foreground">{stock.reason}</p>}
      {position && (
        <dl className="mt-3 grid grid-cols-3 gap-2 rounded-md bg-muted p-3 text-sm">
          <div>
            <dt className="text-xs text-muted-foreground">Qty</dt>
            <dd className="font-medium">{position.qty.toLocaleString("en-IN")}</dd>
          </div>
          <div>
            <dt className="text-xs text-muted-foreground">Avg cost</dt>
            <dd className="font-medium">{inr(position.avg)}</dd>
          </div>
          <div className="text-right">
            <dt className="text-xs text-muted-foreground">P&amp;L</dt>
            <dd className={`font-medium ${pnlClass(position.pnl)}`}>
              {signedInr(position.pnl)}
              <span className="block text-xs">{position.pnlPercent >= 0 ? "+" : ""}{position.pnlPercent.toFixed(2)}%</span>
            </dd>
          </div>
        </dl>
      )}
      <div className="mt-3 flex items-center gap-3 text-xs text-muted-foreground">
        <span className="flex items-center gap-1">
          RSI {(stock.indicators?.rsi || 0).toFixed(1)}
          <RsiTrend direction={stock.indicators?.rsi_direction} />
        </span>
        <span>MA44 {inr(stock.indicators?.ma_44 || 0)}</span>
        {action && <span className="ml-auto -my-2">{action}</span>}
      </div>
    </li>
  );
}
