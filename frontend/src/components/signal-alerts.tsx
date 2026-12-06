"use client";

import { Badge } from "@/components/ui/badge";
import { Bell, X } from "lucide-react";
import Link from "next/link";
import { useEffect } from "react";

export type SignalAlert = {
  id: string;
  symbol: string;
  // Section wording, e.g. "SELL" for a holding or "BUY" for a watchlist stock.
  label: string;
  section: string;
  reason: string;
  price: number;
  time: string;
};

const price = (value: number) =>
  `₹${value.toLocaleString("en-IN", { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;

// A short two-note chime and a buzz on phones that support it. Browsers may block sound until
// the page has been tapped once; then the alert is silent but still shows.
export function chime() {
  try {
    navigator.vibrate?.(200);
    const audio = new AudioContext();
    const now = audio.currentTime;
    [880, 1320].forEach((frequency, index) => {
      const oscillator = audio.createOscillator();
      const gain = audio.createGain();
      oscillator.frequency.value = frequency;
      gain.gain.setValueAtTime(0.15, now + index * 0.15);
      gain.gain.exponentialRampToValueAtTime(0.001, now + index * 0.15 + 0.3);
      oscillator.connect(gain).connect(audio.destination);
      oscillator.start(now + index * 0.15);
      oscillator.stop(now + index * 0.15 + 0.3);
    });
    setTimeout(() => audio.close(), 1000);
  } catch {
    // No sound available; the alert still shows.
  }
}

// Alerts stay until dismissed, so one that arrives while you look away is still there.
export function SignalAlerts({ alerts, onDismiss, onDismissAll }: {
  alerts: SignalAlert[];
  onDismiss: (id: string) => void;
  onDismissAll: () => void;
}) {
  // The tab title shows the count, e.g. "(2) Stock Screener", so a background tab still tells you.
  useEffect(() => {
    const base = document.title.replace(/^\(\d+\) /, "");
    document.title = alerts.length ? `(${alerts.length}) ${base}` : base;
  }, [alerts.length]);

  if (alerts.length === 0) return null;
  return (
    <section
      aria-label="Signal alerts"
      className="fixed inset-x-3 bottom-3 z-50 space-y-2 sm:inset-x-auto sm:bottom-auto sm:right-4 sm:top-4 sm:w-96"
    >
      {alerts.length > 1 && (
        <div className="flex justify-end">
          <button
            type="button"
            onClick={onDismissAll}
            className="rounded-md bg-popover px-3 py-1.5 text-xs font-medium text-foreground shadow-md ring-1 ring-border hover:bg-muted/50"
          >
            Dismiss all ({alerts.length})
          </button>
        </div>
      )}
      {alerts.map((alert) => (
        <div key={alert.id} role="alert" className="rounded-lg border bg-popover p-3 shadow-lg">
          <div className="flex items-start gap-2">
            <Bell className="mt-0.5 h-4 w-4 shrink-0 text-blue-400" aria-hidden />
            <div className="min-w-0 flex-1">
              <p className="flex flex-wrap items-center gap-x-2 gap-y-1 text-sm">
                <Link href={`/stock/${alert.symbol}`} className="font-semibold text-blue-400 hover:underline">
                  {alert.symbol}
                </Link>
                <span className="text-muted-foreground">{alert.section} is now</span>
                <Badge variant={alert.label === "SELL" ? "destructive" : "success"}>{alert.label}</Badge>
              </p>
              <p className="mt-1 text-sm leading-snug text-muted-foreground">{alert.reason}</p>
              <p className="mt-1 text-xs text-muted-foreground">{price(alert.price)} · {alert.time}</p>
            </div>
            <button
              type="button"
              onClick={() => onDismiss(alert.id)}
              aria-label={`Dismiss ${alert.symbol} alert`}
              className="-m-2 rounded-md p-2 text-muted-foreground hover:bg-muted hover:text-foreground"
            >
              <X className="h-4 w-4" />
            </button>
          </div>
        </div>
      ))}
    </section>
  );
}
