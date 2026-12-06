import { DataMode } from "@/lib/api";

export function DataModeNotice({ mode }: { mode: DataMode }) {
  return (
    <p role="status" className="rounded-md border border-amber-500/30 bg-amber-500/10 p-3 text-sm text-amber-200">
      {mode === "mock"
        ? "Sample data · Demo prices and holdings. No Kite connection or live market data."
        : "Kite data · Signals use historical daily candles; prices update when ticks arrive."}
    </p>
  );
}
