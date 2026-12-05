import { DataMode } from "@/lib/api";

export function DataModeNotice({ mode }: { mode: DataMode }) {
  return (
    <p role="status" className="rounded-md border border-amber-200 bg-amber-50 p-3 text-sm text-amber-900">
      {mode === "mock"
        ? "Sample data · Demo prices and holdings. No Kite connection or live market data."
        : "Kite data · Signals use historical daily candles; prices update when ticks arrive."}
    </p>
  );
}
