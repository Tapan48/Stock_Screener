"use client";

import { HistoricalDataPoint } from "@/lib/api";
import { useEffect, useState } from "react";
import {
  Area,
  CartesianGrid,
  ComposedChart,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

// Reference data-viz palette: categorical slots 1 and 2, neutral band, recessive grid/axes.
const COLORS = {
  close: "#257de0",
  ma44: "#f47230",
  band: "#9ca3af",
  grid: "#e5e7eb",
  axis: "#6b7280",
  reference: "#9ca3af",
};

type Row = {
  date: string;
  close: number;
  changePercent: number | null;
  ma44: number | null;
  upper: number | null;
  lower: number | null;
  band: [number, number] | null;
  rsi: number | null;
};

const shortDate = (date: string) =>
  new Date(date).toLocaleDateString("en-IN", { day: "2-digit", month: "short" });
const longDate = (date: string) =>
  new Date(date).toLocaleDateString("en-IN", { day: "numeric", month: "short", year: "numeric" });
const rupees = (value: number | null) =>
  value === null ? "—" : `₹${value.toLocaleString("en-IN", { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;

function toRows(history: HistoricalDataPoint[]): Row[] {
  return [...history]
    .sort((a, b) => a.date.localeCompare(b.date))
    .map((point) => {
      const { ma_44, bb_upper, bb_lower, rsi } = point.indicators ?? {};
      const upper = bb_upper ?? null;
      const lower = bb_lower ?? null;
      return {
        date: point.date,
        close: point.close,
        changePercent: point.change_percent,
        ma44: ma_44 ?? null,
        upper,
        lower,
        // Missing values leave a gap instead of being drawn as zero.
        band: upper !== null && lower !== null ? [lower, upper] : null,
        rsi: rsi ?? null,
      };
    });
}

type TooltipProps = { active?: boolean; payload?: { payload: Row }[] };

function PriceTooltip({ active, payload }: TooltipProps) {
  const row = payload?.[0]?.payload;
  if (!active || !row) return null;
  const items: [string, string, string][] = [
    ["Close", rupees(row.close), COLORS.close],
    ["MA44", rupees(row.ma44), COLORS.ma44],
    ["BB upper", rupees(row.upper), COLORS.band],
    ["BB lower", rupees(row.lower), COLORS.band],
  ];
  return (
    <div className="rounded-md border bg-white px-3 py-2 text-xs shadow-sm">
      <p className="mb-1 font-medium text-gray-900">{longDate(row.date)}</p>
      {items.map(([label, value, color]) => (
        <p key={label} className="flex items-center gap-2 text-gray-700">
          <span className="inline-block h-0.5 w-3" style={{ backgroundColor: color }} />
          <span className="w-16">{label}</span>
          <span className="font-medium text-gray-900">{value}</span>
        </p>
      ))}
    </div>
  );
}

function RsiTooltip({ active, payload }: TooltipProps) {
  const row = payload?.[0]?.payload;
  if (!active || !row) return null;
  return (
    <div className="rounded-md border bg-white px-3 py-2 text-xs shadow-sm">
      <p className="mb-1 font-medium text-gray-900">{longDate(row.date)}</p>
      <p className="text-gray-700">
        RSI <span className="font-medium text-gray-900">{row.rsi === null ? "—" : row.rsi.toFixed(1)}</span>
      </p>
    </div>
  );
}

function LegendItem({ label, swatch }: { label: string; swatch: React.ReactNode }) {
  return (
    <span className="flex items-center gap-1.5">
      {swatch}
      {label}
    </span>
  );
}

// Phones get narrower axes, fewer date labels and shorter charts.
function useNarrow() {
  const [narrow, setNarrow] = useState(false);
  useEffect(() => {
    const query = window.matchMedia("(max-width: 639px)");
    const update = () => setNarrow(query.matches);
    update();
    query.addEventListener("change", update);
    return () => query.removeEventListener("change", update);
  }, []);
  return narrow;
}

function LatestSummary({ row }: { row: Row }) {
  const change = row.changePercent;
  const rsiZone = row.rsi === null ? "" : row.rsi >= 70 ? "overbought" : row.rsi <= 30 ? "oversold" : "neutral";
  const items = [
    {
      label: "Close",
      value: rupees(row.close),
      note: change === null ? "" : `${change >= 0 ? "+" : ""}${change.toFixed(2)}%`,
      tone: change === null ? "" : change >= 0 ? "text-green-700" : "text-red-600",
    },
    { label: "RSI", value: row.rsi === null ? "—" : row.rsi.toFixed(1), note: rsiZone, tone: "text-gray-500" },
    {
      label: "MA44",
      value: rupees(row.ma44),
      note: row.ma44 === null ? "" : row.close >= row.ma44 ? "price above" : "price below",
      tone: "text-gray-500",
    },
    {
      label: "Bollinger band",
      value: row.lower === null || row.upper === null ? "—" : `${rupees(row.lower)} – ${rupees(row.upper)}`,
      note: "",
      tone: "",
    },
  ];
  return (
    <section aria-label="Latest values" className="space-y-2">
      <h3 className="text-sm font-medium text-gray-900">Latest · {longDate(row.date)}</h3>
      <dl className="grid grid-cols-2 gap-2 sm:grid-cols-4 sm:gap-3">
      {items.map((item) => (
        <div key={item.label} className="rounded-md border p-3">
          <dt className="text-xs text-gray-500">{item.label}</dt>
          <dd className="mt-0.5 text-sm font-semibold sm:text-base">{item.value}</dd>
          {item.note && <dd className={`text-xs ${item.tone}`}>{item.note}</dd>}
        </div>
      ))}
      </dl>
    </section>
  );
}

const axisProps = {
  stroke: COLORS.grid,
  tick: { fill: COLORS.axis, fontSize: 12 },
  tickLine: false,
};

export function StockCharts({ symbol, history }: { symbol: string; history: HistoricalDataPoint[] }) {
  const rows = toRows(history);
  const narrow = useNarrow();
  const yWidth = narrow ? 52 : 72;
  const margin = { top: 8, right: narrow ? 4 : 8, bottom: 0, left: narrow ? 0 : 8 };
  const xAxis = (
    <XAxis dataKey="date" tickFormatter={shortDate} minTickGap={narrow ? 40 : 24} {...axisProps} />
  );

  return (
    <div className="space-y-5 sm:space-y-6">
      {rows.length > 0 && <LatestSummary row={rows[rows.length - 1]} />}
      <figure aria-label={`${symbol} price chart`} className="space-y-2">
        <figcaption className="flex flex-wrap items-center justify-between gap-2">
          <span className="text-sm font-medium text-gray-900">Price with MA44 and Bollinger bands</span>
          <span className="flex flex-wrap gap-4 text-xs text-gray-600">
            <LegendItem label="Close" swatch={<span className="inline-block h-0.5 w-4" style={{ backgroundColor: COLORS.close }} />} />
            <LegendItem label="MA44" swatch={<span className="inline-block w-4 border-t-2 border-dashed" style={{ borderColor: COLORS.ma44 }} />} />
            <LegendItem label="Bollinger band" swatch={<span className="inline-block h-2.5 w-4 rounded-sm" style={{ backgroundColor: COLORS.band, opacity: 0.35 }} />} />
          </span>
        </figcaption>
        <ResponsiveContainer width="100%" height={narrow ? 230 : 280}>
          <ComposedChart data={rows} margin={margin}>
            <CartesianGrid stroke={COLORS.grid} vertical={false} />
            {xAxis}
            <YAxis
              domain={["auto", "auto"]}
              tickFormatter={(value: number) =>
                narrow && value >= 10000 ? `₹${Math.round(value / 1000)}k` : `₹${value.toLocaleString("en-IN")}`
              }
              width={yWidth}
              axisLine={false}
              {...axisProps}
            />
            <Tooltip content={<PriceTooltip />} cursor={{ stroke: COLORS.axis, strokeDasharray: "3 3" }} />
            <Area dataKey="band" stroke="none" fill={COLORS.band} fillOpacity={0.18} isAnimationActive={false} />
            <Line dataKey="upper" stroke={COLORS.band} strokeWidth={1} dot={false} isAnimationActive={false} />
            <Line dataKey="lower" stroke={COLORS.band} strokeWidth={1} dot={false} isAnimationActive={false} />
            <Line dataKey="ma44" stroke={COLORS.ma44} strokeWidth={2} strokeDasharray="6 4" dot={false} isAnimationActive={false} />
            <Line dataKey="close" stroke={COLORS.close} strokeWidth={2} dot={false} activeDot={{ r: 4 }} isAnimationActive={false} />
          </ComposedChart>
        </ResponsiveContainer>
      </figure>

      <figure aria-label={`${symbol} RSI chart`} className="space-y-2">
        <figcaption className="text-sm font-medium text-gray-900">
          RSI (14) <span className="block font-normal text-gray-500 sm:inline">above 70 overbought · below 30 oversold</span>
        </figcaption>
        <ResponsiveContainer width="100%" height={narrow ? 130 : 150}>
          <LineChart data={rows} margin={margin}>
            <CartesianGrid stroke={COLORS.grid} vertical={false} />
            {xAxis}
            <YAxis domain={[0, 100]} ticks={[0, 30, 70, 100]} width={yWidth} axisLine={false} {...axisProps} />
            <Tooltip content={<RsiTooltip />} cursor={{ stroke: COLORS.axis, strokeDasharray: "3 3" }} />
            <ReferenceLine y={70} stroke={COLORS.reference} strokeDasharray="4 4" />
            <ReferenceLine y={30} stroke={COLORS.reference} strokeDasharray="4 4" />
            <Line dataKey="rsi" stroke={COLORS.close} strokeWidth={2} dot={false} activeDot={{ r: 4 }} isAnimationActive={false} />
          </LineChart>
        </ResponsiveContainer>
      </figure>
    </div>
  );
}
