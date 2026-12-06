"use client";

import { HistoricalDataPoint } from "@/lib/api";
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

const axisProps = {
  stroke: COLORS.grid,
  tick: { fill: COLORS.axis, fontSize: 12 },
  tickLine: false,
};

export function StockCharts({ symbol, history }: { symbol: string; history: HistoricalDataPoint[] }) {
  const rows = toRows(history);
  const xAxis = (
    <XAxis dataKey="date" tickFormatter={shortDate} minTickGap={24} {...axisProps} />
  );

  return (
    <div className="space-y-6">
      <figure aria-label={`${symbol} price chart`} className="space-y-2">
        <figcaption className="flex flex-wrap items-center justify-between gap-2">
          <span className="text-sm font-medium text-gray-900">Price with MA44 and Bollinger bands</span>
          <span className="flex flex-wrap gap-4 text-xs text-gray-600">
            <LegendItem label="Close" swatch={<span className="inline-block h-0.5 w-4" style={{ backgroundColor: COLORS.close }} />} />
            <LegendItem label="MA44" swatch={<span className="inline-block w-4 border-t-2 border-dashed" style={{ borderColor: COLORS.ma44 }} />} />
            <LegendItem label="Bollinger band" swatch={<span className="inline-block h-2.5 w-4 rounded-sm" style={{ backgroundColor: COLORS.band, opacity: 0.35 }} />} />
          </span>
        </figcaption>
        <ResponsiveContainer width="100%" height={280}>
          <ComposedChart data={rows} margin={{ top: 8, right: 8, bottom: 0, left: 8 }}>
            <CartesianGrid stroke={COLORS.grid} vertical={false} />
            {xAxis}
            <YAxis
              domain={["auto", "auto"]}
              tickFormatter={(value: number) => `₹${value.toLocaleString("en-IN")}`}
              width={72}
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
          RSI (14) <span className="font-normal text-gray-500">· above 70 overbought, below 30 oversold</span>
        </figcaption>
        <ResponsiveContainer width="100%" height={150}>
          <LineChart data={rows} margin={{ top: 8, right: 8, bottom: 0, left: 8 }}>
            <CartesianGrid stroke={COLORS.grid} vertical={false} />
            {xAxis}
            <YAxis domain={[0, 100]} ticks={[0, 30, 70, 100]} width={72} axisLine={false} {...axisProps} />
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
