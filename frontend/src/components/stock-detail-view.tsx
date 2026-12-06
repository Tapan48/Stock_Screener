"use client";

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
import { HistoricalDataResponse, fetchStockHistory } from "@/lib/api";
import { DataModeNotice } from "@/components/data-mode-notice";
import { StockCharts } from "@/components/stock-charts";
import { ArrowLeft } from "lucide-react";
import Link from "next/link";
import { useEffect, useState } from "react";

interface StockDetailViewProps {
  symbol: string;
}

export default function StockDetailView({ symbol }: StockDetailViewProps) {
  const [historicalData, setHistoricalData] =
    useState<HistoricalDataResponse | null>(null);
  const [selectedPeriod, setSelectedPeriod] = useState<string>("30");
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const controller = new AbortController();
    setLoading(true);
    setError(null);
    fetchStockHistory(symbol, Number(selectedPeriod), controller.signal)
      .then(setHistoricalData)
      .catch((error: Error) => {
        if (!controller.signal.aborted) {
          setError(error.message || "Failed to load historical data.");
          setHistoricalData(null);
        }
      })
      .finally(() => { if (!controller.signal.aborted) setLoading(false); });
    return () => controller.abort();
  }, [symbol, selectedPeriod]);

  const formatDate = (dateString: string) => {
    const date = new Date(dateString);
    return date.toLocaleDateString("en-IN", {
      year: "numeric",
      month: "short",
      day: "numeric",
    });
  };

  const formatPrice = (price: number | null) => price === null ? "—" : price.toLocaleString("en-IN", {
    minimumFractionDigits: 2, maximumFractionDigits: 2,
  });

  return (
    <main className="container mx-auto px-3 py-3 sm:p-4">
      <div className="mb-3 sm:mb-6">
        <Link
          href="/"
          className="inline-flex items-center text-sm text-blue-600 hover:text-blue-800"
        >
          <ArrowLeft className="w-4 h-4 mr-1" />
          Back to Stock List
        </Link>
      </div>

      <Card>
        <CardHeader className="flex flex-row flex-wrap items-center justify-between gap-3 space-y-0 pb-4">
          <CardTitle className="text-xl font-bold sm:text-2xl">
            {symbol} Historical Data
          </CardTitle>
          <ToggleGroup
            type="single"
            value={selectedPeriod}
            onValueChange={(value) => value && setSelectedPeriod(value)}
            className="space-x-2"
          >
            <ToggleGroupItem
              value="30"
              className="px-4 py-2 data-[state=on]:bg-blue-100 data-[state=on]:text-blue-800"
            >
              30 Days
            </ToggleGroupItem>
            <ToggleGroupItem
              value="60"
              className="px-4 py-2 data-[state=on]:bg-blue-100 data-[state=on]:text-blue-800"
            >
              60 Days
            </ToggleGroupItem>
            <ToggleGroupItem
              value="90"
              className="px-4 py-2 data-[state=on]:bg-blue-100 data-[state=on]:text-blue-800"
            >
              90 Days
            </ToggleGroupItem>
          </ToggleGroup>
        </CardHeader>
        <CardContent>
          <div className="space-y-4">
            {historicalData && <DataModeNotice mode={historicalData.data_mode} />}
            {loading ? (
              <div className="text-center py-8">Loading historical data...</div>
            ) : error ? (
              <div className="text-center py-8 text-red-600">{error}</div>
            ) : !historicalData?.history?.length ? (
              <div className="text-center py-8">
                No historical data available
              </div>
            ) : (
              <>
              <StockCharts symbol={symbol} history={historicalData.history} />
              <div className="rounded-md border overflow-x-auto">
                <Table>
                  <TableHeader>
                    <TableRow>
                      <TableHead>Date</TableHead>
                      <TableHead className="hidden md:table-cell">Open</TableHead>
                      <TableHead className="hidden md:table-cell">High</TableHead>
                      <TableHead className="hidden md:table-cell">Low</TableHead>
                      <TableHead>Close</TableHead>
                      <TableHead>Change</TableHead>
                      <TableHead className="hidden md:table-cell">Volume</TableHead>
                      {historicalData.history[0].indicators && (
                        <>
                          <TableHead>RSI</TableHead>
                          <TableHead className="hidden md:table-cell">MA44</TableHead>
                          <TableHead className="hidden md:table-cell">BB Upper</TableHead>
                          <TableHead className="hidden md:table-cell">BB Lower</TableHead>
                        </>
                      )}
                    </TableRow>
                  </TableHeader>
                  <TableBody>
                    {historicalData.history.map((data) => {
                      const change = data.change_percent;

                      return (
                        <TableRow key={data.date}>
                          <TableCell>{formatDate(data.date)}</TableCell>
                          <TableCell className="hidden md:table-cell">₹{formatPrice(data.open)}</TableCell>
                          <TableCell className="hidden md:table-cell">₹{formatPrice(data.high)}</TableCell>
                          <TableCell className="hidden md:table-cell">₹{formatPrice(data.low)}</TableCell>
                          <TableCell>₹{formatPrice(data.close)}</TableCell>
                          <TableCell>
                            <div
                              className={
                                (change ?? 0) >= 0 ? "text-green-600" : "text-red-600"
                              }
                            >
                              {(change ?? 0) >= 0 ? "+" : ""}
                              {change === null ? "—" : `${change.toFixed(2)}%`}
                            </div>
                          </TableCell>
                          <TableCell className="hidden md:table-cell">
                            {data.volume.toLocaleString("en-IN")}
                          </TableCell>
                          {data.indicators && (
                            <>
                              <TableCell>
                                {data.indicators.rsi?.toFixed(1) ?? "—"}
                              </TableCell>
                              <TableCell className="hidden md:table-cell">
                                ₹{formatPrice(data.indicators.ma_44)}
                              </TableCell>
                              <TableCell className="hidden md:table-cell">
                                ₹{formatPrice(data.indicators.bb_upper)}
                              </TableCell>
                              <TableCell className="hidden md:table-cell">
                                ₹{formatPrice(data.indicators.bb_lower)}
                              </TableCell>
                            </>
                          )}
                        </TableRow>
                      );
                    })}
                  </TableBody>
                </Table>
              </div>
              </>
            )}
          </div>
        </CardContent>
      </Card>
    </main>
  );
}
