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
import { ArrowLeft, TrendingDown, TrendingUp } from "lucide-react";
import Link from "next/link";
import { useCallback, useEffect, useState } from "react";

interface StockDetailViewProps {
  symbol: string;
}

export default function StockDetailView({ symbol }: StockDetailViewProps) {
  const [historicalData, setHistoricalData] =
    useState<HistoricalDataResponse | null>(null);
  const [selectedPeriod, setSelectedPeriod] = useState<string>("30");
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const loadHistoricalData = useCallback(async () => {
    try {
      setLoading(true);
      setError(null);
      console.log(
        "Fetching historical data for:",
        symbol,
        "period:",
        selectedPeriod
      );
      const response = await fetchStockHistory(
        symbol,
        parseInt(selectedPeriod)
      );
      console.log("Received historical data:", response);
      setHistoricalData(response);
    } catch (error) {
      console.error("Failed to fetch historical data:", error);
      setError("Failed to load historical data. Please try again later.");
      setHistoricalData(null);
    } finally {
      setLoading(false);
    }
  }, [symbol, selectedPeriod]);

  useEffect(() => {
    loadHistoricalData();
  }, [loadHistoricalData]);

  const formatDate = (dateString: string) => {
    const date = new Date(dateString);
    return date.toLocaleDateString("en-IN", {
      year: "numeric",
      month: "short",
      day: "numeric",
    });
  };

  const formatPrice = (price: string | number) => {
    const numPrice = typeof price === "string" ? parseFloat(price) : price;
    return numPrice.toLocaleString("en-IN", {
      minimumFractionDigits: 2,
      maximumFractionDigits: 2,
    });
  };

  return (
    <main className="container mx-auto p-4">
      <div className="mb-6">
        <Link
          href="/"
          className="inline-flex items-center text-sm text-blue-600 hover:text-blue-800"
        >
          <ArrowLeft className="w-4 h-4 mr-1" />
          Back to Stock List
        </Link>
      </div>

      <Card>
        <CardHeader className="flex flex-row items-center justify-between space-y-0 pb-4">
          <CardTitle className="text-2xl font-bold">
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
            {loading ? (
              <div className="text-center py-8">Loading historical data...</div>
            ) : error ? (
              <div className="text-center py-8 text-red-600">{error}</div>
            ) : !historicalData?.history?.length ? (
              <div className="text-center py-8">
                No historical data available
              </div>
            ) : (
              <div className="rounded-md border overflow-x-auto">
                <Table>
                  <TableHeader>
                    <TableRow>
                      <TableHead>Date</TableHead>
                      <TableHead>Open</TableHead>
                      <TableHead>High</TableHead>
                      <TableHead>Low</TableHead>
                      <TableHead>Close</TableHead>
                      <TableHead>Change</TableHead>
                      <TableHead>Volume</TableHead>
                      {historicalData.history[0].indicators && (
                        <>
                          <TableHead>RSI</TableHead>
                          <TableHead>MA44</TableHead>
                          <TableHead>BB Upper</TableHead>
                          <TableHead>BB Lower</TableHead>
                        </>
                      )}
                    </TableRow>
                  </TableHeader>
                  <TableBody>
                    {historicalData.history.map((data, index) => {
                      const nextData = historicalData.history[index + 1];
                      const change = nextData
                        ? ((parseFloat(data.close) -
                            parseFloat(nextData.close)) /
                            parseFloat(nextData.close)) *
                          100
                        : 0;

                      return (
                        <TableRow key={data.date}>
                          <TableCell>{formatDate(data.date)}</TableCell>
                          <TableCell>₹{formatPrice(data.open)}</TableCell>
                          <TableCell>₹{formatPrice(data.high)}</TableCell>
                          <TableCell>₹{formatPrice(data.low)}</TableCell>
                          <TableCell>₹{formatPrice(data.close)}</TableCell>
                          <TableCell>
                            <div
                              className={
                                change >= 0 ? "text-green-600" : "text-red-600"
                              }
                            >
                              {change >= 0 ? "+" : ""}
                              {change.toFixed(2)}%
                            </div>
                          </TableCell>
                          <TableCell>
                            {data.volume.toLocaleString("en-IN")}
                          </TableCell>
                          {data.indicators && (
                            <>
                              <TableCell>
                                <div className="flex items-center space-x-1">
                                  <span>{data.indicators.rsi.toFixed(1)}</span>
                                  {data.indicators.rsi_direction === "up" ? (
                                    <TrendingUp className="w-4 h-4 text-green-500" />
                                  ) : (
                                    <TrendingDown className="w-4 h-4 text-red-500" />
                                  )}
                                </div>
                              </TableCell>
                              <TableCell>
                                ₹{formatPrice(data.indicators.ma_44)}
                              </TableCell>
                              <TableCell>
                                ₹{formatPrice(data.indicators.bb_upper)}
                              </TableCell>
                              <TableCell>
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
            )}
          </div>
        </CardContent>
      </Card>
    </main>
  );
}
