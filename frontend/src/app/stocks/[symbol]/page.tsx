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
import { HistoricalData, fetchStockHistory } from "@/lib/api";
import { TrendingDown, TrendingUp } from "lucide-react";
import { useEffect, useState } from "react";

interface StockDetailPageProps {
  params: {
    symbol: string;
  };
}

export default function StockDetailPage({ params }: StockDetailPageProps) {
  const [historicalData, setHistoricalData] = useState<HistoricalData[]>([]);
  const [selectedPeriod, setSelectedPeriod] = useState<string>("30");
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const loadHistoricalData = async () => {
      try {
        setLoading(true);
        setError(null);
        console.log(
          "Fetching historical data for:",
          params.symbol,
          "period:",
          selectedPeriod
        );
        const data = await fetchStockHistory(
          params.symbol,
          parseInt(selectedPeriod)
        );
        console.log("Received historical data:", data);
        setHistoricalData(data);
      } catch (error) {
        console.error("Failed to fetch historical data:", error);
        setError("Failed to load historical data. Please try again later.");
      } finally {
        setLoading(false);
      }
    };

    loadHistoricalData();
  }, [params.symbol, selectedPeriod]);

  return (
    <main className="container mx-auto p-4">
      <Card>
        <CardHeader>
          <CardTitle className="text-2xl font-bold">
            {params.symbol} Historical Data
          </CardTitle>
        </CardHeader>
        <CardContent>
          <div className="space-y-4">
            <div className="flex justify-between items-center">
              <ToggleGroup
                type="single"
                value={selectedPeriod}
                onValueChange={(value) => value && setSelectedPeriod(value)}
              >
                <ToggleGroupItem
                  value="30"
                  className="px-6 py-2 data-[state=on]:bg-blue-100 data-[state=on]:text-blue-800"
                >
                  30 Days
                </ToggleGroupItem>
                <ToggleGroupItem
                  value="60"
                  className="px-6 py-2 data-[state=on]:bg-blue-100 data-[state=on]:text-blue-800"
                >
                  60 Days
                </ToggleGroupItem>
                <ToggleGroupItem
                  value="90"
                  className="px-6 py-2 data-[state=on]:bg-blue-100 data-[state=on]:text-blue-800"
                >
                  90 Days
                </ToggleGroupItem>
              </ToggleGroup>
            </div>

            {loading ? (
              <div className="text-center py-8">Loading historical data...</div>
            ) : error ? (
              <div className="text-center py-8 text-red-600">{error}</div>
            ) : historicalData.length === 0 ? (
              <div className="text-center py-8">
                No historical data available
              </div>
            ) : (
              <div className="rounded-md border">
                <Table>
                  <TableHeader>
                    <TableRow>
                      <TableHead>Date</TableHead>
                      <TableHead>Open</TableHead>
                      <TableHead>High</TableHead>
                      <TableHead>Low</TableHead>
                      <TableHead>Close</TableHead>
                      <TableHead>Volume</TableHead>
                      <TableHead>RSI</TableHead>
                      <TableHead>MA44</TableHead>
                      <TableHead>BB Upper</TableHead>
                      <TableHead>BB Lower</TableHead>
                    </TableRow>
                  </TableHeader>
                  <TableBody>
                    {historicalData.map((data) => {
                      const date = new Date(data.date);
                      const prevClose =
                        historicalData[historicalData.indexOf(data) + 1]?.close;
                      const change = prevClose
                        ? ((data.close - prevClose) / prevClose) * 100
                        : 0;

                      return (
                        <TableRow key={data.date}>
                          <TableCell>{date.toLocaleDateString()}</TableCell>
                          <TableCell>₹{data.open.toLocaleString()}</TableCell>
                          <TableCell>₹{data.high.toLocaleString()}</TableCell>
                          <TableCell>₹{data.low.toLocaleString()}</TableCell>
                          <TableCell>
                            <div
                              className={
                                change >= 0 ? "text-green-600" : "text-red-600"
                              }
                            >
                              ₹{data.close.toLocaleString()}
                              <span className="text-xs ml-1">
                                ({change >= 0 ? "+" : ""}
                                {change.toFixed(2)}%)
                              </span>
                            </div>
                          </TableCell>
                          <TableCell>{data.volume.toLocaleString()}</TableCell>
                          <TableCell>
                            <div className="flex items-center space-x-1">
                              <span>{data.indicators.rsi.toFixed(1)}</span>
                              {data.indicators.rsi > 50 ? (
                                <TrendingUp className="w-4 h-4 text-green-500" />
                              ) : (
                                <TrendingDown className="w-4 h-4 text-red-500" />
                              )}
                            </div>
                          </TableCell>
                          <TableCell>
                            ₹{data.indicators.ma_44.toLocaleString()}
                          </TableCell>
                          <TableCell>
                            ₹{data.indicators.bb_upper.toLocaleString()}
                          </TableCell>
                          <TableCell>
                            ₹{data.indicators.bb_lower.toLocaleString()}
                          </TableCell>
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
