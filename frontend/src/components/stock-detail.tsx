import { Button } from "@/components/ui/button";
import { Card, CardContent } from "@/components/ui/card";
import {
  Dialog,
  DialogContent,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { StockData } from "@/lib/api";
import { History, Minus, TrendingDown, TrendingUp } from "lucide-react";
import { useRouter } from "next/navigation";

interface StockDetailProps {
  stock: StockData | null;
  isOpen: boolean;
  onClose: () => void;
}

export function StockDetail({ stock, isOpen, onClose }: StockDetailProps) {
  const router = useRouter();

  if (!stock) return null;

  const handleViewHistory = () => {
    onClose();
    router.push(`/stock/${stock.symbol}`);
  };

  return (
    <Dialog open={isOpen} onOpenChange={onClose}>
      <DialogContent className="max-w-3xl">
        <DialogHeader>
          <DialogTitle className="text-2xl font-bold flex items-center justify-between">
            <div className="flex items-center gap-2">
              {stock.symbol}
              <span
                className={`text-lg ${
                  stock.change >= 0 ? "text-green-400" : "text-red-400"
                }`}
              >
                ({stock.change >= 0 ? "+" : ""}
                {stock.change_percent.toFixed(2)}%)
              </span>
            </div>
            <Button
              variant="outline"
              className="flex items-center gap-2 text-base font-normal text-blue-400 hover:text-blue-300 hover:bg-blue-500/10"
              onClick={handleViewHistory}
            >
              <History className="w-4 h-4" />
              View Historical Data
            </Button>
          </DialogTitle>
        </DialogHeader>

        <div className="grid grid-cols-2 gap-4">
          <Card>
            <CardContent className="pt-6">
              <h3 className="text-lg font-semibold mb-4">Price Information</h3>
              <div className="space-y-2">
                <div className="flex justify-between">
                  <span className="text-muted-foreground">Current Price</span>
                  <span className="font-medium">
                    ₹{stock.close.toLocaleString("en-IN")}
                  </span>
                </div>
                <div className="flex justify-between">
                  <span className="text-muted-foreground">Change</span>
                  <span
                    className={`font-medium ${
                      stock.change >= 0 ? "text-green-400" : "text-red-400"
                    }`}
                  >
                    {stock.change >= 0 ? "+" : ""}
                    {stock.change.toFixed(2)}
                  </span>
                </div>
                <div className="flex justify-between">
                  <span className="text-muted-foreground">Volume</span>
                  <span className="font-medium">
                    {stock.volume.toLocaleString("en-IN")}
                  </span>
                </div>
              </div>
            </CardContent>
          </Card>

          <Card>
            <CardContent className="pt-6">
              <h3 className="text-lg font-semibold mb-4">
                Technical Indicators
              </h3>
              <div className="space-y-2">
                <div className="flex justify-between items-center">
                  <span className="text-muted-foreground">RSI (14)</span>
                  <div className="flex items-center gap-2">
                    <span className="font-medium">
                      {stock.indicators.rsi.toFixed(1)}
                    </span>
                    {stock.indicators.rsi_direction === "ASCENDING" ? (
                      <TrendingUp className="w-4 h-4 text-green-400" />
                    ) : stock.indicators.rsi_direction === "DESCENDING" ? (
                      <TrendingDown className="w-4 h-4 text-red-400" />
                    ) : <Minus className="w-4 h-4 text-muted-foreground" />}
                  </div>
                </div>
                <div className="flex justify-between items-center">
                  <span className="text-muted-foreground">MA (44)</span>
                  <div className="flex items-center gap-2">
                    <span className="font-medium">
                      ₹{stock.indicators.ma_44.toLocaleString("en-IN")}
                    </span>
                    {stock.indicators.ma_44_direction === "ASCENDING" ? (
                      <TrendingUp className="w-4 h-4 text-green-400" />
                    ) : stock.indicators.ma_44_direction === "DESCENDING" ? (
                      <TrendingDown className="w-4 h-4 text-red-400" />
                    ) : <Minus className="w-4 h-4 text-muted-foreground" />}
                  </div>
                </div>
                <div className="flex justify-between items-center">
                  <span className="text-muted-foreground">BB Upper</span>
                  <div className="flex items-center gap-2">
                    <span className="font-medium">
                      ₹{stock.indicators.bb_upper.toLocaleString("en-IN")}
                    </span>
                    {stock.indicators.bb_upper_direction === "ASCENDING" ? (
                      <TrendingUp className="w-4 h-4 text-green-400" />
                    ) : stock.indicators.bb_upper_direction === "DESCENDING" ? (
                      <TrendingDown className="w-4 h-4 text-red-400" />
                    ) : <Minus className="w-4 h-4 text-muted-foreground" />}
                  </div>
                </div>
                <div className="flex justify-between items-center">
                  <span className="text-muted-foreground">BB Lower</span>
                  <div className="flex items-center gap-2">
                    <span className="font-medium">
                      ₹{stock.indicators.bb_lower.toLocaleString("en-IN")}
                    </span>
                    {stock.indicators.bb_lower_direction === "ASCENDING" ? (
                      <TrendingUp className="w-4 h-4 text-green-400" />
                    ) : stock.indicators.bb_lower_direction === "DESCENDING" ? (
                      <TrendingDown className="w-4 h-4 text-red-400" />
                    ) : <Minus className="w-4 h-4 text-muted-foreground" />}
                  </div>
                </div>
              </div>
            </CardContent>
          </Card>
        </div>
      </DialogContent>
    </Dialog>
  );
}
