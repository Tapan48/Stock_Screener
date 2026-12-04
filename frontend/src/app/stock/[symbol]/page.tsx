import StockDetailView from "@/components/stock-detail-view";
import { Suspense } from "react";

interface StockDetailPageProps {
  params: { symbol: string };
}

export default function StockDetailPage({ params }: StockDetailPageProps) {
  return (
    <Suspense
      fallback={
        <div className="container mx-auto p-4 text-center">Loading...</div>
      }
    >
      <StockDetailView symbol={params.symbol} />
    </Suspense>
  );
}
