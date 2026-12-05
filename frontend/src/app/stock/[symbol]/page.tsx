import StockDetailView from "@/components/stock-detail-view";

export default async function StockDetailPage({
  params,
}: {
  params: Promise<{ symbol: string }>;
}) {
  const { symbol } = await params;
  return <StockDetailView symbol={symbol} />;
}
