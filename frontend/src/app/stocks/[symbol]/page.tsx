import { redirect } from "next/navigation";

export default async function StockDetailRedirect({
  params,
}: {
  params: Promise<{ symbol: string }>;
}) {
  const { symbol } = await params;
  redirect(`/stock/${encodeURIComponent(symbol)}`);
}
