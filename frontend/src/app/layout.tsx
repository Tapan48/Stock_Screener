import type { Metadata } from "next";
import "./globals.css";
import { KiteConnection } from "@/components/kite-connection";


export const metadata: Metadata = {
  title: "Stock Screener",
  description: "Real-time stock screener with technical indicators",
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en">
      <body className="font-sans">
        <KiteConnection>{children}</KiteConnection>
      </body>
    </html>
  );
}
