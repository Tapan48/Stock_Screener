import type { Metadata, Viewport } from "next";
import "./globals.css";
import { KiteConnection } from "@/components/kite-connection";


export const metadata: Metadata = {
  title: "Stock Screener",
  description: "Real-time stock screener with technical indicators",
};

// The app is always dark; the phone's browser bar matches the page.
export const viewport: Viewport = {
  themeColor: "#0a0a0a",
  colorScheme: "dark",
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en" className="dark">
      <body className="font-sans">
        <KiteConnection>{children}</KiteConnection>
      </body>
    </html>
  );
}
