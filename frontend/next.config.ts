import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  // Keep browser-test artifacts separate from a running development server.
  distDir: process.env.NEXT_DIST_DIR || ".next",
};

export default nextConfig;
