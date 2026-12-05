# Stock Screener Frontend

Next.js 15 / React 19 / TypeScript. See the [root README](../README.md) for the full
backend and frontend startup instructions.

```bash
pnpm install --frozen-lockfile
pnpm dev
```

Open http://localhost:3000 with the API running on port 8000. Use pnpm 10 as pinned
in `package.json`. Optional `NEXT_PUBLIC_API_URL` in `.env.local` sets the API origin;
WebSocket connections use the same origin. Restart or rebuild after changing it.

The dashboard labels sample data, filters BUY/SELL/HOLD signals, and links to
`/stock/[symbol]` for 30/60/90-day price and indicator history. Older
`/stocks/[symbol]` URLs redirect to that route.

Checks: `pnpm lint`, `pnpm typecheck`, `pnpm build`, and `pnpm test:e2e`.
Browser tests require `pnpm exec playwright install chromium` and a Python virtual
environment; see the root README for details. Tests launch both servers, so ports
13000/18000 must be free (normal development servers can keep running). `pnpm start` requires a successful production build.
