# Stock Screener

A local dashboard for Indian stock screening with RSI, a 44-period moving average,
Bollinger Bands, and BUY/SELL/HOLD filters. The API is Python/FastAPI; the frontend
is Next.js 15, React 19, TypeScript, and Tailwind CSS.

## Run without Kite (default)

Mock mode works from a fresh checkout without credentials, a network data feed,
or generated CSV files. It uses a bundled ten-stock catalogue and repeatable
sample prices/holdings. Both the dashboard and history view label these as sample
data. INFY and SBIN provide example BUY and SELL signals; these are demo scenarios,
not trading recommendations. Sample candles do not simulate a moving live market.

Prerequisites: Python 3.11–3.13 (tested with 3.13), Node.js 20 or newer, and pnpm 10.
Dependency installation needs internet access; running mock mode does not.

From the repository root, in terminal one:

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r backend/requirements.txt
DATA_MODE=mock python backend/app/main.py
```

Use `python3` instead if it points to a supported Python version. If you already
have a working `backend/venv`, you can use its Python executable instead.

In terminal two:

```bash
cd frontend
pnpm install --frozen-lockfile
pnpm dev
```

Open **http://localhost:3000**. API health: **http://localhost:8000/health**.
Interactive API docs: **http://localhost:8000/docs**. Stop either server with Ctrl+C.
Keep ports 3000 and 8000 available. Start the API before opening the dashboard.

`pnpm dev` runs development mode. For production locally, use `pnpm build` followed
by `pnpm start`. The frontend defaults to `http://localhost:8000`; set
`NEXT_PUBLIC_API_URL` in `frontend/.env.local` if the API runs elsewhere and restart
(or rebuild for production). Its WebSocket URL is derived from the same setting.

## Optional Kite mode

Mock mode is the default even if Kite credentials already exist. To opt in, copy
`backend/app/.env.example` to `backend/app/.env`, set `DATA_MODE=live`, and provide
`API_KEY_TAPAN` and a valid `ACCESS_TOKEN_TAPAN`. `API_SECRET_TAPAN` is reserved for
obtaining access tokens; this app does not yet implement the login flow.

Live mode also needs a current `backend/app/instrument_tokens.csv`. If you have a
current NSE instrument dump named `nse_instruments_unclean.csv`, generate it with:

```bash
cd backend/app
../../.venv/bin/python clean_nse_data.py
../../.venv/bin/python extract_instrument_tokens.py
```

The scripts expect the raw dump in their working directory. CSV files are local
and ignored by Git. The bundled demo catalogue is only used in mock mode.

Then run `python backend/app/main.py` from the root with your virtual environment
active. An explicit `DATA_MODE=mock` shell setting overrides `.env`. Live startup
reports missing credentials, missing instrument data, and history/holdings fetch
failures; it does not silently substitute sample prices. Real Kite operation
requires an active subscription and valid token and has not been verified as part
of the offline startup work. Signals use daily historical candles.

Never commit `.env` files or credentials.

## Verification

From the root, with the virtual environment active:

```bash
python -m pip install -r backend/requirements-dev.txt
python -m unittest discover -s backend/tests -v
```

Frontend checks:

```bash
cd frontend
pnpm lint
pnpm typecheck
pnpm build
pnpm exec playwright install chromium
pnpm test:e2e
```

Playwright starts its own mock API and development frontend on ports 18000 and
13000, with separate `.next-e2e` build artifacts. Keep those test ports free. The default test Python
is `../.venv/bin/python` relative to `frontend`. For the older environment, run
`BACKEND_PYTHON=../backend/venv/bin/python pnpm test:e2e` instead.

Coverage includes offline startup with existing credentials and no CSV access,
health and signal contracts, every signal filter, 30/60/90-day history, unknown
symbols, WebSocket cleanup, and recovery from an unavailable backend.

## Main components

- `backend/app/main.py`: API, indicators, signal logic, and WebSocket updates.
- `backend/app/demo_instruments.json`: small bundled catalogue for offline demos.
- `frontend/src/app`: dashboard and stock history routes.
- `backend/app/mom15stocks.py`, `live_ticks.py`: older standalone Kite scripts;
  they are not the dashboard backend and require their own live setup.

Historical replay exists in the legacy script; portfolio-performance backtesting,
automatic order placement, and configurable watchlists are not implemented.
