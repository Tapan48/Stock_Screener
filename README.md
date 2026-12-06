# Stock Screener

A local dashboard for Indian stock screening with RSI, a 44-period moving average,
Bollinger Bands, and BUY/SELL/HOLD filters. The API is Python/FastAPI; the frontend
is Next.js 15, React 19, TypeScript, and Tailwind CSS.

Live demo: https://stock-screener-tapan.duckdns.org/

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
by `pnpm start`. The frontend calls the API on port 8000 of whatever host served the
page (`http://localhost:8000` on the Mac); set `NEXT_PUBLIC_API_URL` in
`frontend/.env.local` if the API runs elsewhere and restart (or rebuild for
production). Its WebSocket URL is derived from the same setting.

## Connect Kite (live mode)

Set these once in `backend/app/.env`:

```env
DATA_MODE=live
API_KEY_TAPAN=your_app_key
API_SECRET_TAPAN=your_app_secret
FRONTEND_URL=http://localhost:3000
KITE_REDIRECT_URL=http://localhost:8000/api/auth/kite/callback
```

In the [Kite developer portal](https://developers.kite.trade/), edit your app and
register **exactly** `http://localhost:8000/api/auth/kite/callback` as its Redirect
URL. If you use different hosts/ports, keep the portal setting and
`KITE_REDIRECT_URL` identical, and update `FRONTEND_URL` / the frontend's
`NEXT_PUBLIC_API_URL` accordingly. Use the same browser for the whole login flow.

1. Start the backend and frontend using the commands above, but run
   `python backend/app/main.py` without the `DATA_MODE=mock` override.
2. Open the dashboard and click **Connect Kite**.
3. Complete Zerodha's login and two-factor authentication on Zerodha's website.
4. Kite returns to the backend, which exchanges the request token, saves the access
   token, and loads holdings/history. The dashboard then shows **Kite connected**.

You do not copy tokens into `.env`. The backend saves the token in
`backend/app/.kite-session.json`, with owner-only file permissions (0600), and
reuses a still-valid session after a restart. It never returns an access token or
API secret to the frontend. `.env` and session files are ignored by Git.
`ACCESS_TOKEN_TAPAN` remains an optional migration path for an existing manual
token; the saved session takes precedence, including an expired-session marker.

Sessions expire at the next 6 AM IST cutoff. The backend also checks for broker
revocation periodically. When expired, the app hides live data and offers
**Reconnect Kite**. Login/cancellation errors offer a new attempt; no backend
restart is needed. A valid login with a data-loading failure remains connected,
with a message to reconnect and retry. There is no silent fallback to demo data.

The existing `instrument_tokens.csv` is used if present. If absent, live mode fetches
NSE instruments from Kite after login. The old CSV-cleaning scripts remain optional.
Real market-data access requires the appropriate active Kite subscription.

During market hours, signals follow the live price: every 60 seconds the backend
re-calculates RSI, MA44 and the Bollinger bands with each stock's latest traded
price as today's candle, and the dashboard updates without a restart. Only trades
made today count, so pre-open ticks never invent a new day. Set
`SIGNAL_REFRESH_SECONDS` in `.env` to change the interval.

This is a **single-user local app**: run one backend worker, bound to localhost
(or to your home Wi-Fi with `ALLOW_LAN`, below).
It does not provide separate accounts for multiple dashboard users. Do not expose
this instance publicly. For HTTPS hosting, use HTTPS frontend/callback URLs so the
login state cookie is Secure. Reverse proxies must not log callback query strings;
the app strips them from its own access-log scope and sets no-store/no-referrer.
Never commit or share `.env`, `.kite-session.json`, or login callback URLs.

See [Kite's login documentation](https://kite.trade/docs/connect/v3/user/) for the
request-token exchange. Authentication is independent of market hours; testing
actual price ticks still requires an active feed.

## Watchlist

The **Watchlist** section shows stocks you don't own yet, checked for BUY signals.
Edit it from the dashboard: type a symbol or company name in **Add stock**, pick a
match and click **Add**; use the **×** on a row to remove it. Stocks you already hold
appear under **My holdings** instead and can't be added.

In live mode, changes are saved to `backend/app/watchlist.json` (ignored by Git) and
reloaded on restart. Delete that file to go back to the default list in `main.py`
(`DEFAULT_WATCHLIST`). In mock mode, changes stay in memory and reset on restart, so
a demo never overwrites your saved list.

## Signal alerts

You get an alert when a signal turns into something to act on: a holding turns
**SELL** or **Add more**, or a watchlist stock turns **BUY**. The alert shows the
reason and price and links to the stock's page. Changes back to HOLD/Wait don't alert.

**On your phone, through Telegram** (works with the dashboard closed and the phone
locked, as a normal notification):

1. In Telegram, message **@BotFather**, send `/newbot` and copy the token.
2. Add it to `backend/app/.env`: `TELEGRAM_BOT_TOKEN=...`
3. Open your new bot in Telegram and send it any message.
4. Run `python backend/app/telegram_alerts.py`. It prints `TELEGRAM_CHAT_ID=...`;
   add that line to `.env`.
5. Run it again: you get a test message. Restart the backend.

The backend checks every `SIGNAL_REFRESH_SECONDS` (60 s) in live mode and sends one
message per check. It needs the backend running on your Mac and Kite connected; a
change that happened while it was stopped is sent at the first check after you
reconnect. Demo mode never changes signals, so it sends nothing. Each message (symbol,
signal, price and reason; no quantities or P&L) goes through Telegram's servers.
Keep the bot token in `.env` only.

**In the dashboard:** while it's open, the same alerts pop up with a short chime
(and a buzz on Android) and stay until you dismiss them; the tab title shows the
count, e.g. `(2) Stock Screener`. Browsers may keep the chime silent until you tap
the page once.

## Use it on your phone

On the same Wi-Fi as your Mac, the dashboard works on a phone: each stock shows as a
compact card instead of a wide table row.

1. Add `ALLOW_LAN=true` to `backend/app/.env` and restart the backend
   (`python backend/app/main.py`). It prints the address to open, e.g.
   `Phone access on: open http://192.168.0.8:3000`.
2. Start the frontend as usual with `pnpm dev`; it already listens on your Wi-Fi.
3. On the phone, open that address.
4. Connect Kite **on the Mac** (Kite's redirect goes to the Mac's `localhost`). The
   phone then shows the same live data; after the daily expiry, reconnect on the Mac.

If the Mac's address isn't detected, set it yourself with `LAN_HOST=192.168.x.x`.
Your Mac's Wi-Fi address can change; the backend prints the current one at start.

With `ALLOW_LAN` on and no password, **anyone on that Wi-Fi can open the dashboard**
and see your holdings and edit the watchlist (they never get your Kite token). Set
`APP_PASSWORD` (next section) so only you can, and use it only on a network you trust.

## Password login

Set a password to lock the dashboard, the API and live updates behind a login page:

```bash
# backend/app/.env
APP_PASSWORD=choose-a-long-password
```

Restart the backend. Opening the dashboard (on the Mac or phone) now shows a login
page; after logging in you stay logged in on that device for 30 days
(`APP_SESSION_DAYS` changes this). **Log out** is at the top of every page.

- The browser only keeps a signed, httpOnly cookie; the password is never stored in it.
- Changing `APP_PASSWORD` logs out every device.
- After 5 wrong passwords in 15 minutes, logins from that device are paused for a while.
- The signing key is generated on first use in `backend/app/.app-session-secret`
  (ignored by Git), or set `APP_SESSION_SECRET` yourself.
- With no `APP_PASSWORD`, nothing changes: the dashboard opens without a login.

Set a password before putting the app anywhere other people can reach it.

## Deploy on a server (live mode)

The `deploy/` folder runs live mode with Docker on a Linux server behind HTTPS. It is
set up for an Oracle Always Free VM that already serves other apps: that server's Caddy
owns ports 80/443 and forwards one hostname to these containers over the internal
`ticket-edge` Docker network. Nothing here publishes a port.

1. Point a hostname at the server, e.g. a free `your-name.duckdns.org`.
2. In the Kite developer console, set the redirect URL to
   `https://your-name.duckdns.org/api/auth/kite/callback`. Kite allows one redirect URL,
   so Connect Kite then works only through the server.
3. Set a long `APP_PASSWORD` (16+ random characters) in `backend/app/.env`, then create
   the server's settings. This prints no values:

   ```bash
   python3 deploy/make_env.py --host your-name.duckdns.org   # writes .env.prod (mode 600)
   ```

4. On the server: clone the repo, copy `.env.prod` into it, and start it:

   ```bash
   sudo sh deploy/release.sh     # build, start, wait until healthy
   ```

5. Add the hostname to the front Caddy so it forwards to the containers:

   ```
   your-name.duckdns.org {
   	@backend path /api/* /ws/* /health
   	reverse_proxy @backend screener-api:8000
   	reverse_proxy screener-web:3000
   }
   ```

Updating later: `git pull && sudo sh deploy/release.sh`. Logs: `sudo sh deploy/compose.sh logs -f api`.
The watchlist and the day's Kite session live in the `screener_data` volume, so they
survive restarts. The containers run read-only, as a non-root user, with no Linux
capabilities.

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
pnpm test:auth
pnpm test:login
```

Playwright starts its own mock API and development frontend on ports 18000 and
13000, with separate `.next-e2e` build artifacts. Keep those test ports free. The default test Python
is `../.venv/bin/python` relative to `frontend`. For the older environment, run
`BACKEND_PYTHON=../backend/venv/bin/python pnpm test:e2e` instead.

Coverage includes offline startup with existing credentials and no CSV access,
health and signal contracts, every signal filter, 30/60/90-day history, unknown
symbols, WebSocket cleanup, and recovery from an unavailable backend.

`test:auth` uses a test-only fake broker on ports 18001/13001 and separate
`.next-auth-e2e` artifacts. It exercises cancellation, login, token exchange,
private persistence, restoring a session, expiry and reconnect. It never touches
your Kite account. Never deploy `backend/tests/auth_test_server.py`; its test-only
routes are not included in the normal application.

`test:login` runs a demo-mode API with a test password on ports 18002/13002 and
checks the login page, wrong password, the guarded API and live updates, and log out.
Test servers ignore `APP_PASSWORD`, Telegram and phone-access settings from your
`.env`, and the Kite test server never reads your saved watchlist.

## Main components

- `backend/app/main.py`: API, indicators, signal logic, and WebSocket updates.
- `backend/app/demo_instruments.json`: small bundled catalogue for offline demos.
- `frontend/src/app`: dashboard and stock history routes.
- `backend/app/mom15stocks.py`, `live_ticks.py`: older standalone Kite scripts;
  they are not the dashboard backend and require their own live setup.

Historical replay exists in the legacy script; portfolio-performance backtesting
and automatic order placement are not implemented.
