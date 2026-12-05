# Stock Screener API

See the [root README](../../README.md) for complete setup and verification.

Run the dashboard API from the repository root with your virtual environment active:

```bash
DATA_MODE=mock python backend/app/main.py
```

Mock mode is the default and uses bundled instruments and deterministic sample data.
No Kite credentials or generated CSV files are required. It listens on
`http://127.0.0.1:8000`; `/docs` lists routes and `/health` reports the data mode.

Copy `.env.example` to `.env` when configuring Kite, and set `DATA_MODE=live`,
`API_KEY_TAPAN`, and `API_SECRET_TAPAN`. Register the callback URL shown there in the
Kite developer portal. Start the backend without a token and click **Connect Kite**
on the dashboard. Login automatically exchanges and saves the token. Expired
sessions offer **Reconnect Kite**, without a server restart.

The local session file `.kite-session.json` is ignored by Git and written with
0600 permissions. Run one worker for this single-user local app. See the root README
for security, custom URLs, token migration, tests, and session expiry details.
The legacy `mom15stocks.py` and `live_ticks.py` scripts remain separate and still
use their own environment configuration.
