# Stock Screener API

See the [root README](../../README.md) for complete setup and verification.

Run the dashboard API from the repository root with your virtual environment active:

```bash
DATA_MODE=mock python backend/app/main.py
```

Mock mode is the default and uses bundled instruments and deterministic sample data.
No Kite credentials or generated CSV files are required. It listens on
`http://127.0.0.1:8000`; `/docs` lists routes and `/health` reports the data mode.

Copy `.env.example` to `.env` only when configuring Kite. Live mode requires an
explicit `DATA_MODE=live`, a valid API key/access token, and `instrument_tokens.csv`.
See the root README for preparing the CSV. Live failures do not fall back to mock
prices. The legacy `mom15stocks.py` and `live_ticks.py` scripts remain separate.
