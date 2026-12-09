"""Create the server's private .env.prod from your local backend/app/.env, without printing any value.

    python3 deploy/make_env.py --host your-name.duckdns.org

Copies the Kite keys, passwords and Telegram settings, switches to live mode for that
HTTPS address and adds a random session secret. Copy the result to the server with scp.
With APP_USERS=tapan,mom it copies each person's APP_PASSWORD_<NAME>, API_KEY_<NAME>,
API_SECRET_<NAME> and TELEGRAM_CHAT_ID_<NAME>.
"""

import argparse
import os
from pathlib import Path
import secrets

ROOT = Path(__file__).resolve().parents[1]
SHARED = ["TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID"]


def wanted_keys(values):
    """(keys to copy, required keys, password keys) for one person or for everyone in APP_USERS."""
    users = [name.strip().lower() for name in values.get("APP_USERS", "").split(",") if name.strip()]
    if not users:
        required = ["API_KEY_TAPAN", "API_SECRET_TAPAN", "APP_PASSWORD"]
        return required + SHARED, required, ["APP_PASSWORD"]
    required = [f"{key}_{name.upper()}" for name in users for key in ("APP_PASSWORD", "API_KEY", "API_SECRET")]
    optional = [f"TELEGRAM_CHAT_ID_{name.upper()}" for name in users]
    return ["APP_USERS", *required, *optional, *SHARED], required, [f"APP_PASSWORD_{name.upper()}" for name in users]


def read_env(path):
    values = {}
    for line in path.read_text().splitlines():
        key, separator, value = line.strip().partition("=")
        if separator and not key.startswith("#"):
            value = value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
                value = value[1:-1]
            values[key.strip()] = value
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host", required=True, help="public hostname, e.g. my-screener.duckdns.org")
    parser.add_argument("--source", type=Path, default=ROOT / "backend/app/.env")
    parser.add_argument("--output", type=Path, default=ROOT / ".env.prod")
    args = parser.parse_args()

    host = args.host.strip().lower()
    if not host or any(c not in "abcdefghijklmnopqrstuvwxyz0123456789-." for c in host) or "." not in host:
        parser.error("Expected a bare hostname like my-screener.duckdns.org")
    values = read_env(args.source)
    copied, required, passwords = wanted_keys(values)
    missing = [key for key in required if not values.get(key)]
    if missing:
        parser.error(f"{args.source} is missing: {', '.join(missing)}")
    short = [key for key in passwords if len(values[key]) < 16]
    if short:
        parser.error(f"Too short for a public server, use 16+ random characters: {', '.join(short)}")

    settings = {
        "PUBLIC_HOST": host,
        "DATA_MODE": "live",
        "FRONTEND_URL": f"https://{host}",
        "KITE_REDIRECT_URL": f"https://{host}/api/auth/kite/callback",
        "APP_SESSION_SECRET": secrets.token_hex(32),
        **{key: values[key] for key in copied if values.get(key)},
    }
    if any(c in value for value in settings.values() for c in "'\n\r$"):
        parser.error("A setting contains a quote, newline or '$'; change it and try again")
    try:
        with open(args.output, "x", opener=lambda path, flags: os.open(path, flags, 0o600)) as stream:
            stream.write("".join(f"{key}='{value}'\n" for key, value in settings.items()))
    except FileExistsError:
        parser.error(f"{args.output} already exists; delete it first to make a new one")
    print(f"Created {args.output} for https://{host} (values not shown).")


if __name__ == "__main__":
    main()
