#!/bin/sh
# Rebuild and restart the stack. On the server: git pull && sudo sh deploy/release.sh
set -eu
DEPLOY_ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
compose() { sh "$DEPLOY_ROOT/deploy/compose.sh" "$@"; }
test -f "$DEPLOY_ROOT/.env.prod" || { echo 'Missing .env.prod: create it with deploy/make_env.py' >&2; exit 1; }
docker network inspect ticket-edge >/dev/null || { echo 'Missing ticket-edge network' >&2; exit 1; }
compose config --quiet
compose build --pull
compose up -d --wait --wait-timeout 180
compose ps
