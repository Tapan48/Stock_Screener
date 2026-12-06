#!/bin/sh
# docker compose for the production stack, with the private settings file.
set -eu
DEPLOY_ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
exec docker compose --project-name stock-screener \
  --env-file "$DEPLOY_ROOT/.env.prod" \
  -f "$DEPLOY_ROOT/deploy/compose.prod.yml" "$@"
