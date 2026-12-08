#!/usr/bin/env bash
# Smoke test da API: espera pelo /health e faz um pedido ao /classify.
# Uso: scripts/smoke_test.sh [URL] [PAYLOAD]
# Usado no CI (build-images) e no deploy da VM2.
set -euo pipefail

URL=${1:-http://localhost:8000}
PAYLOAD=${2:-tests/fixtures/sample_request.json}

for i in $(seq 1 30); do
  curl -fsS "$URL/health" >/dev/null && break
  if [ "$i" = 30 ]; then
    echo "health falhou em $URL"
    exit 1
  fi
  sleep 2
done

# X-Smoke-Test: a API responde normalmente, mas não regista nem conta este pedido
OUT=$(curl -fsS -X POST "$URL/classify" -H 'Content-Type: application/json' \
  -H 'X-Smoke-Test: deploy' -d @"$PAYLOAD")
echo "$OUT"

echo "$OUT" | python3 -c '
import json, sys
r = json.load(sys.stdin)["classifications"]
assert r, "lista de classificações vazia"
assert set(r) <= {"on_time", "moderate_delay", "severe_delay"}, f"classes inesperadas: {set(r)}"
'
echo "smoke test OK"
