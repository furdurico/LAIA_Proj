#!/usr/bin/env bash
# Deploy na VM2 com smoke test e rollback (D8). Corre no runner da VM2 (D3).
#
# Uso:
#   scripts/deploy.sh staging <imagem>      põe a imagem no serve-staging (:8001)
#   scripts/deploy.sh production [imagem]   põe no serve-prod (:8000); por omissão,
#                                           a última imagem que passou em staging
#
# Estado em /srv/laia/state (ou STATE_DIR):
#   <alvo>.image      imagem que o compose deve correr nesse serviço
#   <alvo>.last_good  última imagem que passou no smoke test nesse serviço
#
# Se o smoke test falhar, volta à <alvo>.last_good anterior e sai com 1,
# para o workflow ficar vermelho.
set -euo pipefail

TARGET=${1:?uso: deploy.sh staging|production [imagem]}
IMAGE=${2:-}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
STATE=${STATE_DIR:-/srv/laia/state}
COMPOSE=(docker compose -f "$ROOT/infra/vm2/compose.yaml")
SUMMARY=${GITHUB_STEP_SUMMARY:-/dev/null}
mkdir -p "$STATE"

case "$TARGET" in
  staging)
    SVC=serve-staging
    PORT=8001
    ;;
  production)
    SVC=serve-prod
    PORT=8000
    # Build once, deploy many: produção recebe a imagem que passou em staging
    IMAGE=${IMAGE:-$(cat "$STATE/staging.last_good" 2>/dev/null || true)}
    ;;
  *)
    echo "alvo inválido: $TARGET (usar staging ou production)"
    exit 2
    ;;
esac

if [ -z "$IMAGE" ]; then
  echo "sem imagem para $TARGET (em produção, ainda nenhuma passou em staging)"
  exit 2
fi

PREV=$(cat "$STATE/$TARGET.last_good" 2>/dev/null || true)

# Arranca (ou recria) só o serviço do alvo. As duas variáveis são sempre definidas
# a partir dos ficheiros de estado, para o compose não mexer no outro serviço.
up() {
  SERVE_IMAGE_STAGING=$(cat "$STATE/staging.image" 2>/dev/null || echo busybox)
  SERVE_IMAGE_PROD=$(cat "$STATE/production.image" 2>/dev/null || echo busybox)
  export SERVE_IMAGE_STAGING SERVE_IMAGE_PROD
  "${COMPOSE[@]}" up -d --no-deps --force-recreate "$SVC"
}

echo "deploy $TARGET: $IMAGE (anterior: ${PREV:-nenhuma})"
echo "$IMAGE" > "$STATE/$TARGET.image"
up

if (cd "$ROOT" && bash scripts/smoke_test.sh "http://localhost:$PORT"); then
  # Aviso, sem falhar: o /health deve dizer a versão que está na label da imagem.
  # Só funciona depois de a API devolver model_version (divergência 5 do contrato).
  WANT=$(docker image inspect -f '{{index .Config.Labels "model_version"}}' "$IMAGE" 2>/dev/null || true)
  GOT=$(curl -fsS "http://localhost:$PORT/health" | jq -r '.model_version // empty' 2>/dev/null || true)
  if [ -n "$WANT" ] && [ "$WANT" != "$GOT" ]; then
    echo "AVISO: o /health diz a versão '${GOT:-nenhuma}', a imagem tem a '$WANT'"
  fi

  echo "$IMAGE" > "$STATE/$TARGET.last_good"
  echo "deploy $TARGET OK: $IMAGE" | tee -a "$SUMMARY"
else
  echo "smoke test falhou em $TARGET; rollback para ${PREV:-nada}" | tee -a "$SUMMARY"
  "${COMPOSE[@]}" logs --tail 50 "$SVC" || true
  if [ -n "$PREV" ]; then
    echo "$PREV" > "$STATE/$TARGET.image"
    up
  else
    # Não há versão boa anterior: não deixa a imagem partida a correr
    "${COMPOSE[@]}" stop "$SVC"
  fi
  exit 1
fi
