#!/usr/bin/env bash
# Backup diário da base de dados do MLflow (Postgres) na VM1.
#
# Uso:    infra/vm1/backup.sh
# Cron:   0 3 * * * /srv/laia/repo/infra/vm1/backup.sh >> /srv/laia/backups/backup.log 2>&1
# Restaurar (ver docs/runbook.md):
#   gunzip -c /srv/laia/backups/mlflow_AAAA-MM-DD.sql.gz | docker compose exec -T db psql -U mlflow mlflow
set -euo pipefail

BACKUP_DIR=${BACKUP_DIR:-/srv/laia/backups}
KEEP_DAYS=${KEEP_DAYS:-14}

# Corre a partir da pasta deste script (infra/vm1), para o docker compose usar o
# compose.yaml e o projeto laia-vm1 certos, mesmo quando chamado pelo cron.
cd "$(dirname "$0")"

mkdir -p "$BACKUP_DIR"
OUT="$BACKUP_DIR/mlflow_$(date +%F).sql.gz"
TMP="$OUT.tmp"

# Escreve primeiro num ficheiro temporário: se o pg_dump falhar a meio, não fica
# um backup partido com o nome de um backup bom.
trap 'rm -f "$TMP"' EXIT
docker compose exec -T db pg_dump -U mlflow mlflow | gzip > "$TMP"
gzip -t "$TMP"
mv "$TMP" "$OUT"

# Apaga os backups com mais de KEEP_DAYS dias.
find "$BACKUP_DIR" -name 'mlflow_*.sql.gz' -mtime +"$KEEP_DAYS" -delete

echo "$(date '+%F %T') backup OK: $OUT ($(du -h "$OUT" | cut -f1))"
