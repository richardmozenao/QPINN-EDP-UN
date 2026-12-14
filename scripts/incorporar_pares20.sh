#!/usr/bin/env bash
# Incorpora los pares de 20 semillas cuando el runner de omarchy termina.
# Lo llama una automatización cada 20 minutos. Es idempotente: si ya está
# INCORPORADO, no hace nada; si faltan semillas, tampoco.
set -euo pipefail
cd "$(dirname "$0")/.."

BASE=outputs/ruido_lab
LOG=$BASE/incorporar.log
mkdir -p "$BASE"
exec 9>"$BASE/incorporar.lock"
flock -n 9 || exit 0

if [ -f "$BASE/INCORPORADO" ]; then
    exit 0
fi

faltan=$(ssh -o ConnectTimeout=15 omarchy '
cd ~/Work/QPINN-EDP-UN || exit 2
for lam in 30 10; do
  for m in classical fnn_te; do
    for s in $(seq 0 19); do
      f=outputs/ruido_lab/lam$lam/${m}_lam${lam}_seed${s}_metrics.json
      [ -f "$f" ] || echo "$lam $m $s"
    done
  done
done' 2>/dev/null || echo "ssh")

if [ -n "$faltan" ]; then
    echo "[$(date '+%F %T')] faltan: $(echo "$faltan" | wc -l) semillas" >> "$LOG"
    exit 0
fi

echo "[$(date '+%F %T')] todo completo; trayendo resultados" >> "$LOG"
rsync -a --ignore-existing --exclude 'logs/' \
    omarchy:Work/QPINN-EDP-UN/outputs/ruido_lab/lam30/ "$BASE/lam30/" >> "$LOG" 2>&1
rsync -a --ignore-existing --exclude 'logs/' \
    omarchy:Work/QPINN-EDP-UN/outputs/ruido_lab/lam10/ "$BASE/lam10/" >> "$LOG" 2>&1

.venv/bin/python scripts/unificar_metricas.py outputs/metricas_todas.csv >> "$LOG" 2>&1
.venv/bin/python scripts/figuras/fig07_pares_1d.py --lam 30 \
    --outdir outputs/figuras >> "$LOG" 2>&1
.venv/bin/python scripts/figuras/fig10_resumen_aporte.py \
    --csv outputs/metricas_todas.csv --outdir outputs/figuras >> "$LOG" 2>&1
if [ -f scripts/analizar_pares_20.py ]; then
    .venv/bin/python scripts/analizar_pares_20.py >> "$LOG" 2>&1
fi

touch "$BASE/INCORPORADO"
echo "[$(date '+%F %T')] incorporado; CSV y figuras regenerados" >> "$LOG"
if command -v notify-send >/dev/null 2>&1; then
    notify-send "QPINN" "Pares de 20 semillas incorporados: CSV y figuras listos"
fi
