#!/usr/bin/env bash
# Supervisor de un grid n x semilla. Pensado para correr DENTRO de tmux:
#
#   tmux new-session -d -s grid_qubits -n cpu \
#       'bash ~/Work/QPINN-EDP-UN/scripts/correr_grid.sh scripts/grid_args_cpu.txt outputs/barrido_qubits_seeds'
#
# Relanza `scripts/grid_qubits_seeds.py` si muere (OOM, excepcion, kill), hasta 20
# veces. El grid es reanudable y el deadline esta anclado en
# <outdir>/deadline.epoch (o en el que diga --deadline-file), asi que
# reintentar nunca reinicia el reloj ni repite trabajo ya hecho.
#
# Uso: bash scripts/correr_grid.sh scripts/grid_args_cpu.txt <outdir>
set -uo pipefail
cd "$(dirname "$0")/.."
ARGS_FILE=${1:?uso: scripts/correr_grid.sh <args-file> <outdir>}
if [ ! -f "$ARGS_FILE" ] && [ -f "scripts/$ARGS_FILE" ]; then
  ARGS_FILE="scripts/$ARGS_FILE"
fi
OUTDIR=${2:?uso: scripts/correr_grid.sh <args-file> <outdir>}
PY=.venv/bin/python
mkdir -p "$OUTDIR/logs"

ARGS=($(grep -v '^#' "$ARGS_FILE" | tr '\n' ' '))
echo "[$(date '+%F %T')] supervisor $ARGS_FILE -> $OUTDIR"
echo "[$(date '+%F %T')] args: ${ARGS[*]}"

for i in $(seq 1 20); do
  echo "[$(date '+%F %T')] supervisor: intento $i"
  "$PY" scripts/grid_qubits_seeds.py "${ARGS[@]}" --outdir "$OUTDIR"
  rc=$?
  if [[ $rc -eq 0 ]]; then
    echo "[$(date '+%F %T')] supervisor: fin limpio (rc=0)"
    break
  fi
  echo "[$(date '+%F %T')] supervisor: rc=$rc; reintento en 60 s"
  sleep 60
done
echo "[$(date '+%F %T')] supervisor: saliendo"
