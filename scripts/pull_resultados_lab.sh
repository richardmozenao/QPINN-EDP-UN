#!/usr/bin/env bash
# Pull de resultados: lab → local. SIN --delete (regla de seguridad: un remoto
# vacío jamás borra lo local). Idempotente: se puede correr las veces que haga
# falta, incluso con el grid aún corriendo (los JSON se escriben de una vez).
#
# Uso:
#   scripts/pull_resultados_lab.sh        # trae outputs/barrido_qubits_seeds
#   scripts/pull_resultados_lab.sh --logs # incluye los logs por trabajo
set -euo pipefail
cd "$(dirname "$0")/.."

EXCLUIR=(--exclude 'logs/')
if [[ "${1:-}" == "--logs" ]]; then
  EXCLUIR=()
fi

mkdir -p outputs/barrido_qubits_seeds
rsync -a "${EXCLUIR[@]}" \
  "lab:Work/QPINN-EDP-UN/outputs/barrido_qubits_seeds/" \
  "outputs/barrido_qubits_seeds/"
echo "pull: OK"
ls -1 outputs/barrido_qubits_seeds/*_metrics.json 2>/dev/null | wc -l
