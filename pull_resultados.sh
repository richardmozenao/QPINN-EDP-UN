#!/usr/bin/env bash
# Pull de resultados: omarchy → local. SIN --delete (regla de seguridad:
# un remoto vacío jamás borra lo local). Idempotente: se puede correr seguido.
#
# Uso: ./pull_resultados.sh            # trae outputs/ outputs_aporte/ outputs_barrido/
set -euo pipefail
cd "$(dirname "$0")"

for d in outputs outputs_aporte outputs_barrido outputs_sens outputs_diag; do
  mkdir -p "$d"
  rsync -a "omarchy:Work/QPINN-EDP-UN/$d/" "$d/"
  echo "pull $d: OK"
done
