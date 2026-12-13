#!/usr/bin/env bash
# Sync del código: local → omarchy (GPU). SOLO en esta dirección.
#
# Reglas de seguridad (aprendidas a fuego):
#   - NUNCA usar --delete: un remoto vacío/incompleto jamás borra lo local.
#   - NUNCA sincronizar directorios de resultados desde aquí: los resultados
#     se generan en omarchy (GPU) y se traen con pull_resultados.sh.
#     Los pulls siempre van omarchy → local y TAMPOCO usan --delete.
set -euo pipefail
cd "$(dirname "$0")"

rsync -av \
  --exclude '.venv/' \
  --exclude '.git/' \
  --exclude '__pycache__/' \
  --exclude '*.pyc' \
  --exclude '.ipynb_checkpoints/' \
  --exclude 'outputs/' \
  --exclude 'outputs_aporte/' \
  --exclude 'outputs_barrido/' \
  --exclude 'outputs_notebook/' \
  --exclude 'outputs_previos/' \
  --exclude 'outputs_sens/' \
  --exclude 'outputs_diag/' \
  --exclude 'outputs_diag_gpu*.log' \
  ./ omarchy:Work/QPINN-EDP-UN/

echo "OK: código sincronizado local → omarchy (sin --delete, sin resultados)"
