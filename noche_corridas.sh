#!/usr/bin/env bash
# Fase D — corrida nocturna completa (omarchy, GPU): réplica oficial + barrido
# + aporte, con la config congelada tras las fases A-C.
#
# Lanzamiento (recomendado, con reintentos y aviso garantizado):
#   ./supervisar.sh noche 3 600 bash noche_corridas.sh
# (timeout 600 min = 10 h por intento; barrido_aporte es reanudable, así que
# un reintento continúa donde quedó.)
#
# EDITAR TRAS LA CONGELACIÓN DE CONFIG: LAM y PTS.
set -u
cd "$(dirname "$0")"
V=.venv/bin/python

# ===== CONFIG CONGELADA (fases A-C) =====
LAM=10                      # λ_BC = λ_IC (C: λ=10 mejoró el L2 clásico 3×)
PTS=(--n-interior 2000 --n-boundary 200 --n-initial 200)   # 2400 pts
QUBITS="2,3,4,5,6,7,8"
# ========================================

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"; }

log "1/3 réplica oficial n=6 (lam=$LAM, pts=${PTS[*]})"
$V train.py --model classical --lam "$LAM" "${PTS[@]}" --device cuda \
   --outdir outputs || log "FALLÓ classical (se continúa)"
$V train.py --model fnn_te --n-qubits 6 --lam "$LAM" "${PTS[@]}" --device cuda \
   --outdir outputs || log "FALLÓ fnn_te n6 (se continúa)"
$V train.py --model qnn_te --n-qubits 6 --lam "$LAM" "${PTS[@]}" --device cuda \
   --outdir outputs || log "FALLÓ qnn_te n6 (se continúa)"

log "2/3 barrido de qubits (reanudable; pde-chunks=8 para n≥7)"
$V barrido_aporte.py --problem heat --qubits "$QUBITS" --lam "$LAM" \
   --epochs 150 --seed 42 --device cuda --pde-chunks 8 \
   --outdir outputs_barrido || log "barrido incompleto (relanzar reanuda)"

log "3/3 aporte: ou y fisher (3 modelos c/u)"
for p in ou fisher; do
  for m in classical fnn_te qnn_te; do
    $V train.py --problem "$p" --model "$m" --lam "$LAM" "${PTS[@]}" \
       --device cuda --outdir outputs_aporte || log "FALLÓ $p/$m (se continúa)"
  done
done

log "NOCHE COMPLETA — revisar outputs/, outputs_barrido/, outputs_aporte/"
