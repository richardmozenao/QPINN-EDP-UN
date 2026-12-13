#!/usr/bin/env bash
# supervisar.sh — lanzador resiliente para corridas largas (barrido, réplica).
#
# Uso:  ./supervisar.sh <descripcion> <max_intentos> <timeout_min> <comando...>
# Ej:   ./supervisar.sh "barrido heat n=2..8" 3 480 ./barrido_aporte.py --problem heat ...
#
# Garantías:
#   - Si el comando FALLA (rc!=0), reintenta hasta <max_intentos> veces.
#     El barrido es reanudable (salta los JSON ya escritos), así que cada
#     reintento continúa donde quedó.
#   - Si el comando se CUELGA (sin terminar), <timeout_min> lo mata (rc=124)
#     y se reintenta: una corrida colgada ya no se pierde en silencio.
#   - Al final (éxito o fallo) deja aviso garantizado: aviso de escritorio
#     (notify-send), campana, marca en <desc>_estado.txt y línea FINAL/FALLÓ
#     en el log con timestamps.
#
# El log por stdout+stderr se escribe en <desc>_supervisor.log (append).
set -u
DESC="${1:?descripcion}"; MAX="${2:?max intentos}"; TMO="${3:?timeout min}"; shift 3
LOG="${DESC}_supervisor.log"
ESTADO="${DESC}_estado.txt"
TS() { date '+%Y-%m-%d %H:%M:%S'; }

avisar() {  # $1 = mensaje
  echo "[$(TS)] $1" >>"$LOG"
  echo "$1" >"$ESTADO"
  notify-send -u critical "QPINN $DESC" "$1" 2>/dev/null || true
  printf '\a'  # campana
}

echo "[$(TS)] SUPERVISOR inicio: intentos<=$MAX timeout=${TMO}min cmd: $*" >>"$LOG"
rc=1
for i in $(seq 1 "$MAX"); do
  echo "[$(TS)] intento $i/$MAX" >>"$LOG"
  timeout "${TMO}m" "$@" >>"$LOG" 2>&1
  rc=$?
  if [ "$rc" -eq 0 ]; then
    avisar "FINALIZADO OK — $DESC (intento $i)"
    exit 0
  fi
  if [ "$rc" -eq 124 ]; then
    echo "[$(TS)] intento $i: TIMEOUT ${TMO}min (proceso colgado, se mata)" >>"$LOG"
  else
    echo "[$(TS)] intento $i: falló con rc=$rc" >>"$LOG"
  fi
  sleep 15
done
avisar "FALLÓ tras $MAX intentos — $DESC (último rc=$rc, revisa $LOG)"
exit "$rc"
