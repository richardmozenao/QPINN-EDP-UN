# Grid n × semilla en `lab` (FNN-TE, calor 1D)

Corrida de cómputo lanzada el **13-dic-2026 23:38** en `ssh lab`
(i9-14900, 32 hilos, 62 GB RAM, RTX 2000 Ada 16 GB) con presupuesto de
**9,5 h** (deadline anclado: `outputs/barrido_qubits_seeds/deadline.epoch`,
13-dic 23:38 → **14-dic 09:08**).

## Qué se está midiendo

El barrido original (`outputs/barrido/`) tenía **una sola semilla por `n`**, y
eso no permite separar el efecto del número de qubits del de la realización
aleatoria. Este grid cruza las dos dimensiones:

| | |
|---|---|
| modelo | `fnn_te` (FNN-TE-QPINN) |
| `n` | 2, 3, 4, 5, 6, 7 |
| semillas CPU | **42, 0…11** (una semilla = un bloque) |
| semillas GPU | **42** (solo calibración, no cuenta como bloque) + **100…105** |
| `λ` | 10 · `L` = 3 · 150 pasos L-BFGS (`strong_wolfe`) |
| colocación | 2400 (2000 interior / 200 BC / 200 IC) |
| evaluación | rejilla 401×101 = 40 501 puntos, `float64`, `default.qubit`, `backprop` |

Cada trabajo es exactamente la configuración del barrido original, así que los
números son comparables con los ya publicados en el informe.

## Cómo está organizado

```
outputs/barrido_qubits_seeds/            # bloque CPU (principal)
├── fnn_te_n5_seed7_metrics.json         # resultado de cada corrida
├── fnn_te_n5_seed7_loss.csv|_ckpt.pt|_loss.png
├── resumen.csv                          # consolidado (se reescribe)
├── grid.log                             # append-only, un renglón por evento
├── estado.txt                           # foto del avance (se reescribe)
├── deadline.epoch                       # ancla del presupuesto
├── logs/n5_seed7.log                    # salida de cada train.py
└── gpu/                                 # bloque GPU (mismos nombres)
```

Procesos: **8 workers × 3 hilos** en CPU (deja 8 hilos libres para el sistema)
y **1 worker × 2 hilos** en GPU. Un `train.py` por trabajo.

**El segundo pool CPU (`cpu2`, semillas 20-29, solo n=2..6) se retiró a las
05:00**: con 12 procesos (36 hilos) la máquina quedaba sobrecargada, los
trabajos iban 1,5–2× más lentos y `n=4` empezó a superar su timeout de 54 min
(dos `TIMEOUT` a las 04:36 y 04:47). Con 8 workers × 3 hilos = 24 hilos sobre
32 el ritmo vuelve al nominal y los `n=4` caben. Las semillas 20-29 quedan
parciales y no entran en el test.

## Garantías de robustez (y qué hacer si algo falla)

- **Reanudable**: si `*_metrics.json` existe, el trabajo se salta. Nada se
  borra nunca. Relanzar el supervisor continúa donde quedó.
- **Presupuesto anclado**: el deadline se lee de `deadline.epoch`; relanzar
  **no** reinicia el reloj. Un trabajo solo arranca si su duración estimada
  (×1,35) cabe antes del deadline, y su timeout nunca pasa del deadline, así
  que la corrida no se extiende más allá de lo presupuestado.
- **Supervisor**: `scripts/correr_grid.sh` relanza el orquestador hasta 20 veces si
  muere (OOM, excepción). Corre dentro de `tmux`, así que un corte de ssh no
  lo mata.
- **Guarda de memoria, en dos capas**:
  1. *Por pool*: máximo 4 trabajos con `n ≥ 6` simultáneos en el pool principal
     (4 en `cpu2` no aplica: 2 workers, 1 pesado).
  2. *Global* (`--mem-reserve`): antes de arrancar un trabajo se lee
     `MemAvailable` de `/proc/meminfo` y se exige
     `MemAvailable − RAM_estimada(n) ≥ 7 GB`. Como lee la memoria real, ve
     también lo que consumen **los otros pools** (los semáforos son por
     proceso y no se ven entre sí). Estimaciones medidas (`--rss`):
     n=2 0,7 GB · n=3 0,8 · n=4 1,2 · n=5 2,0 · n=6 4,0 · n=7 9,0.
     Si no cabe, el worker no arranca: lo registra en `grid.log`
     (`en espera: MemAvailable ...`) y reintenta cada 5 s. Al llegar el
     deadline, la cola se descarta: es preferible terminar con 2 bloques
     menos que con el kernel matando un trabajo de 4 h.
     Probado con una reserva imposible (`--mem-reserve 999`): no arrancó
     nada y no perdió la cola hasta el deadline.
  3. El scheduler **salta de cola**: si el siguiente trabajo es pesado y no hay
     hueco (de RAM o de semáforo), el worker toma el primer trabajo ligero que
     sí quepa, en vez de quedarse parado.
- **Orden por bloques**: primero la semilla 42 completa, luego 0, 1, …; dentro
  de cada bloque, lo más caro (`n=7`) primero. Si el presupuesto corta, corta
  por bloques completos y no deja huecos repartidos.

### Ver el avance

```bash
ssh lab 'cd ~/Work/QPINN-EDP-UN && cat outputs/barrido_qubits_seeds/estado.txt'
ssh lab 'tail -20 ~/Work/QPINN-EDP-UN/outputs/barrido_qubits_seeds/grid.log'
ssh lab 'tmux attach -t grid_qubits'     # Ctrl-b d para salir sin matarlo
```

### Si el tmux murió (reboot, `kill`)

```bash
ssh lab 'cd ~/Work/QPINN-EDP-UN && tmux new-session -d -s grid_qubits -n cpu \
  "bash scripts/correr_grid.sh scripts/grid_args_cpu.txt outputs/barrido_qubits_seeds 2>&1 | tee -a outputs/barrido_qubits_seeds/logs/supervisor_cpu.log"'
# y, si toca, la ventana de GPU:
ssh lab 'cd ~/Work/QPINN-EDP-UN && tmux new-window -t grid_qubits -n gpu \
  "bash scripts/correr_grid.sh scripts/grid_args_gpu.txt outputs/barrido_qubits_seeds/gpu 2>&1 | tee -a outputs/barrido_qubits_seeds/gpu/logs/supervisor_gpu.log"'
```

El deadline sigue siendo el mismo: si se relanza después de las 09:08, no
arranca nada (correcto: el presupuesto se agotó).

### Traer los resultados

```bash
./scripts/pull_resultados_lab.sh          # JSON/CSV/PNG (sin logs)
./scripts/pull_resultados_lab.sh --logs   # además, los logs por trabajo
```

## Análisis (cuando termine)

```bash
./scripts/pull_resultados_lab.sh
.venv/bin/python scripts/analizar_grid_qubits.py --dirs outputs/barrido_qubits_seeds
.venv/bin/python scripts/analizar_grid_qubits.py --dirs outputs/barrido_qubits_seeds/gpu
# conjunto (bloquea por dispositivo+semilla, que es lo correcto aquí):
.venv/bin/python scripts/analizar_grid_qubits.py \
    --dirs outputs/barrido_qubits_seeds outputs/barrido_qubits_seeds/gpu
```

Reporta, por bloque completo (misma semilla en todos los `n`):

1. tabla por `n`: N, mediana, min, max, IQR, max/min;
2. **test de Friedman** (efecto de `n` bloqueando por semilla) — la prueba que
   corresponde a este diseño;
3. **ganador por semilla** + test binomial: si `n=5` fuera el mejor, debería
   ganar en la mayoría de las semillas; bajo H0 gana 1 de cada 6;
4. post-hoc pareado `n=5` vs el resto (Wilcoxon de rangos con signo).

Interpretación prevista:

- Si `n=5` gana en ~1 de cada 6 semillas (como cualquier otro `n`) → **H1
  (cuenca favorable)**: el mínimo del barrido era la lotería de la semilla.
- Si gana en casi todas → **H2 (efecto real pequeño)**: hay algo en 5 qubits
  que este diseño sí resuelve, y hay que buscarlo.
- Si la mediana por `n` baja monótonamente con `n` → el barrido original
  estaba dominado por el ruido y la tendencia real es otra.

## Coste medido (piloto de 5 épocas, 8 procesos × 3 hilos)

| `n` | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|
| 5 épocas | 15 s | 36 s | 58 s | 116 s | 182 s | ~350 s |
| RSS | 0,6 GB | 0,7 GB | 1,1 GB | 1,9 GB | 3,8 GB | ~7,5 GB |
| 150 épocas (est.) | 8 min | 18 min | 29 min | 60 min | 1,5 h | ~3 h |

Con eso caben ~12 bloques de semilla completos en 9,5 h de CPU (6 bloques si
la máquina va a la mitad). El GPU añade ~4–6 bloques si el `torch` con CUDA
termina de instalarse.
