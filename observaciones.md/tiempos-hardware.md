# Tiempos y hardware — tablas para la metodología del `.tex`

> Datos medidos en las corridas reales del proyecto (semilla 42, 150 iteraciones
> L-BFGS, `float64`). Todas las cifras salen de los `*_metrics.json` de `outputs/`
> y `outputs_aporte/`.

## 1. Hardware y software

| Ítem | Equipo local (referencia CPU) | omarchy (corridas GPU) |
|---|---|---|
| CPU | Intel i5-1245U, 12 hilos | AMD Ryzen 5 3600, 6 núcleos / 12 hilos |
| RAM | 19 GB | 15 GB |
| GPU | — | NVIDIA GeForce RTX 3070, 8 GB |
| Acceso | máquina de trabajo | SSH vía Tailscale |
| Python | 3.12.16 (`.venv`) | 3.12.16 (`.venv` con `uv`) |
| PyTorch | 2.15.0+cu132 (solo CPU) | 2.15.0+cu132 (CUDA disponible) |
| PennyLane | 0.45.1 | 0.45.1 |
| `device` en las corridas | `cpu` | `cuda` |

El paper usó un nodo REPACSS (Xeon Gold 6448Y ×64 cores, 512 GB RAM, 4×H100 NVL
94 GB). Nosotros: réplica en CPU (reproducibilidad) + corridas cuánticas del aporte
en la GPU local vía `ssh omarchy`.

## 2. Protocolo común a todas las corridas

`float64` · L-BFGS `lr=1.0`, `strong_wolfe`, tolerancias `1e-10`/`1e-14` ·
150 iteraciones · semilla 42 · 2400 puntos de colocación (2000 interior /
200 frontera / 200 inicial) · λ_BC = λ_IC = 100 · rejilla de evaluación
401×101 = 40 501 puntos (separada del entrenamiento).

## 3. Tiempos — ecuación del calor (local, CPU)

| Modelo | Tiempo total (s) | s/iteración | Ratio vs classical | Parámetros |
|---|---|---|---|---|
| classical | 112.27 | 0.7485 | 1.00× | 7 851 |
| fnn_te | 1 371.07 | 9.1405 | 12.21× | 236 |
| qnn_te | 1 453.18 | 9.6879 | 12.94× | 88 |

## 4. Tiempos — aporte (OU y Fisher-KPP)

| Problema | Modelo | device | Tiempo total (s) | s/iteración | Ratio vs classical |
|---|---|---|---|---|---|
| OU | classical | cpu | 118.23 | 0.7882 | 1.00× |
| OU | fnn_te | cuda | 894.00 | 5.9600 | 7.56× |
| OU | qnn_te | cuda | 700.39 | 4.6692 | 5.92× |
| Fisher-KPP | classical | cpu | 117.98 | 0.7865 | 1.00× |
| Fisher-KPP | fnn_te | cuda | 1 140.34 | 7.6023 | 9.67× |
| Fisher-KPP | qnn_te | cuda | 1 339.31 | 8.9287 | 11.35× |

**Salvedad:** los 4 modelos cuánticos corrieron **en paralelo** en omarchy
(`OMP_NUM_THREADS=3`), por lo que el s/iter está inflado por la contención de
GPU compartida; sirve para comparar órdenes de magnitud, no para un benchmark
limpio. En secuencial y en CPU local el calor dio 9.14 (fnn) y 9.69 (qnn) s/iter.

## 5. Escalado con número de qubits (calor, CPU local, fase 4)

| Qubits `n` | s/iteración |
|---|---|
| 2 | 1.76 |
| 3 | 3.53 |
| 4 | 9.19 |
| 6 | 44.8 |

(Con esta curva se estimó el barrido completo `n ∈ {2,3,4,6}` × 3 semillas:
≈ 15–21 h en CPU local.)

## 6. Notas para redactar la metodología

- **Reproducibilidad:** el repositorio corre desde cero en CPU sin GPU
  (`device = "cuda" si hay CUDA, si no "cpu"`); la GPU es opcional. Con
  `--device cuda`, `train.py` mueve el estado `|0⟩` que PennyLane fabrica en
  CPU al dispositivo de los parámetros (parche solo-`cuda`, sin efecto en CPU).
- **Sensibilidad al nº de hilos:** `OMP_NUM_THREADS=6` vs hilos por defecto
  cambia el orden de reducción en punto flotante → trayectoria distinta de
  L-BFGS (3608 vs 3612 evaluaciones; L2 1.31e-3 vs 1.55e-3 en el calor).
  Es efecto de **entorno**, no de código: las corridas oficiales usan hilos
  por defecto y así se reprodujo el histórico byte a byte.
- **Pruebas de humo en GPU** (solo calentamiento, no oficiales): `fnn_te`
  5.93 s/iter a 5 iteraciones; `qnn_te` 10.1 s/iter a 3 iteraciones.
- **Costo de las corridas oficiales en total:** calor ≈ 46 min (3 modelos,
  CPU); aporte ≈ 4 min (2 clásicas, CPU) + ~23 min de reloj (4 cuánticas en
  paralelo, GPU).
