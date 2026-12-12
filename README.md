# QPINN-EDP-UN

Réplica de *Quantum-Assisted Trainable-Embedding Physics-Informed Neural Networks for Parabolic
PDEs* (Tran et al., arXiv:2602.14596) para la clase de computación cuántica (UNAL, 2026):
tres modelos sobre la **ecuación del calor 1D** — PINN clásica (baseline), FNN-TE-QPINN (embedding
clásico) y QNN-TE-QPINN (embedding cuántico) — comparados con la misma pérdida, el mismo
optimizador y los mismos puntos de colocación.

> Nota para agentes: el contexto completo del proyecto está en [`AGENTS.md`](AGENTS.md) y el plan
> en [`Obsidian/plan.md`](Obsidian/plan.md). La rúbrica está en `Obsidian/rubrica.md`.

## Requisitos

- **Python 3.12** (misma versión que usa Google Colab; el resto del sistema no importa).
- **CPU suficiente** — el repo está pensado para correr desde cero en una máquina sin GPU
  (reproducibilidad: la rúbrica no asume que todo el mundo tenga GPU). Desarrollado y probado en
  un i5-1245U de 12 hilos con 19 GB RAM.
- GPU NVIDIA **opcional**: acelera las corridas pesadas (barrido de qubits, 3 semillas, 2D);
  no es requisito para ningún entregable.
- [`uv`](https://docs.astral.sh/uv/) para montar el entorno rápido (alternativa: `venv` + `pip`).

## Montar el entorno (local)

```bash
# 1. Crear el venv con Python 3.12
uv venv .venv --python 3.12
source .venv/bin/activate

# 2. Instalar dependencias
#    CPU (recomendado si no hay GPU NVIDIA, evita bajar ~2.5 GB de CUDA):
uv pip install torch --index-url https://download.pytorch.org/whl/cpu
uv pip install -r requirements.txt --no-deps
uv pip install pennylane pennylane-lightning numpy scipy matplotlib

#    O con GPU NVIDIA (torch con CUDA, más pesado):
# uv pip install -r requirements.txt

# 3. Verificar el entorno (en CPU imprime False: es correcto)
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

Sin `uv`:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

`.venv/` ya está en `.gitignore`; nunca se versiona.

## Correr

```bash
# Referencia: solución de la EDP con RK45 + validación contra la solución analítica
python reference_rk45.py

# Entrenar el baseline clásico (150 iteraciones L-BFGS, semilla fija)
python train.py --dim 1 --model classical --epochs 150
```

Salidas en `outputs/`: curva de loss por iteración, tabla de métricas (`L2_rel`, `L∞`),
tiempo total y s/iteración.

## Convenciones

- **Semillas fijas** (`torch`/`numpy`/`random`) y `shots=None` (expectativas analíticas): todo es
  determinista y reproducible.
- **`float64`** en todo: L-BFGS con `strong_wolfe` y las segundas derivadas del QNode no son
  estables en `float32`.
- Las métricas se evalúan en una **rejilla densa distinta** de los puntos de entrenamiento.
- Pérdida: `100·(L_BC + L_IC) + L_PDE` (los scripts de referencia usan `BOUNDARY_SCALE = 100`;
  el paper no reporta λ).

## En Google Colab

1. Subir este repositorio (o clonarlo) y copiar `requirements.txt`.
2. `!pip install pennylane pennylane-lightning matplotlib` (torch ya viene preinstalado).
3. Los mismos comandos de arriba corren sin cambios (los scripts detectan `cuda` solos).

## Estructura

```
reference_rk45.py   # referencia de la EDP (RK45 + solución analítica)
physics.py          # muestreo de puntos de colocación y residuos con autograd
ClassicalPinn.py    # ClassicalPINN (fase 1-2); FNN_TE_QPINN.py / QNN_TE_QPINN.py (fases 3-4)
train.py            # CLI de entrenamiento (L-BFGS), métricas y gráficas
outputs/            # curvas de loss, tablas y checkpoints
references/         # código de referencia (solo lectura)
Obsidian/           # paper, rúbrica, plan y notas
```

## Estado

| Fase | Contenido | Estado |
|---|---|---|
| 1+2 | PINN clásica 1D + referencia + métricas | ✅ (L2_rel 1.55e-3, L∞ 3.02e-3, 0.75 s/iter en CPU) |
| 3 | FNN-TE-QPINN | ✅ (L2_rel 1.82e-3, L∞ 3.06e-3, 9.14 s/iter = 12.2× CPU) |
| 4 | QNN-TE-QPINN | ✅ (L2_rel 1.17, 9.69 s/iter = 12.9× CPU; QNN = la peor, como en el paper) |
| 5 | Réplica, aporte propio, informe | pendiente |
