# QPINN-EDP-UN

Réplica de Tran et al. (2026) para la ecuación del calor 1D con tres modelos: PINN clásica,
FNN-TE-QPINN y QNN-TE-QPINN.

[![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/richardmozenao/QPINN-EDP-UN/blob/main/QPINN_reproduccion.ipynb)

## Cómo ejecutar

En Colab, pulse el botón de arriba y ejecute todas las celdas. No hay que instalar nada.

En local, dos comandos desde la raíz del repositorio.

Windows (PowerShell):

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt; .venv\Scripts\python -m ipykernel install --user --name qpinn --display-name "Python (QPINN .venv)"; .venv\Scripts\python -m jupyterlab QPINN_reproduccion.ipynb
```

Linux o macOS:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt && .venv/bin/python -m ipykernel install --user --name qpinn --display-name "Python (QPINN .venv)" && .venv/bin/python -m jupyterlab QPINN_reproduccion.ipynb
```

El segundo comando instala lo que falte, registra el kernel y abre `QPINN_reproduccion.ipynb`;
dentro, Run All. Se usa `-m jupyterlab` para que el servidor y el kernel sean los del entorno.

## Qué hace cada archivo

- `ClassicalPinn.py`: PINN clásica, MLP de 4 capas de 50 neuronas.
- `FNN_TE_QPINN.py`: FNN-TE-QPINN, embedding clásico de 2×10 y circuito variacional compartido.
- `QNN_TE_QPINN.py`: QNN-TE-QPINN, el embedding lo genera un circuito auxiliar.
- `train.py`: entrena con L-BFGS, evalúa L2 y L∞ y escribe en `outputs/heat`.
- `edp/heat_edp.py`: dominio, muestreo de puntos y residuo del calor 1D.
- `edp/heat_reference.py`: referencia del calor por RK45 y validación analítica.
- `edp/aporte_edp.py`: residuo y muestreo de los problemas del aporte, OU y Fisher-KPP.
- `edp/aporte_reference.py`: soluciones exactas de esos dos problemas.

## Scripts opcionales

Solo para regenerar artefactos. El cuaderno no los necesita.

```bash
# En Windows use .venv\Scripts\python en lugar de .venv/bin/python
.venv/bin/python -m edp.heat_reference
.venv/bin/python train.py --model classical --epochs 150
```

Todo lo que generan queda bajo `outputs/`, con una subcarpeta por experimento.

## Requisitos

- Python 3.12.
- CPU o GPU NVIDIA: 8 GB de RAM en CPU, 8 GB de VRAM en GPU.
- Linux, macOS o Windows. En Colab no hay que preparar nada.
