"""Utilidades compartidas por los scripts de figuras 1D (scripts/figuras/).

Carga los checkpoints entrenados (outputs/heat/ para heat, outputs/aporte/
para ou/fisher), reconstruye la rejilla densa de evaluación y la referencia
exacta de cada problema, y devuelve predicciones en float64 (el mismo dtype
con el que se entrenó todo, AGENTS.md §3).

Convenio de formas: la referencia u_ref es (nt, nx) como en train.py, y la
predicción u_pred es (nx, nt) lista para imshow con eje horizontal = t y
eje vertical = x (como en las figuras del paper).
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # sin display: los PNG van a outputs/figuras/
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter
import numpy as np
import torch

# float64 obligatorio: los checkpoints se guardaron en float64 (AGENTS.md §3).
torch.set_default_dtype(torch.float64)

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:  # los scripts se lanzan desde scripts/figuras/
    sys.path.insert(0, str(REPO))

from ClassicalPinn import ClassicalPINN
from FNN_TE_QPINN import FNN_TE_QPINN
from QNN_TE_QPINN import QNN_TE_QPINN
from edp.aporte_reference import GRIDS as APORTe_GRIDS
from edp.heat_reference import solve_heat_1d_rk45

OUTDIR = REPO / "outputs" / "figuras"  # PNGs de las figuras

MODELS = ("classical", "fnn_te", "qnn_te")
MODEL_LABELS = {
    "classical": "PINN clásico",
    "fnn_te": "FNN-TE-QPINN",
    "qnn_te": "QNN-TE-QPINN",
}
PROBLEMS = ("heat", "ou", "fisher")
PROBLEM_LABELS = {
    "heat": "Ecuación del calor 1D",
    "ou": "Ornstein-Uhlenbeck / Fokker-Planck 1D",
    "fisher": "Fisher-KPP 1D",
}
# Esquema propio (cálido/mixto), deliberadamente distinto del paper: la
# solución usa un mapa divergente naranja-azul invertido (PuOr_r) — naranja
# en u = +1 (calor) y azul/morado en u = -1 (frío), centrado en blanco para
# que los signos de u se distingan de un vistazo — y el error un mapa
# secuencial cálido amarillo-rojo sobre fondo claro. La paleta sólida se
# comparte con fig07/fig10/fig12 desde paleta.py.
from paleta import (CMAP_ERROR, CMAP_SOLUTION, LOSS_COLOR,  # noqa: E402
                    C_CLASSICAL, C_FNN, C_QNN, C_NEUTRAL, GRID)


def artifact_dir(problem: str) -> Path:
    """Directorio donde train.py dejó los artefactos de ese problema.

    QPINN_ARTEFACTOS permite apuntar a un escenario temporal: el cuaderno lo
    usa para que las figuras lean lo que acaba de entrenar y no los guardados.
    """
    alterno = os.environ.get("QPINN_ARTEFACTOS")
    if alterno and problem == "heat":
        return Path(alterno)
    return (REPO / "outputs" / "heat" if problem == "heat"
            else REPO / "outputs" / "aporte")


def tag(problem: str, model: str, seed: int) -> str:
    """Mismo tag que usa train.py (prefijo del problema salvo en heat)."""
    prefix = "" if problem == "heat" else f"{problem}_"
    return f"{prefix}{model}_seed{seed}"


def load_metrics(problem: str, seed: int = 42) -> dict:
    path = artifact_dir(problem) / f"{tag(problem, 'classical', seed)}_metrics.json"
    metrics = {}
    for model in MODELS:  # todos comparten rejilla/rango; se fusionan por si acaso
        p = artifact_dir(problem) / f"{tag(problem, model, seed)}_metrics.json"
        if p.exists():
            metrics.update(json.loads(p.read_text()))
    if not metrics:
        raise FileNotFoundError(f"sin métricas en {path.parent} para {problem}")
    return metrics


def load_metrics_model(problem: str, model: str, seed: int = 42) -> dict:
    """Métricas del modelo pedido. No se mezclan con las de los otros modelos:
    cada arquitectura puede tener un número de qubits distinto."""
    path = artifact_dir(problem) / f"{tag(problem, model, seed)}_metrics.json"
    if not path.exists():
        raise FileNotFoundError(f"sin métricas de {model} en {path.parent}")
    return json.loads(path.read_text())


def build_model(model_key: str, metrics: dict) -> torch.nn.Module:
    if model_key == "classical":
        return ClassicalPINN()
    n_qubits = int(metrics.get("n_qubits") or 4)
    n_layers = int(metrics.get("n_layers") or 3)
    if model_key == "fnn_te":
        return FNN_TE_QPINN(n_qubits=n_qubits, n_layers=n_layers)
    return QNN_TE_QPINN(n_qubits=n_qubits, n_layers=n_layers,
                        encoding=metrics.get("encoding") or "berger")


def load_model(problem: str, model_key: str, metrics: dict,
               seed: int = 42) -> torch.nn.Module:
    model = build_model(model_key, load_metrics_model(problem, model_key, seed))
    ckpt = artifact_dir(problem) / f"{tag(problem, model_key, seed)}_ckpt.pt"
    state = torch.load(ckpt, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model


def eval_axes(metrics: dict) -> tuple[np.ndarray, np.ndarray]:
    """Rejilla densa de evaluación (x, t) igual que en train.py."""
    x_range = metrics.get("x_range", [-1.0, 1.0])
    t_range = metrics.get("t_range", [0.0, 1.0])
    nx = int(metrics.get("nx_eval", 401))
    nt = int(metrics.get("nt_eval", 101))
    x = np.linspace(x_range[0], x_range[1], nx)
    t = np.linspace(t_range[0], t_range[1], nt)
    return x, t


def reference(problem: str, metrics: dict, x: np.ndarray,
              t: np.ndarray) -> np.ndarray:
    """Referencia exacta en la rejilla densa. Devuelve u_ref (nt, nx)."""
    if problem == "heat":
        alpha = float(metrics.get("alpha", 0.01 / np.pi))
        _, _, u_ref = solve_heat_1d_rk45(len(x), len(t), alpha)
        return u_ref
    return APORTe_GRIDS[problem](x, t)


def predict(model: torch.nn.Module, x: np.ndarray,
            t: np.ndarray) -> np.ndarray:
    """Predicción sobre la rejilla densa. Devuelve u_pred (nx, nt)."""
    xt = torch.as_tensor(x, dtype=torch.float64).reshape(-1, 1)
    tt = torch.as_tensor(t, dtype=torch.float64).reshape(-1, 1)
    X, T = torch.meshgrid(xt[:, 0], tt[:, 0], indexing="ij")  # (nx, nt)
    with torch.no_grad():
        u = model(X.reshape(-1, 1), T.reshape(-1, 1))
    return u.reshape(X.shape).cpu().numpy()


def errors(u_pred: np.ndarray, u_ref: np.ndarray) -> dict:
    """Mismas métricas que train.evaluate: error absoluto, L2 rel y L_inf."""
    ref = np.ascontiguousarray(u_ref.T)  # (nx, nt)
    diff = u_pred - ref
    return {
        "abs_err": np.abs(diff),
        "l2_rel": float(np.linalg.norm(diff) / np.linalg.norm(ref)),
        "l_inf": float(np.abs(diff).max()),
    }


def heatmap_xy(ax, field: np.ndarray, t: np.ndarray, x: np.ndarray,
               cmap: str, title: str, cbar_label: str) -> None:
    """Heatmap (nx, nt) con t en el eje horizontal y x en el vertical."""
    im = ax.imshow(field, origin="lower", aspect="auto", cmap=cmap,
                   extent=[t[0], t[-1], x[0], x[-1]])
    ax.set_xlabel("t")
    ax.set_ylabel("x")
    cbar = ax.figure.colorbar(im, ax=ax, pad=0.02)
    # Sin notación científica desplazada: el "1e-5" de la colorbar encima se
    # solapaba con el título del panel.
    fmt = ScalarFormatter(useOffset=False)
    fmt.set_scientific(False)
    cbar.ax.yaxis.set_major_formatter(fmt)
    cbar.set_label(cbar_label, fontsize=9)
    if title:  # los paneles sin título (figura 4x3) no reservan la línea
        ax.set_title(title, fontsize=10)


def loss_curve(problem: str, model: str, seed: int) -> np.ndarray:
    """Pérdida por evaluación de L-BFGS desde <tag>_loss.csv (N, 2)."""
    path = artifact_dir(problem) / f"{tag(problem, model, seed)}_loss.csv"
    return np.loadtxt(path, delimiter=",", skiprows=1)


def save(fig, name: str) -> Path:
    OUTDIR.mkdir(parents=True, exist_ok=True)
    out = OUTDIR / name
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    try:
        etiqueta = out.relative_to(REPO)
    except ValueError:
        etiqueta = out
    print(f"  -> {etiqueta}")
    return out


def problems_from_arg(value: str) -> list[str]:
    return list(PROBLEMS) if value == "all" else [value]
