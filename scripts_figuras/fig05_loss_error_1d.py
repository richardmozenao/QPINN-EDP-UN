"""Figura 5 del paper (y equivalentes del aporte): loss + error absoluto.

Matriz 3 filas (PINN clásico, FNN-TE-QPINN, QNN-TE-QPINN) x 2 columnas:
  - izquierda: curva de pérdida total (escala log) desde <tag>_loss.csv;
  - derecha: heatmap del error absoluto |u_ref - u_pred| en (t, x).

Salidas en outputs/figuras/:
  fig05_<problema>_seed42_3models_loss_and_abs_error_heatmaps.png

Uso: python scripts_figuras/fig05_loss_error_1d.py [--problem all|heat|ou|fisher]
"""
import argparse
from pathlib import Path
import string

import matplotlib.pyplot as plt
import numpy as np

import common
from common import (CMAP_ERROR, CMAP_SOLUTION, LOSS_COLOR, MODELS,
                    MODEL_LABELS, PROBLEM_LABELS, eval_axes, errors, heatmap_xy,
                    load_metrics, load_model, loss_curve, predict,
                    problems_from_arg, reference, save)


def make_figure(problem: str, seed: int) -> None:
    metrics = load_metrics(problem, seed)
    x, t = eval_axes(metrics)
    u_ref = reference(problem, metrics, x, t)

    fig, axes = plt.subplots(len(MODELS), 2, figsize=(11.5, 13.0))
    for row, model_key in enumerate(MODELS):
        model = load_model(problem, model_key, metrics, seed)
        u_pred = predict(model, x, t)
        err = errors(u_pred, u_ref)
        loss = loss_curve(problem, model_key, seed)

        # (a) curva de pérdida: eje = evaluaciones de L-BFGS (incluye los
        # intentos de búsqueda de línea, igual que el CSV del entrenamiento).
        ax = axes[row, 0]
        ax.semilogy(loss[:, 0], loss[:, 1], lw=1.2, color=LOSS_COLOR)
        ax.set_xlabel("evaluación de pérdida (L-BFGS)")
        ax.set_ylabel("loss")
        ax.set_title(f"({string.ascii_lowercase[row * 2]}) "
                     f"{MODEL_LABELS[model_key]} — pérdida total "
                     f"(mín = {loss[:, 1].min():.2e})", fontsize=10)
        ax.grid(True, which="both", alpha=0.3)

        # (b) heatmap del error absoluto en el dominio (t, x).
        ax = axes[row, 1]
        heatmap_xy(ax, err["abs_err"], t, x, CMAP_ERROR,
                   f"({string.ascii_lowercase[row * 2 + 1]}) "
                   f"{MODEL_LABELS[model_key]} — |u_ref − u_pred| "
                   f"(máx = {err['l_inf']:.2e})",
                   "|u_ref − u_pred|")

    fig.suptitle(f"{PROBLEM_LABELS[problem]}: pérdida y error "
                 f"absoluto tras 150 épocas (seed {seed}, 3 modelos)",
                 fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.975))
    save(fig, f"fig05_{problem}_seed{seed}_3models_loss_and_abs_error_heatmaps.png")


def main():
    p = argparse.ArgumentParser(description="Figura 5: loss + error absoluto por modelo")
    p.add_argument("--problem", default="all", choices=["all", "heat", "ou", "fisher"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--outdir", default=str(common.OUTDIR),
                   help="directorio de salida de los PNG")
    args = p.parse_args()
    common.OUTDIR = Path(args.outdir)

    for problem in problems_from_arg(args.problem):
        print(f"[fig05] {problem}")
        make_figure(problem, args.seed)


if __name__ == "__main__":
    main()
