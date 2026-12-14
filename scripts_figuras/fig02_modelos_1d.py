"""Figura "todo-en-uno" de los modelos: 4 filas x 3 columnas.

Columnas = modelos, con su letra en el título de la primera fila:
  (a) PINN clásico, (b) FNN-TE-QPINN, (c) QNN-TE-QPINN.
Filas (de arriba abajo, etiquetadas al margen izquierdo):
  1) pérdida total (escala logarítmica, eje = evaluaciones de L-BFGS);
  2) solución predicha u(t, x);
  3) error relativo L2 punto a punto |u_ref - u_pred| / ||u_ref||_2;
  4) error absoluto |u_ref - u_pred|.

Salida en outputs/figuras/:
  fig02_<problema>_seed42_3models_loss_solution_errors.png

Uso: python scripts_figuras/fig02_modelos_1d.py [--problem all|heat|ou|fisher]
"""
import argparse
from pathlib import Path
import string

import matplotlib.pyplot as plt
import numpy as np

import common
from common import (CMAP_ERROR, CMAP_SOLUTION, LOSS_COLOR, MODELS,
                    MODEL_LABELS, PROBLEM_LABELS, eval_axes, errors,
                    heatmap_xy, load_metrics, load_model, loss_curve, predict,
                    problems_from_arg, reference, save)

ROW_LABELS = ("pérdida total (log)", "solución predicha u(t,x)",
              "error relativo L2", "error absoluto")


def make_figure(problem: str, seed: int) -> None:
    metrics = load_metrics(problem, seed)
    x, t = eval_axes(metrics)
    u_ref = reference(problem, metrics, x, t)
    ref_norm = float(np.linalg.norm(np.ascontiguousarray(u_ref.T)))

    fig, axes = plt.subplots(len(ROW_LABELS), len(MODELS),
                             figsize=(14.5, 17.0))
    for col, model_key in enumerate(MODELS):
        letter = string.ascii_lowercase[col]
        model = load_model(problem, model_key, metrics, seed)
        u_pred = predict(model, x, t)
        err = errors(u_pred, u_ref)
        loss = loss_curve(problem, model_key, seed)

        # Fila 1: curva de pérdida.
        ax = axes[0, col]
        ax.semilogy(loss[:, 0], loss[:, 1], lw=1.2, color=LOSS_COLOR)
        ax.set_xlabel("evaluación de pérdida (L-BFGS)")
        ax.set_title(f"({letter}) {MODEL_LABELS[model_key]}", fontsize=12)
        ax.grid(True, which="both", alpha=0.3)
        if col == 0:
            ax.set_ylabel("loss")

        # Filas 2-4: heatmaps; etiquetas de eje solo en el borde izquierdo.
        panels = (
            (u_pred, CMAP_SOLUTION, "u(t, x)"),
            (err["abs_err"] / ref_norm, CMAP_ERROR,
             "|u_ref − u_pred| / ‖u_ref‖₂"),
            (err["abs_err"], CMAP_ERROR, "|u_ref − u_pred|"),
        )
        for row, (field, cmap, cbar_label) in enumerate(panels, start=1):
            a = axes[row, col]
            heatmap_xy(a, field, t, x, cmap, "", cbar_label)
            if col > 0:
                a.set_ylabel("")
            if row < len(ROW_LABELS) - 1:
                a.set_xlabel("")

    # Etiquetas de fila rotadas en el margen izquierdo.
    fig.tight_layout(rect=(0.055, 0.03, 0.985, 0.955))
    fig.suptitle(f"{PROBLEM_LABELS[problem]}: pérdida, solución predicha y "
                 f"errores de los 3 modelos (seed {seed}, 150 épocas L-BFGS)",
                 fontsize=14)
    for row, label in enumerate(ROW_LABELS):
        pos = axes[row, 0].get_position()
        fig.text(0.016, (pos.y0 + pos.y1) / 2.0, label, rotation=90,
                 va="center", ha="center", fontsize=12, fontweight="bold")

    save(fig, f"fig02_{problem}_seed{seed}_3models_loss_solution_errors.png")


def main():
    p = argparse.ArgumentParser(
        description="Figura 4x3: pérdida, solución y errores por modelo")
    p.add_argument("--problem", default="all",
                   choices=["all", "heat", "ou", "fisher"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--outdir", default=str(common.OUTDIR),
                   help="directorio de salida de los PNG")
    args = p.parse_args()
    common.OUTDIR = Path(args.outdir)

    for problem in problems_from_arg(args.problem):
        print(f"[fig02] {problem}")
        make_figure(problem, args.seed)


if __name__ == "__main__":
    main()
