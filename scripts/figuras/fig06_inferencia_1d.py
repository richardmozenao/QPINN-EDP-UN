"""Figura 6 del paper (y equivalentes del aporte): inferencia 3x3.

Matriz 3 filas (PINN clásico, FNN-TE-QPINN, QNN-TE-QPINN) x 3 columnas:
  - col. 1: solución predicha u(t, x);
  - col. 2: error relativo L2 punto a punto |u_ref - u_pred| / ||u_ref||_2
            (el escalar L2_rel global queda en el título);
  - col. 3: error absoluto |u_ref - u_pred| (el escalar L_inf queda en el
            título, igual que en el paper).

Salidas en outputs/figuras/:
  fig06_<problema>_seed42_3models_inference_l2_linf_heatmaps.png

Uso: python scripts/figuras/fig06_inferencia_1d.py [--problem all|heat|ou|fisher]
"""
import argparse
from pathlib import Path
import string

import matplotlib.pyplot as plt
import numpy as np

import common
from common import (CMAP_ERROR, CMAP_SOLUTION, MODELS, MODEL_LABELS,
                    PROBLEM_LABELS, eval_axes, errors, heatmap_xy, load_metrics,
                    load_model, predict, problems_from_arg, reference, save)


def make_figure(problem: str, seed: int) -> None:
    metrics = load_metrics(problem, seed)
    x, t = eval_axes(metrics)
    u_ref = reference(problem, metrics, x, t)
    ref_flat_norm = float(np.linalg.norm(np.ascontiguousarray(u_ref.T)))

    fig, axes = plt.subplots(len(MODELS), 3, figsize=(15.5, 13.0))
    for row, model_key in enumerate(MODELS):
        model = load_model(problem, model_key, metrics, seed)
        u_pred = predict(model, x, t)
        err = errors(u_pred, u_ref)
        # Error relativo L2 normalizado punto a punto: |e| / ||u_ref||_2.
        rel_pointwise = err["abs_err"] / ref_flat_norm

        heatmap_xy(axes[row, 0], u_pred, t, x, CMAP_SOLUTION,
                   f"({string.ascii_lowercase[row * 3]}) "
                   f"{MODEL_LABELS[model_key]} — solución predicha",
                   "u(t, x)")
        heatmap_xy(axes[row, 1], rel_pointwise, t, x, CMAP_ERROR,
                   f"({string.ascii_lowercase[row * 3 + 1]}) "
                   f"{MODEL_LABELS[model_key]} — error rel. L2 "
                   f"({err['l2_rel']:.4e})",
                   "|u_ref − u_pred| / ‖u_ref‖₂")
        heatmap_xy(axes[row, 2], err["abs_err"], t, x, CMAP_ERROR,
                   f"({string.ascii_lowercase[row * 3 + 2]}) "
                   f"{MODEL_LABELS[model_key]} — error absoluto "
                   f"(L∞ = {err['l_inf']:.4e})",
                   "|u_ref − u_pred|")

    fig.suptitle(f"{PROBLEM_LABELS[problem]}: inferencia final y "
                 f"errores L2 / L∞ (seed {seed}, 3 modelos)", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.975))
    save(fig, f"fig06_{problem}_seed{seed}_3models_inference_l2_linf_heatmaps.png")


def main():
    p = argparse.ArgumentParser(description="Figura 6: inferencia 3x3 (solución, L2, L∞)")
    p.add_argument("--problem", default="all", choices=["all", "heat", "ou", "fisher"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--outdir", default=str(common.OUTDIR),
                   help="directorio de salida de los PNG")
    args = p.parse_args()
    common.OUTDIR = Path(args.outdir)

    for problem in problems_from_arg(args.problem):
        print(f"[fig06] {problem}")
        make_figure(problem, args.seed)


if __name__ == "__main__":
    main()
