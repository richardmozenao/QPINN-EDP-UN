"""Figura 4 del paper (y equivalentes del aporte): solución exacta de
referencia 1D como heatmap, sin modelos entrenados.

  - heat: referencia RK45 (método de líneas), igual que la Fig. 4 del paper.
  - ou/fisher: solución analítica de edp.aporte_reference.GRIDS.

Salidas en outputs/figuras/:
  fig04_<problema>_seed42_reference_exact_solution_heatmap.png

Uso: python scripts_figuras/fig04_referencia_1d.py [--problem all|heat|ou|fisher]
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import common
from common import (CMAP_SOLUTION, PROBLEM_LABELS, eval_axes, load_metrics,
                    problems_from_arg, reference, save)


def make_figure(problem: str, seed: int) -> None:
    metrics = load_metrics(problem, seed)
    x, t = eval_axes(metrics)
    u_ref = reference(problem, metrics, x, t)  # (nt, nx)

    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    im = ax.imshow(np.ascontiguousarray(u_ref.T), origin="lower",
                   aspect="auto", cmap=CMAP_SOLUTION,
                   extent=[t[0], t[-1], x[0], x[-1]])
    ax.set_xlabel("t")
    ax.set_ylabel("x")
    source = "RK45 (método de líneas)" if problem == "heat" \
        else "solución exacta analítica"
    ax.set_title(f"{PROBLEM_LABELS[problem]}: solución exacta "
                 f"de referencia ({source})", fontsize=11)
    fig.colorbar(im, ax=ax, label="u(t, x)")
    save(fig, f"fig04_{problem}_seed{seed}_reference_exact_solution_heatmap.png")


def main():
    p = argparse.ArgumentParser(description="Figura 4: heatmap de la solución exacta 1D")
    p.add_argument("--problem", default="all", choices=["all", "heat", "ou", "fisher"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--outdir", default=str(common.OUTDIR),
                   help="directorio de salida de los PNG")
    args = p.parse_args()
    common.OUTDIR = Path(args.outdir)

    for problem in problems_from_arg(args.problem):
        print(f"[fig04] {problem}")
        make_figure(problem, args.seed)


if __name__ == "__main__":
    main()
