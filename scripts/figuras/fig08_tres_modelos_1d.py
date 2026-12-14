"""Figuras A y B: los tres modelos en una configuración concreta.

Columnas = modelo, filas = pérdida, solución predicha, error relativo L2 y
error absoluto.
Los artefactos (ckpt, loss.csv, metrics.json) se toman de un directorio de
"staging" donde ya están renombrados como los espera train.py:
    <dir>/classical_seed{S}_ckpt.pt, <dir>/fnn_te_seed{S}_ckpt.pt, ...

Uso:
    python scripts/figuras/fig08_tres_modelos_1d.py \
        --stage /tmp/opencode/stage_paper --seed 42 \
        --titulo "n=6, lambda=10, semilla 42 (config del paper)" \
        --salida fig08_heat_n6_lam10.png
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402  (tras fijar el path del directorio)

FILAS = ("Pérdida", "Solución predicha $u(t,x)$",
         "Error relativo $L_2$", "Error absoluto $|u_{ref}-u|$")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--titulo", default="")
    ap.add_argument("--salida", required=True)
    ap.add_argument("--outdir", default=str(common.OUTDIR),
                    help="directorio de salida del PNG")
    args = ap.parse_args()
    common.OUTDIR = Path(args.outdir)

    stage = Path(args.stage).resolve()
    common.artifact_dir = lambda problem: stage  # type: ignore[assignment]

    metrics = common.load_metrics("heat", args.seed)
    x, t = common.eval_axes(metrics)
    u_ref = common.reference("heat", metrics, x, t)
    ref_norm = float(np.linalg.norm(np.ascontiguousarray(u_ref.T)))

    fig, axes = plt.subplots(len(FILAS), len(common.MODELS),
                             figsize=(14.0, 11.2))
    for j, clave in enumerate(common.MODELS):
        model = common.load_model("heat", clave, metrics, seed=args.seed)
        u_pred = common.predict(model, x, t)
        err = common.errors(u_pred, u_ref)
        etiqueta = common.MODEL_LABELS[clave]

        ax = axes[0, j]
        curva = common.loss_curve("heat", clave, args.seed)
        ax.semilogy(curva[:, 1], color=common.LOSS_COLOR, lw=1.4)
        ax.set_title(f"({chr(97 + j)}) {etiqueta}", fontsize=11)
        ax.set_xlabel("evaluación de la pérdida")
        ax.set_ylabel("pérdida total")
        ax.grid(True, which="both", ls=":", lw=0.4, color="0.85")
        ax.text(0.97, 0.93,
                f"$L_2$={err['l2_rel']:.2e}\n$L_\\infty$={err['l_inf']:.2e}",
                transform=ax.transAxes, ha="right", va="top", fontsize=8.5,
                bbox=dict(fc="white", ec="0.7", lw=0.5, alpha=0.9))

        common.heatmap_xy(axes[1, j], u_pred, t, x, common.CMAP_SOLUTION,
                          "", "$u$")
        axes[1, j].set_ylabel("x")
        common.heatmap_xy(axes[2, j], err["abs_err"] / ref_norm, t, x,
                          common.CMAP_ERROR, "",
                          "$|u_{ref}-u|/\\|u_{ref}\\|_2$")
        axes[2, j].set_ylabel("x")
        common.heatmap_xy(axes[3, j], err["abs_err"], t, x, common.CMAP_ERROR,
                          "", "$|u_{ref}-u|$")
        axes[3, j].set_ylabel("x")

    for i, texto in enumerate(FILAS):
        pos = axes[i, 0].get_position()
        fig.text(0.012, (pos.y0 + pos.y1) / 2, texto, rotation=90,
                 va="center", ha="center", fontsize=11)

    fig.tight_layout(rect=(0.045, 0.02, 0.99, 0.96))
    fig.suptitle("Ecuación del calor 1D — " + args.titulo, fontsize=12)
    common.OUTDIR.mkdir(parents=True, exist_ok=True)
    destino = common.OUTDIR / args.salida
    fig.savefig(destino, dpi=150, bbox_inches="tight")
    try:
        destino = destino.relative_to(common.REPO)
    except ValueError:
        pass
    print(f"  -> {destino}")


if __name__ == "__main__":
    main()
