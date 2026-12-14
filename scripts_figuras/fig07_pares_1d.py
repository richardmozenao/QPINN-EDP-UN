"""Figura C: dispersión pareada clásica vs FNN-TE (misma semilla, misma máquina).

Lee metricas_todas.csv, toma los pares completos del grid de `lab`
(lambda=30, n=6, 16 semillas, CPU 4 hilos) y dibuja cada par como un punto:
x = L2 clásica, y = L2 FNN. La diagonal y=x separa quién gana; se anotan los
puntos y el recuento. El eje es log-log para que se vean los dos órdenes de
magnitud que separan a la QNN (no incluida aquí).

Uso: python scripts_figuras/fig07_pares_1d.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FixedFormatter, FixedLocator, LogLocator, NullFormatter

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "outputs" / "figuras"


def load_pairs(datos: Path, lam: float) -> list[tuple[int, float, float]]:
    """Pares (semilla, L2 clásica, L2 FNN) leídos de los JSON de `lab`."""
    pares: dict[int, dict[str, float]] = {}
    for f in sorted(datos.glob("*_metrics.json")):
        m = json.loads(f.read_text())
        if m.get("problem") != "heat" or abs(float(m["lam"]) - lam) > 1e-12:
            continue
        pares.setdefault(int(m["seed"]), {})[m["model"]] = float(m["l2_rel"])
    return [(s, v["classical"], v["fnn_te"]) for s, v in sorted(pares.items())
            if "classical" in v and "fnn_te" in v]


def main() -> None:
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--lam", type=float, default=30.0)
    ap.add_argument("--dir-datos", default=None,
                    help="directorio con los JSON pareados; por defecto"
                         " outputs/ruido_lab/lam<lam>")
    ap.add_argument("--outdir", default=str(OUT))
    args = ap.parse_args()
    OUT = Path(args.outdir)
    datos = Path(args.dir_datos) if args.dir_datos else \
        REPO / "outputs" / "ruido_lab" / f"lam{int(args.lam)}"
    lam = args.lam
    pares = load_pairs(datos, lam)
    if not pares:
        sys.exit(f"sin pares en {datos}")
    cl = [p[1] for p in pares]
    fn = [p[2] for p in pares]
    gana_cl = sum(1 for _, c, f in pares if c < f)

    fig, ax = plt.subplots(figsize=(5.5, 5.2))
    lim = [min(cl + fn) * 0.75, max(cl + fn) * 1.35]
    ax.plot(lim, lim, ls="--", lw=1.0, color="0.45", zorder=1,
            label="empate ($L_2$ iguales)")
    # zona donde gana cada modelo, sombreada suave
    ax.fill_between(lim, lim, [lim[1]] * 2, color="#C44E25", alpha=0.06, zorder=0)
    ax.fill_between(lim, [lim[0]] * 2, lim, color="#2E6F9E", alpha=0.06, zorder=0)

    ax.scatter(cl, fn, s=42, color="#C44E25", edgecolor="black", linewidth=0.5,
               zorder=3, label=f"pares ({len(pares)} semillas)")
    for s, c, f in pares:
        ax.annotate(str(s), (c, f), fontsize=6.5, xytext=(3, 3),
                    textcoords="offset points", color="0.25")

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    # Ticks explícitos y pocos: con LogLocator automático se amontonaban las
    # etiquetas menores del eje x ("3x10-4 4x10-4 ...") una encima de otra.
    ticks = [2e-4, 5e-4, 1e-3, 3e-3]
    etiquetas = [r"$2{\times}10^{-4}$", r"$5{\times}10^{-4}$",
                 r"$10^{-3}$", r"$3{\times}10^{-3}$"]
    for eje in (ax.xaxis, ax.yaxis):
        eje.set_major_locator(FixedLocator(ticks))
        eje.set_major_formatter(FixedFormatter(etiquetas))
        eje.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10)))
        eje.set_minor_formatter(NullFormatter())
    ax.set_xlabel(r"$L_2$ relativo, PINN clásica", labelpad=2)
    ax.set_ylabel(r"$L_2$ relativo, FNN-TE-QPINN")
    ax.set_aspect("equal")
    ax.grid(True, which="both", ls=":", lw=0.4, color="0.85")
    ax.text(0.03, 0.97, "gana la clásica", transform=ax.transAxes,
            ha="left", va="top", fontsize=9, color="#7A2E14")
    ax.text(0.97, 0.03, "gana la FNN-TE", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=9, color="#1C4A6B")
    ax.set_title(rf"Pares con igualdad de condiciones ($\lambda={lam:.0f}$, "
                 rf"$n=6$, $L=3$, mismas {len(pares)} semillas)"
                 f"\nla clásica gana en {gana_cl} de {len(pares)}",
                 fontsize=10)
    ax.legend(loc="lower right", fontsize=8, framealpha=0.9)
    fig.tight_layout()

    OUT.mkdir(parents=True, exist_ok=True)
    destino = OUT / f"fig07_pares_heat_lambda{int(lam)}.png"
    fig.savefig(destino, dpi=150, bbox_inches="tight")
    try:
        etiqueta = destino.relative_to(REPO)
    except ValueError:
        etiqueta = destino
    print(f"  -> {etiqueta}  ({gana_cl}/{len(pares)} a favor de la clásica)")


if __name__ == "__main__":
    main()
