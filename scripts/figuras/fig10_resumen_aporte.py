"""Error relativo L2 frente a parametros entrenables para cada modelo.

Cada punto es una ejecucion de calor registrada en metricas_todas.csv
(clasica, FNN-TE y QNN-TE, todas las semillas y configuraciones); la estrella
marca la mejor de cada arquitectura. El eje x es logaritmico porque la clasica
usa ~30 veces mas parametros que la FNN-TE.

Lee metricas_todas.csv. Uso:
    python scripts/figuras/fig10_resumen_aporte.py
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedFormatter, FixedLocator, NullFormatter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paleta import C_CLASSICAL, C_FNN, C_NEUTRAL, C_QNN, GRID  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "outputs" / "figuras"
CSV = REPO / "outputs" / "metricas_todas.csv"

# Paleta única del informe (paleta.py).
C_CLS = C_CLASSICAL

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8,
    "axes.titlesize": 9,
    "axes.titleweight": "normal",
    "axes.labelsize": 8,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "axes.edgecolor": "#9A9A9A",
    "axes.linewidth": 0.7,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.fontsize": 7,
    "legend.frameon": False,
    "mathtext.fontset": "dejavusans",
})


def leer_csv(ruta: Path) -> list[dict]:
    with ruta.open() as fh:
        return list(csv.DictReader(fh))


def fmt_es(x: float) -> str:
    """Formato cientifico compacto con coma decimal (2,64e-4)."""
    s = f"{x:.2e}"
    mant, exp = s.split("e")
    exp = int(exp)
    return f"{mant.replace('.', ',')}e{exp}"


def main() -> None:
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(CSV))
    ap.add_argument("--outdir", default=str(OUT))
    args = ap.parse_args()
    OUT = Path(args.outdir)
    rows = leer_csv(Path(args.csv))
    heat = [r for r in rows if r["problema"] == "heat"]

    fig, ax = plt.subplots(figsize=(5.3, 3.5))

    for modelo, color, etiqueta in (("classical", C_CLS, "PINN clásica"),
                                    ("fnn_te", C_FNN, "FNN-TE-QPINN"),
                                    ("qnn_te", C_QNN, "QNN-TE-QPINN")):
        xs = [int(r["n_params"]) for r in heat if r["modelo"] == modelo]
        ys = [float(r["l2_rel"]) for r in heat if r["modelo"] == modelo]
        ax.scatter(xs, ys, s=17, color=color, alpha=0.45, linewidth=0,
                   zorder=2, label=etiqueta)

    mejores = {}
    for modelo in ("classical", "fnn_te", "qnn_te"):
        cand = [r for r in heat if r["modelo"] == modelo]
        mejores[modelo] = min(cand, key=lambda r: float(r["l2_rel"]))
    for modelo, color in (("classical", C_CLS), ("fnn_te", C_FNN),
                          ("qnn_te", C_QNN)):
        m = mejores[modelo]
        ax.scatter([int(m["n_params"])], [float(m["l2_rel"])], s=95,
                   marker="*", color=color, edgecolor="white", linewidth=0.7,
                   zorder=5)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(35, 1.25e4)
    ax.set_ylim(2.2e-4, 2.0)
    ax.set_xlabel("parámetros entrenables")
    ax.set_ylabel(r"$L_2$ relativo")
    ax.set_title(f"Error y coste por modelo ({len(heat)} ejecuciones de calor)",
                 loc="left", pad=6)
    ax.xaxis.set_major_locator(FixedLocator([50, 100, 300, 1000, 8000]))
    ax.xaxis.set_major_formatter(FixedFormatter(["50", "100", "300", "1 000", "8 000"]))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_major_locator(FixedLocator([1e-3, 1e-2, 1e-1, 1]))
    ax.yaxis.set_major_formatter(FixedFormatter(
        [r"$10^{-3}$", r"$10^{-2}$", r"$10^{-1}$", r"$1$"]))
    ax.yaxis.set_minor_formatter(NullFormatter())

    ax.legend(handles=[
        Line2D([], [], marker="o", ls="", color=C_CLS, ms=5,
               label=f"PINN clásica · {fmt_es(float(mejores['classical']['l2_rel']))}"),
        Line2D([], [], marker="o", ls="", color=C_FNN, ms=5,
               label=f"FNN-TE · {fmt_es(float(mejores['fnn_te']['l2_rel']))}"),
        Line2D([], [], marker="o", ls="", color=C_QNN, ms=5,
               label=f"QNN-TE · {fmt_es(float(mejores['qnn_te']['l2_rel']))}"),
        Line2D([], [], marker="*", ls="", color=C_NEUTRAL, ms=8,
               label="mejor ejecución"),
    ], loc="upper right", handletextpad=0.3, labelspacing=0.2, borderpad=0.1)

    ax.grid(True, which="major", color=GRID, lw=0.6, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(length=2.5, width=0.6)

    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    destino = OUT / "fig10_resumen_aporte.png"
    fig.savefig(destino, dpi=220)
    try:
        etiqueta = destino.relative_to(REPO)
    except ValueError:
        etiqueta = destino
    print(f"  -> {etiqueta} ({len(heat)} ejecuciones)")
    print("  mejores:", {k: f"{float(v['l2_rel']):.3e} @{v['n_params']}"
                         for k, v in mejores.items()})


if __name__ == "__main__":
    main()
