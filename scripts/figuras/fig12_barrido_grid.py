"""Barrido de qubits de la FNN-TE: bloques completos + todas las ejecuciones.

Lee `outputs/metricas_todas.csv` (fuente única del informe). Cada ejecución de
FNN-TE con lambda=10 y L=3 es un punto en su n. Las líneas conectan solo los
8 bloques de semilla completos (n=2..6); las ejecuciones que no pertenecen a un
bloque completo se dibujan como puntos abiertos aislados, sin línea, porque no
tienen la trayectoria completa n=2..6.

(a) $L_2$ de cada semilla frente a n; la barra azul es la mediana de los
    bloques completos (misma que el Cuadro 5); la estrella marca la mejor
    ejecución global (n=4, semilla 6, fuera de los bloques completos).
(b) cuántos bloques gana cada n (solo n=2..6 completos).

Uso:
    python scripts/figuras/fig12_barrido_grid.py
"""
from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paleta import C_CLASSICAL, C_FNN, C_NEUTRAL, GRID  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "outputs" / "figuras"
CSV = REPO / "outputs" / "metricas_todas.csv"
NS = [2, 3, 4, 5, 6, 7]


def carga(ruta: Path):
    """Devuelve (filas, bloques completos) desde el CSV del informe."""
    with ruta.open() as fh:
        rows = list(csv.DictReader(fh))
    sel = []
    for i, r in enumerate(rows):
        if (r["problema"] == "heat" and r["modelo"] == "fnn_te"
                and abs(float(r["lambda"]) - 10.0) < 1e-12
                and int(r["n_layers"]) == 3
                and r["n_qubits"] != ""):
            r = dict(r)
            r["_id"] = i
            r["_n"] = int(r["n_qubits"])
            r["_l2"] = float(r["l2_rel"])
            sel.append(r)

    # Bloque = semilla+dipositivo de la campaña de barrido con n=2..6 completos.
    por_bloque = defaultdict(dict)
    for r in sel:
        if "barrido_qubits_seeds" in r["fuente"]:
            por_bloque[(r["device"], int(r["seed"]))][r["_n"]] = r
    completos = {k: v for k, v in por_bloque.items()
                 if all(n in v for n in range(2, 7))}
    ids_bloque = {r["_id"] for v in completos.values() for r in v.values()}
    return sel, completos, ids_bloque


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(CSV))
    ap.add_argument("--outdir", default=str(OUT))
    args = ap.parse_args(argv)

    filas, completos, ids_bloque = carga(Path(args.csv))
    extra = [r for r in filas if r["_id"] not in ids_bloque]

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(7.4, 4.1),
                                  gridspec_kw={"width_ratios": [1.65, 1.0]})

    # Líneas: solo bloques completos (misma semilla a lo largo de n=2..6/7).
    for k, vals in sorted(completos.items()):
        ys = [vals[n]["_l2"] if n in vals else np.nan for n in NS]
        ax.plot(NS[:5], ys[:5], "-o", color=C_NEUTRAL, lw=0.7, ms=2.6,
                alpha=0.55, zorder=2)
        if not np.isnan(ys[5]):
            ax.plot([6, 7], [ys[4], ys[5]], "-o", color=C_NEUTRAL,
                    lw=0.7, ms=2.6, alpha=0.55, zorder=2)

    # Puntos abiertos: todas las demás ejecuciones de FNN-TE con lambda=10.
    ax.scatter([r["_n"] for r in extra], [r["_l2"] for r in extra],
               s=20, facecolors="none", edgecolors=C_NEUTRAL,
               linewidths=0.75, alpha=0.65, zorder=1)

    # Resumen sobre TODAS las ejecuciones mostradas en cada n.
    med, mean, N = [], [], []
    for n in NS:
        v = [r["_l2"] for r in filas if r["_n"] == n]
        N.append(len(v))
        med.append(float(np.median(v)))
        mean.append(float(np.mean(v)))
    ax.plot(NS, mean, "--D", color=C_FNN, lw=1.4, ms=4.5, mfc="white",
            mew=1.0, zorder=5)
    ax.plot(NS, med, "-o", color=C_FNN, lw=2.2, ms=6, mec="white", mew=0.8,
            zorder=6)

    # Mejor ejecución global entre todas las filas lambda=10 (incluye las que
    # están fuera de los bloques completos).
    mejor = min(filas, key=lambda r: r["_l2"])
    ax.scatter([mejor["_n"]], [mejor["_l2"]], s=170, marker="*",
               color=C_CLASSICAL, edgecolor="white", linewidth=0.7,
               zorder=8)
    ax.annotate(f"mejor ejecución global\n($n={mejor['_n']}$, semilla {mejor['seed']})",
                (mejor["_n"], mejor["_l2"]), xytext=(16, -15),
                textcoords="offset points", fontsize=6.5, color="#7A2E14",
                zorder=9, bbox=dict(fc="white", ec="none", alpha=0.85,
                                    pad=0.3))

    ax.set_yscale("log")
    ax.set_xticks(NS)
    ax.set_xticklabels([f"{n}\nN={c}" for n, c in zip(NS, N)])
    ax.set_xlabel("qubits $n$  (y Nº total de ejecuciones)")
    ax.set_ylabel(r"$L_2$ relativo (FNN-TE, $\lambda=10$, $L=3$)")
    ax.set_title(f"(a)  $L_2$ por ejecución ({len(filas)} en total)",
                 loc="left", pad=6)
    ax.set_ylim(2.6e-4, 3.0e-3)

    gan = Counter(min(range(2, 7), key=lambda n: vals[n]["_l2"])
                  for vals in completos.values())
    ax2.bar([str(n) for n in range(2, 7)],
            [gan.get(n, 0) for n in range(2, 7)],
            color=C_FNN, alpha=0.9, width=0.65)
    for i, n in enumerate(range(2, 7)):
        ax2.text(i, gan.get(n, 0) + 0.05, str(gan.get(n, 0)), ha="center",
                 fontsize=7, color="#333")
    ax2.set_ylim(0, max(gan.values()) + 1)
    ax2.set_yticks(range(0, max(gan.values()) + 2))
    ax2.set_xlabel("$n$ ganador por semilla")
    ax2.set_ylabel("nº de semillas")
    ax2.set_title("(b)  Ganador por bloque", loc="left", pad=6)

    for a in (ax, ax2):
        a.grid(True, which="major", color=GRID, lw=0.6, zorder=0)
        a.set_axisbelow(True)
        a.tick_params(length=2.5, width=0.6)

    ax.legend(handles=[
        Line2D([], [], marker="o", ls="-", color=C_NEUTRAL, ms=3,
               lw=0.7, alpha=0.7, label="bloque completo (línea)"),
        Line2D([], [], marker="o", ls="", markerfacecolor="none",
               markeredgecolor=C_NEUTRAL, ms=4, label="fuera del bloque"),
        Line2D([], [], marker="o", ls="-", color=C_FNN, lw=2.2, ms=6,
               mec="white", mew=0.8, label="mediana (todas)"),
        Line2D([], [], marker="D", ls="--", color=C_FNN, lw=1.4, ms=4.5,
               mfc="white", mew=1.0, label="media (todas)"),
        Line2D([], [], marker="*", ls="", color=C_CLASSICAL, ms=10,
               label="mejor ejecución global"),
    ], loc="upper right", fontsize=6.1, frameon=False,
        handletextpad=0.4, labelspacing=0.22)

    fig.tight_layout()
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    dest = out / "fig12_barrido_grid.png"
    fig.savefig(dest, dpi=220, bbox_inches="tight")
    print(f"escrito {dest}  ({len(completos)} bloques, {len(filas)} ejecuciones)")


if __name__ == "__main__":
    main()
