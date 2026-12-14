"""Figura C: dispersión pareada clásica vs FNN-TE (misma semilla, misma máquina).

Lee los JSON del grid de `lab` y dibuja cada par como un punto:
x = L2 clásica, y = L2 FNN. La diagonal y=x separa quién gana; se anotan los
puntos y el recuento. El eje es log-log para que se vean los dos órdenes de
magnitud que separan a la QNN (no incluida aquí).

Por defecto superpone dos campañas: lambda=30 (círculos) y lambda=10
(estrellas), ambas con n=6, L=3 y la misma máquina.

Uso: python scripts/figuras/fig07_pares_1d.py
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FixedFormatter, FixedLocator, LogLocator, NullFormatter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paleta import C_CLASSICAL, C_FNN, GRID  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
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


def load_seed42(csv_path: Path) -> tuple[int, float, float] | None:
    """Par de la semilla 42 (config. de referencia, lambda=10, n=6) del CSV."""
    vals: dict[str, float] = {}
    with csv_path.open() as fh:
        for r in csv.DictReader(fh):
            if (r["problema"] == "heat" and r["seed"] == "42"
                    and r["modelo"] in ("classical", "fnn_te")
                    and abs(float(r["lambda"]) - 10.0) < 1e-12
                    and r["n_coloc"] == "2400"
                    and r["fuente"].startswith("outputs/heat/")):
                vals[r["modelo"]] = float(r["l2_rel"])
    if "classical" in vals and "fnn_te" in vals:
        return 42, vals["classical"], vals["fnn_te"]
    return None


# Desplazamientos de las etiquetas de semilla para que no se pisen entre sí.
OFFSETS_LAM10 = {
    0: (5, 3), 1: (-10, -10), 2: (5, 4), 3: (-9, -12), 4: (5, 3),
    5: (-8, 5), 6: (5, -10), 7: (-9, 4), 8: (5, -10), 9: (-10, 2),
    10: (-10, -9), 11: (-11, 0), 12: (-10, 0), 13: (-10, 3), 14: (-10, -8),
    15: (5, -6), 16: (6, 3), 17: (4, -10), 18: (-10, 3), 19: (5, 3),
}



def main() -> None:
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--lam", type=float, default=30.0)
    ap.add_argument("--lam-extra", type=float, default=10.0,
                    help="segunda campaña que se superpone con estrellas")
    ap.add_argument("--dir-datos", default=None,
                    help="directorio con los JSON pareados; por defecto"
                         " outputs/ruido_lab/lam<lam>")
    ap.add_argument("--dir-extra", default=None,
                    help="directorio de la segunda campaña; por defecto el"
                         " hermano lam<lam-extra> o outputs/ruido_lab/lam<lam-extra>")
    ap.add_argument("--outdir", default=str(OUT))
    args = ap.parse_args()
    OUT = Path(args.outdir)
    datos = Path(args.dir_datos) if args.dir_datos else \
        REPO / "outputs" / "ruido_lab" / f"lam{int(args.lam)}"
    lam = args.lam
    pares = load_pairs(datos, lam)

    extra = args.lam_extra
    pares_extra = []
    if extra != lam:
        if args.dir_extra:
            datos_extra = Path(args.dir_extra)
        else:
            datos_extra = datos.parent / f"lam{int(extra)}"
            if not datos_extra.exists():
                datos_extra = REPO / "outputs" / "ruido_lab" / f"lam{int(extra)}"
        if datos_extra.exists():
            pares_extra = load_pairs(datos_extra, extra)

    if not pares and not pares_extra:
        sys.exit(f"sin pares en {datos}")

    todos = pares + pares_extra
    cl = [p[1] for p in todos]
    fn = [p[2] for p in todos]
    gana_cl = sum(1 for _, c, f in pares if c < f)
    gana_cl_extra = sum(1 for _, c, f in pares_extra if c < f)

    fig, ax = plt.subplots(figsize=(5.5, 5.2))
    lim = [min(cl + fn) * 0.75, max(cl + fn) * 1.35]
    ax.plot(lim, lim, ls="--", lw=1.0, color="0.45", zorder=1,
            label="empate ($L_2$ iguales)")
    # zona donde gana cada modelo, sombreada suave
    ax.fill_between(lim, lim, [lim[1]] * 2, color=C_CLASSICAL, alpha=0.06, zorder=0)
    ax.fill_between(lim, [lim[0]] * 2, lim, color=C_FNN, alpha=0.06, zorder=0)

    ax.scatter([p[1] for p in pares], [p[2] for p in pares], s=42,
               color=C_CLASSICAL, edgecolor="black", linewidth=0.5,
               zorder=3, label=rf"$\lambda={lam:.0f}$ ({len(pares)} semillas)")
    for s, c, f in pares:
        ax.annotate(str(s), (c, f), fontsize=5.5, xytext=(3, 3),
                    textcoords="offset points", color="0.5", zorder=5)
    if pares_extra:
        ax.scatter([p[1] for p in pares_extra], [p[2] for p in pares_extra],
                   s=130, marker="*", color=C_FNN, edgecolor="black",
                   linewidth=0.4, zorder=4,
                   label=rf"$\lambda={extra:.0f}$ ({len(pares_extra)} semillas)")
        for s, c, f in pares_extra:
            ax.annotate(str(s), (c, f), fontsize=6.2,
                        xytext=OFFSETS_LAM10.get(s, (3, -8)),
                        textcoords="offset points", color="#1C4A6B",
                        fontweight="bold", zorder=5.5,
                        bbox=dict(fc="white", ec="none", alpha=0.78,
                                  pad=0.2))

    # Semilla 42: configuración de referencia (lambda=10, n=6), fuera de los
    # 20 pares. Se marca aparte para no alterar el recuento 14/20.
    sem42 = load_seed42(REPO / "outputs" / "metricas_todas.csv")
    if sem42 is not None and (abs(lam - 10.0) < 1e-12
                              or abs(extra - 10.0) < 1e-12):
        _, c42, f42 = sem42
        ax.scatter([c42], [f42], s=240, marker="*", color=C_FNN,
                   edgecolor="black", linewidth=0.9, zorder=6)
        ax.annotate("42", (c42, f42), xytext=(30, -28),
                    textcoords="offset points", fontsize=7,
                    fontweight="bold", color="#1C4A6B", zorder=7,
                    arrowprops=dict(arrowstyle="-", lw=0.6,
                                    color="#1C4A6B", shrinkA=0, shrinkB=3),
                    bbox=dict(fc="white", ec="#1C4A6B", lw=0.5,
                              alpha=0.95, pad=0.2))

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
    ax.grid(True, which="both", ls=":", lw=0.4, color=GRID)
    ax.text(0.03, 0.97, "gana la clásica", transform=ax.transAxes,
            ha="left", va="top", fontsize=9, color="#7A2E14")
    ax.text(0.97, 0.03, "gana la FNN-TE", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=9, color="#1C4A6B")
    resumen = []
    if pares:
        resumen.append(rf"$\lambda={lam:.0f}$: clásica gana {gana_cl}/{len(pares)}")
    if pares_extra:
        resumen.append(rf"$\lambda={extra:.0f}$: clásica gana "
                       f"{gana_cl_extra}/{len(pares_extra)}")
    ax.set_title(rf"Pares con igualdad de condiciones ($n=6$, $L=3$)"
                 "\n" + " · ".join(resumen), fontsize=10)
    # Leyenda arriba a la derecha: abajo tapaba la etiqueta "gana la FNN-TE",
    # y arriba a la izquierda caía sobre las semillas 9 y 14.
    ax.legend(loc="upper right", fontsize=8, framealpha=0.9)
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
