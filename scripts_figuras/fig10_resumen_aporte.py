"""Figura de resumen del aporte propio: barrido de qubits y coste/precision.

(a) L2 de FNN-TE y QNN-TE frente a n (dos ejes porque sus escalas difieren
    30x), con n=5 marcado como minimo y n=6 como el del paper.
(b) Las 91 ejecuciones de calor: L2 frente a parametros entrenables, con la mejor
    de cada arquitectura marcada con estrella.

Lee metricas_todas.csv. Uso:
    python scripts_figuras/fig10_resumen_aporte.py
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedFormatter, FixedLocator, NullFormatter

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "outputs" / "figuras"
CSV = REPO / "outputs" / "metricas_todas.csv"

# Paleta calida/fria coherente con las demas figuras del informe.
C_CLS = "#B5441E"   # clasica: terracota
C_FNN = "#1F6F9E"   # FNN-TE: azul
C_QNN = "#6B4C9A"   # QNN-TE: morado
GRIS = "#4D4D4D"
GRID = "#E3E3E3"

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


def barrido(rows: list[dict]) -> dict[str, dict[int, dict]]:
    """FNN/QNN a lambda=10, seed 42, L=3. Si hay dos ejecuciones para un n
    (n=6 en CPU y GPU) se toma la de GPU, que es la del cuadro."""
    out: dict[str, dict[int, dict]] = {"fnn_te": {}, "qnn_te": {}}
    for r in rows:
        if r["problema"] != "heat" or r["modelo"] not in out:
            continue
        if float(r["lambda"]) != 10.0 or int(r["seed"]) != 42:
            continue
        if not r["n_qubits"] or int(r["n_layers"] or 0) != 3:
            continue
        if float(r["l2_rel"]) > 0.2:      # ejecución QNN con encoding por defecto
            continue
        n = int(r["n_qubits"])
        prev = out[r["modelo"]].get(n)
        if prev is None or (prev["device"] != "cuda" and r["device"] == "cuda"):
            out[r["modelo"]][n] = r
    return out


def main() -> None:
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(CSV))
    ap.add_argument("--outdir", default=str(OUT))
    args = ap.parse_args()
    OUT = Path(args.outdir)
    rows = leer_csv(Path(args.csv))
    sw = barrido(rows)

    fig, (ax_a, ax_c) = plt.subplots(
        1, 2, figsize=(7.0, 2.55), gridspec_kw={"width_ratios": [1.0, 1.22]})

    # ------------------------------------------------------------------ (a)
    ns_f = sorted(sw["fnn_te"])
    ns_q = sorted(sw["qnn_te"])
    y_f = [float(sw["fnn_te"][n]["l2_rel"]) for n in ns_f]
    y_q = [float(sw["qnn_te"][n]["l2_rel"]) for n in ns_q]

    ax_a.axvspan(4.72, 5.28, color="#F0F0F0", zorder=0)
    ax_a.axvline(6, color="#B0B0B0", ls=(0, (2, 1.6)), lw=0.9, zorder=1)
    ax_a.set_yscale("log")
    ax_a.plot(ns_f, y_f, "-o", color=C_FNN, lw=1.5, ms=4.5,
              mec="white", mew=0.7, zorder=4)
    ax_a.set_ylabel(r"$L_2$  FNN-TE", color=C_FNN)
    ax_a.tick_params(axis="y", colors=C_FNN)
    ax_a.set_ylim(3.9e-4, 9.2e-4)
    ax_a.yaxis.set_major_locator(FixedLocator([4e-4, 5e-4, 7e-4, 9e-4]))
    ax_a.yaxis.set_major_formatter(FixedFormatter(
        [r"$4{\times}10^{-4}$", r"$5{\times}10^{-4}$",
         r"$7{\times}10^{-4}$", r"$9{\times}10^{-4}$"]))
    ax_a.yaxis.set_minor_formatter(NullFormatter())

    ax_r = ax_a.twinx()
    ax_r.spines["right"].set_visible(True)
    ax_r.spines["right"].set_color(C_QNN)
    ax_r.plot(ns_q, y_q, "-s", color=C_QNN, lw=1.5, ms=4.0,
              mec="white", mew=0.7, zorder=4)
    ax_r.set_yscale("log")
    ax_r.set_ylabel(r"$L_2$  QNN-TE", color=C_QNN, labelpad=6)
    ax_r.tick_params(axis="y", colors=C_QNN)
    ax_r.set_ylim(1.5e-2, 7.5e-2)
    ax_r.yaxis.set_major_locator(FixedLocator([2e-2, 3e-2, 5e-2, 7e-2]))
    ax_r.yaxis.set_major_formatter(FixedFormatter(
        [r"$2{\times}10^{-2}$", r"$3{\times}10^{-2}$",
         r"$5{\times}10^{-2}$", r"$7{\times}10^{-2}$"]))
    ax_r.yaxis.set_minor_formatter(NullFormatter())

    ax_a.set_xlim(1.6, 7.5)
    ax_a.set_xticks(range(2, 8))
    ax_a.set_xlabel("qubits $n$")
    ax_a.set_title("(a)  Barrido de qubits", loc="left", pad=6)
    ax_a.text(4.62, 8.95e-4, "$n=5$", ha="center", va="top", fontsize=7,
              color=GRIS)
    ax_a.text(6.35, 8.95e-4, "paper", ha="left", va="top", fontsize=6.5,
              color=GRIS, style="italic")
    ax_a.annotate("4,36e-4", xy=(5, y_f[ns_f.index(5)]), xytext=(7, -10),
                  textcoords="offset points", fontsize=6.5, color=C_FNN,
                  ha="left")
    ax_a.annotate("plana", xy=(5.55, float(sw["qnn_te"][5]["l2_rel"])),
                  xytext=(8, -12), textcoords="offset points", fontsize=6.5,
                  color=C_QNN)

    # ------------------------------------------------------------------ (b)
    heat = [r for r in rows if r["problema"] == "heat"]
    for modelo, color, etiqueta in (("classical", C_CLS, "PINN clásica"),
                                    ("fnn_te", C_FNN, "FNN-TE-QPINN"),
                                    ("qnn_te", C_QNN, "QNN-TE-QPINN")):
        xs = [int(r["n_params"]) for r in heat if r["modelo"] == modelo]
        ys = [float(r["l2_rel"]) for r in heat if r["modelo"] == modelo]
        ax_c.scatter(xs, ys, s=16, color=color, alpha=0.35, linewidth=0,
                     zorder=2, label=etiqueta)

    mejores = {}
    for modelo in ("classical", "fnn_te", "qnn_te"):
        cand = [r for r in heat if r["modelo"] == modelo]
        mejores[modelo] = min(cand, key=lambda r: float(r["l2_rel"]))
    for modelo, color in (("classical", C_CLS), ("fnn_te", C_FNN),
                          ("qnn_te", C_QNN)):
        m = mejores[modelo]
        ax_c.scatter([int(m["n_params"])], [float(m["l2_rel"])], s=95,
                     marker="*", color=color, edgecolor="white", linewidth=0.7,
                     zorder=5)

    ax_c.set_xscale("log")
    ax_c.set_yscale("log")
    ax_c.set_xlim(35, 1.25e4)
    ax_c.set_ylim(2.2e-4, 2.0)
    ax_c.set_xlabel("parámetros entrenables")
    ax_c.set_ylabel(r"$L_2$ relativo")
    ax_c.set_title("(b)  Coste y precisión", loc="left", pad=6)
    ax_c.xaxis.set_major_locator(FixedLocator([50, 100, 300, 1000, 8000]))
    ax_c.xaxis.set_major_formatter(FixedFormatter(["50", "100", "300", "1 000", "8 000"]))
    ax_c.xaxis.set_minor_formatter(NullFormatter())
    ax_c.yaxis.set_major_locator(FixedLocator([1e-3, 1e-2, 1e-1, 1]))
    ax_c.yaxis.set_major_formatter(FixedFormatter(
        [r"$10^{-3}$", r"$10^{-2}$", r"$10^{-1}$", r"$1$"]))
    ax_c.yaxis.set_minor_formatter(NullFormatter())

    ax_c.legend(handles=[
        Line2D([], [], marker="o", ls="", color=C_CLS, ms=5,
               label="PINN clásica · 2,64e-4"),
        Line2D([], [], marker="o", ls="", color=C_FNN, ms=5,
               label="FNN-TE · 4,36e-4"),
        Line2D([], [], marker="o", ls="", color=C_QNN, ms=5,
               label="QNN-TE · 1,73e-2"),
        Line2D([], [], marker="*", ls="", color="#777777", ms=8,
               label="mejor ejecución"),
    ], loc="upper right", handletextpad=0.3, labelspacing=0.2, borderpad=0.1)

    # ------------------------------------------------------------------ comun
    for ax in (ax_a, ax_c):
        ax.grid(True, which="major", color=GRID, lw=0.6, zorder=0)
        ax.set_axisbelow(True)
        ax.tick_params(length=2.5, width=0.6)

    fig.subplots_adjust(left=0.115, right=0.965, bottom=0.20, top=0.89,
                        wspace=0.62)
    OUT.mkdir(parents=True, exist_ok=True)
    destino = OUT / "fig10_resumen_aporte.png"
    fig.savefig(destino, dpi=220)
    try:
        etiqueta = destino.relative_to(REPO)
    except ValueError:
        etiqueta = destino
    print(f"  -> {etiqueta}")
    print("  barrido FNN:", {n: f"{v:.3e}" for n, v in zip(ns_f, y_f)})
    print("  barrido QNN:", {n: f"{v:.3e}" for n, v in zip(ns_q, y_q)})
    print("  mejores:", {k: f"{float(v['l2_rel']):.3e} @{v['n_params']}"
                         for k, v in mejores.items()})


if __name__ == "__main__":
    main()
