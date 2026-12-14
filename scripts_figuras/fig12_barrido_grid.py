"""Grid n x semilla de la FNN-TE: cada semilla es una linea, la mediana manda.

(a) $L_2$ de cada bloque (semilla) frente a $n$, con la mediana por $n$
    marcada. (b) cuantos bloques gana cada $n$.

Lee los metrics.json de outputs/barrido_qubits_seeds (y gpu/). Excluye la
semilla 42 en GPU, que es calibracion de dispositivo.

Uso:
    python scripts_figuras/fig12_barrido_grid.py
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "outputs" / "figuras"
C_FNN = "#1F6F9E"
C_NEUTRO = "#9A9A9A"
GRID = "#E3E3E3"


def carga(base: Path):
    blk = defaultdict(dict)
    for f in base.rglob("*_metrics.json"):
        try:
            d = json.loads(f.read_text())
        except Exception:
            continue
        if d.get("model") != "fnn_te" or d.get("problem") != "heat":
            continue
        tag = "cuda" if "gpu" in f.parts else "cpu"
        blk[f"{tag}:{d['seed']}"][int(d["n_qubits"])] = d["l2_rel"]
    blk.pop("cuda:42", None)          # calibracion de dispositivo, no bloque
    return blk


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=str(REPO / "outputs" / "barrido_qubits_seeds"))
    ap.add_argument("--outdir", default=str(OUT))
    args = ap.parse_args(argv)

    blk = carga(Path(args.base))
    completo = sorted(k for k in blk
                      if all(n in blk[k] for n in range(2, 7)))
    ns = [2, 3, 4, 5, 6, 7]

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.9),
                                  gridspec_kw={"width_ratios": [1.55, 1.0]})

    for i, k in enumerate(completo):
        ys = [blk[k].get(n) for n in ns]
        ax.plot(ns[:5], ys[:5], "-o", color=C_NEUTRO, lw=0.7, ms=2.6,
                alpha=0.55, zorder=2)
        if ys[5] is not None:
            ax.plot([5, 6, 7], [ys[3], ys[4], ys[5]], "-o", color=C_NEUTRO,
                    lw=0.7, ms=2.6, alpha=0.55, zorder=2)

    med, N = [], []
    for n in ns:
        v = sorted(blk[k][n] for k in blk if n in blk[k]
                   and (k in completo or n == 7))
        med.append(float(np.median(v)))
        N.append(len(v))
        ax.plot([n - 0.22, n + 0.22], [med[-1]] * 2, color=C_FNN, lw=2.2,
                zorder=5)
    ax.plot(ns, med, "o", color=C_FNN, ms=6, zorder=6, mec="white", mew=0.8)
    ax.set_yscale("log")
    ax.set_xticks(ns)
    ax.set_xticklabels([f"{n}\nN={c}" for n, c in zip(ns, N)])
    ax.set_xlabel("qubits $n$  (y semillas por $n$)")
    ax.set_ylabel(r"$L_2$ relativo (FNN-TE, $\lambda=10$)")
    ax.set_title("(a)  $L_2$ por semilla; barra = mediana", loc="left",
                 pad=6)
    ax.set_ylim(2.6e-4, 3.0e-3)

    gan = Counter(min(blk[k], key=blk[k].get) for k in blk
                  if len(blk[k]) >= 6 or k in completo)
    # solo bloques n=2..6 (los unicos homogeneos)
    gan = Counter(min(ns[:5], key=lambda n: blk[k][n]) for k in completo)
    ax2.bar([str(n) for n in ns[:5]], [gan.get(n, 0) for n in ns[:5]],
            color=C_FNN, alpha=0.85, width=0.65)
    for i, n in enumerate(ns[:5]):
        ax2.text(i, gan.get(n, 0) + 0.05, str(gan.get(n, 0)), ha="center",
                 fontsize=7, color="#333")
    ax2.set_ylim(0, max(gan.values()) + 1)
    ax2.set_xlabel("$n$ ganador por semilla")
    ax2.set_ylabel("nº de semillas")
    ax2.set_title("(b)  Ganador por semilla", loc="left", pad=6)

    for a in (ax, ax2):
        a.grid(True, which="major", color=GRID, lw=0.6, zorder=0)
        a.set_axisbelow(True)
        a.tick_params(length=2.5, width=0.6)

    fig.tight_layout()
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    dest = out / "fig12_barrido_grid.png"
    fig.savefig(dest, dpi=220)
    print(f"escrito {dest}  ({len(completo)} bloques)")


if __name__ == "__main__":
    main()
