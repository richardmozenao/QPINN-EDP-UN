"""Genera las filas LaTeX del barrido de qubits a partir del grid n x semilla.

Sustituye los valores de un solo seed del Cuadro del barrido por la mediana y
el rango entre semillas, y añade la tabla de "ganador por semilla" y el
resultado de los tests. Pensado para pegar en latex/main.tex sin hacer
aritmética a mano.

Uso:
    python scripts/tabla_barrido_grid.py --dirs outputs/barrido_qubits_seeds
    python scripts/tabla_barrido_grid.py --dirs outputs/barrido_qubits_seeds \
        outputs/barrido_qubits_seeds/gpu --salida /tmp/tabla_qubits.tex
"""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from analizar_grid_qubits import cargar, tabla_por_n, REPO


def num(x: float, dec: int = 3) -> str:
    """6.161e-04 -> 6,161e-4 (coma decimal y exponente sin cero)."""
    s = f"{x:.{dec}e}"
    mant, exp = s.split("e")
    exp = int(exp)
    return f"{mant.replace('.', ',')}e{exp}"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", nargs="+", default=["outputs/barrido_qubits_seeds"])
    ap.add_argument("--lam", type=float, default=10.0)
    ap.add_argument("--salida", default=None)
    args = ap.parse_args(argv)

    dirs = [Path(d) if Path(d).is_absolute() else REPO / d for d in args.dirs]
    filas = [r for r in cargar(dirs) if abs(r["lam"] - args.lam) < 1e-9]
    if not filas:
        print("sin corridas")
        return 1
    por_n = tabla_por_n(filas)
    ns = sorted(por_n)

    bloques_por_n = {n: {r["bloque"] for r in filas if r["n"] == n} for n in ns}
    comunes = sorted(set.intersection(*bloques_por_n.values()))
    M = np.array([[r["l2"] for r in sorted(
        [x for x in filas if x["bloque"] == s], key=lambda x: x["n"])]
        for s in comunes]) if comunes else np.empty((0, len(ns)))
    ganadores = Counter(ns[int(np.argmin(f))] for f in M) if len(M) else Counter()

    lin: list[str] = []
    lin.append(f"% {len(filas)} corridas, {len(comunes)} bloques completos "
               f"({', '.join(comunes)})")
    lin.append("% filas L2 / Linf de la FNN-TE: mediana [min--max] por n")
    for campo in ("l2", "linf"):
        celdas = []
        for n in ns:
            v = sorted(r[campo] for r in filas if r["n"] == n)
            celdas.append(f"{num(np.median(v))} "
                          f"[{num(min(v))}, {num(max(v))}]")
        nombre = r"FNN-TE $L_2$" if campo == "l2" else r"FNN-TE $L_\infty$"
        lin.append(nombre + " & " + " & ".join(celdas) + r" \\")
    linea_n = " & ".join(str(n) for n in ns)
    lin.append("% n & " + linea_n)

    if len(M):
        # tests
        try:
            from scipy.stats import friedmanchisquare, binomtest
            stat, p = friedmanchisquare(*M.T)
            k5 = ganadores.get(5, 0)
            pb = binomtest(k5, len(comunes), 1.0 / len(ns),
                           alternative="greater").pvalue
            lin.append(f"% Friedman chi2={stat:.2f} p={p:.3f} "
                       f"(k={len(ns)}, N={len(comunes)})")
            lin.append(f"% n=5 gana en {k5}/{len(comunes)} bloques "
                       f"(H0 1/{len(ns)}): p binomial={pb:.4f}")
        except Exception as exc:
            lin.append(f"% [aviso] tests no disponibles: {exc}")
        lin.append("% ganador por semilla: "
                   + ", ".join(f"n={k}:{v}" for k, v in sorted(ganadores.items())))

    texto = "\n".join(lin)
    print(texto)
    if args.salida:
        Path(args.salida).write_text(texto + "\n")
        print(f"\nescrito {args.salida}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
