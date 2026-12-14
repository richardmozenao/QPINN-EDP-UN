"""Analisis del grid n x semilla (FNN-TE): separa el efecto de n del de semilla.

Lee los `*_metrics.json` (o el `resumen.csv`) que deja `scripts/grid_qubits_seeds.py` y
responde la pregunta del barrido con la semilla como factor de bloqueo:

1. Distribucion por n (N, mediana, min, max, IQR).
2. Grafico de dispersion (opcional): puntos por semilla y mediana por n.
3. Test de Friedman (rangos por bloque de semilla): ¿hay efecto de n?
4. Ganador por semilla + test binomial: si n=5 fuera el mejor, deberia ganar
   en la mayoria de las semillas; bajo H0 gana 1 de cada 6 veces.
5. Post-hoc pareado n=5 vs el resto (Wilcoxon de rangos con signo, exacto si
   hay pocas semillas).

Uso:
    python scripts/analizar_grid_qubits.py --dirs outputs/barrido_qubits_seeds
    python scripts/analizar_grid_qubits.py --dirs outputs/barrido_qubits_seeds outputs/barrido_qubits_seeds/gpu
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]


def cargar(dirs: list[Path]) -> list[dict]:
    filas: dict[tuple, dict] = {}
    for d in dirs:
        for f in sorted(d.rglob("*_metrics.json")):
            try:
                m = json.loads(f.read_text())
            except Exception:
                continue
            if m.get("model") != "fnn_te" or m.get("problem") != "heat":
                continue
            k = (m.get("n_qubits"), m.get("seed"), m.get("lam"),
                 m.get("device"))
            # si hubiera duplicados, se queda el de mas tiempo computado
            if k in filas and filas[k]["t"] > m.get("total_time_s", 0):
                continue
            filas[k] = {
                "n": int(m["n_qubits"]), "seed": int(m["seed"]),
                "bloque": f"{m.get('device')}:{int(m['seed'])}",
                "lam": float(m.get("lam", 10.0)), "l2": float(m["l2_rel"]),
                "linf": float(m["l_inf"]), "params": m.get("n_params"),
                "t": m.get("total_time_s", 0.0),
                "device": m.get("device"),
                "pde": (m.get("final_loss_parts") or {}).get("pde"),
                "fuente": str(f.relative_to(REPO)) if f.is_relative_to(REPO) else str(f),
            }
    return list(filas.values())


def tabla_por_n(filas: list[dict]) -> dict[int, list[float]]:
    out: dict[int, list[float]] = defaultdict(list)
    for r in filas:
        out[r["n"]].append(r["l2"])
    return {n: sorted(v) for n, v in sorted(out.items())}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", nargs="+", default=["outputs/barrido_qubits_seeds"])
    ap.add_argument("--lam", type=float, default=10.0)
    ap.add_argument("--qubits", default=None,
                    help="subconjunto de n, p. ej. '2-6' (util mientras el n=7 "
                         "sigue corriendo: el bloque se cierra sin el)")
    ap.add_argument("--grafico", default=None,
                    help="si se da, guarda el PNG en esta ruta")
    args = ap.parse_args(argv)

    dirs = [Path(d) if Path(d).is_absolute() else REPO / d for d in args.dirs]
    filas = [r for r in cargar(dirs) if abs(r["lam"] - args.lam) < 1e-9]
    if args.qubits:
        from grid_qubits_seeds import enteros as _ent
        permitidos = set(_ent(args.qubits))
        filas = [r for r in filas if r["n"] in permitidos]
    if not filas:
        print(f"sin corridas en {[str(d) for d in dirs]}")
        return 1

    # Una semilla = un bloque. Si una misma semilla corrió en dos dispositivos
    # (la 42, por calibración), se queda el bloque del primer dispositivo y el
    # otro NO entra en el análisis: solo se reporta como desplazamiento entre
    # dispositivos. Así ninguna semilla se cuenta dos veces.
    por_semilla: dict[int, list[str]] = defaultdict(list)
    for r in filas:
        por_semilla[r["seed"]].append(r["bloque"])
    calib = {s: sorted(set(b)) for s, b in por_semilla.items() if len(set(b)) > 1}
    for semilla, bloques in calib.items():
        conserva = bloques[0]
        descartado = [b for b in bloques if b != conserva]
        filas_calib = [r for r in filas if r["seed"] == semilla]
        filas = [r for r in filas
                 if not (r["seed"] == semilla and r["bloque"] != conserva)]
        print(f"\nsemilla {semilla} apareció en {bloques} -> se usa {conserva}; "
              f"{descartado} queda como calibración de dispositivo")
        for n in sorted({r["n"] for r in filas_calib}):
            v = {r["bloque"]: r["l2"] for r in filas_calib if r["n"] == n}
            if len(v) > 1:
                a, b = sorted(v)
                print(f"  n={n}: {a}={v[a]:.4e}  {b}={v[b]:.4e}  "
                      f"cociente {v[b]/v[a]:.3f}")

    por_n = tabla_por_n(filas)
    ns = sorted(por_n)
    print(f"\n{len(filas)} corridas · n = {ns}\n")
    print(f"{'n':>2} {'N':>3} {'mediana':>10} {'min':>10} {'max':>10} "
          f"{'IQR':>10} {'max/min':>8}")
    for n in ns:
        v = por_n[n]
        q1, q3 = np.percentile(v, [25, 75])
        print(f"{n:>2} {len(v):>3} {np.median(v):>10.3e} {min(v):>10.3e} "
              f"{max(v):>10.3e} {q3-q1:>10.3e} {max(v)/min(v):>8.2f}")

    # ---- bloques completos (mismas semillas en el mismo conjunto de n) -----
    # Si algun n falta en algun bloque (un timeout puntual), se elige el mayor
    # subconjunto de n que TODOS los bloques usados tengan: se pierde una fila,
    # no el bloque entero.
    todos = sorted({r["bloque"] for r in filas})
    ns_uso = list(ns)
    while len(ns_uso) > 1:
        completos = [b for b in todos
                     if all(any(r["bloque"] == b and r["n"] == n for r in filas)
                            for n in ns_uso)]
        if len(completos) >= 2:
            break
        faltas = {n: sum(1 for b in todos
                         if not any(r["bloque"] == b and r["n"] == n
                                    for r in filas))
                  for n in ns_uso}
        peor = max(faltas, key=lambda k: faltas[k])
        print(f"[aviso] se descarta n={peor} del test: falta en {faltas[peor]} "
              f"bloques (timeout)")
        ns_uso.remove(peor)
    if ns_uso != list(ns):
        print(f"[aviso] ventana usada: n={ns_uso} (no {list(ns)})")
        filas = [r for r in filas if r["n"] in ns_uso]
        ns = ns_uso
        por_n = tabla_por_n(filas)
    bloques_por_n = {n: {r["bloque"] for r in filas if r["n"] == n} for n in ns}
    comunes = set.intersection(*bloques_por_n.values()) if ns else set()
    comunes = sorted(comunes)
    print(f"\nbloques completos: {len(comunes)} · {comunes}")
    if len(comunes) >= 2 and len(ns) >= 3:
        M = np.array([[r["l2"] for r in sorted(
            [x for x in filas if x["bloque"] == s], key=lambda x: x["n"])]
            for s in comunes])
        print("\nmatriz (filas = bloque semilla, columnas = n):")
        print("            " + " ".join(f"{n:>9}" for n in ns))
        for s, fila in zip(comunes, M):
            print(f"{s:>11} " + " ".join(f"{v:>9.3e}" for v in fila))

        try:
            from scipy.stats import friedmanchisquare, wilcoxon, binomtest
        except Exception as exc:
            print(f"\n[aviso] sin scipy ({exc}); se omiten los tests")
            return 0

        stat, p = friedmanchisquare(*M.T)
        print(f"\nFriedman (efecto de n, bloqueando por semilla): "
              f"chi2={stat:.2f}, p={p:.3f}, k={len(ns)}, N={len(comunes)}")

        ganadores = Counter(ns[int(np.argmin(fila))] for fila in M)
        print(f"ganador por semilla: {dict(sorted(ganadores.items()))}")
        k_obs = ganadores.get(5, 0)
        pb = binomtest(k_obs, len(comunes), 1.0 / len(ns), alternative="greater")
        print(f"  n=5 gana en {k_obs}/{len(comunes)} semillas  "
              f"(H0: 1/{len(ns)}) -> p binomial = {pb.pvalue:.4f}")

        if 5 in ns:
            i5 = ns.index(5)
            print("\npost-hoc pareado frente a n=5 (Wilcoxon de rangos con signo):")
            for n in ns:
                if n == 5:
                    continue
                d = M[:, i5] - M[:, ns.index(n)]
                try:
                    w = wilcoxon(d)
                    print(f"  n=5 vs n={n}: mediana de la diferencia "
                          f"{np.median(d):+.3e}, p={w.pvalue:.3f}")
                except Exception as exc:
                    print(f"  n=5 vs n={n}: {exc}")

    if args.grafico:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except Exception:
            print("[aviso] sin matplotlib, no se genera el grafico")
            return 0
        fig, ax = plt.subplots(figsize=(4.6, 2.9))
        for n in ns:
            v = por_n[n]
            xs = [n + (i - (len(v) - 1) / 2) * 0.055 for i in range(len(v))]
            ax.scatter(xs, v, s=13, color="#1F6F9E", alpha=0.55, linewidth=0)
            ax.plot([n], [np.median(v)], "o", ms=6, mfc="#1F6F9E",
                    mec="white", mew=0.8, zorder=5)
            ax.plot([n - 0.17, n + 0.17], [np.median(v)] * 2, color="#1F6F9E",
                    lw=1.2, zorder=4)
        ax.set_yscale("log")
        ax.set_xticks(ns)
        ax.set_xlabel("qubits $n$")
        ax.set_ylabel(r"$L_2$ relativo")
        ax.set_title(f"Grid n × semilla ({len(comunes)} bloques completos)")
        ax.grid(True, which="major", color="#E3E3E3", lw=0.6)
        ax.set_axisbelow(True)
        fig.tight_layout()
        Path(args.grafico).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.grafico, dpi=220)
        print(f"\ngrafico: {args.grafico}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
