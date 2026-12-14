"""Reúne todos los metrics.json del repositorio en un solo CSV.

Uso:
    python scripts/unificar_metricas.py outputs/metricas_todas.csv outputs/heat ...
    python scripts/unificar_metricas.py outputs/metricas_todas.csv     # raíces por defecto

Las filas duplicadas (misma configuración y mismo L2) se descartan: una misma
ejecución puede estar copiada en dos directorios por comodidad.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RAICES = ("outputs/heat", "outputs/sens", "outputs/barrido",
          "outputs/fnn_n6_local", "outputs/ruido", "outputs/ruido30",
          "outputs/ruido_lab", "outputs/barrido_qubits_seeds")
COLS = ["modelo", "problema", "lambda", "seed", "n_qubits", "n_layers",
        "n_params", "n_coloc", "device", "epochs", "final_loss", "l2_rel",
        "l_inf", "t_total_s", "s_iter", "evals", "fuente"]


def fila(m: dict, fuente: str) -> dict:
    return {
        "modelo": m.get("model"),
        "problema": m.get("problem", "heat"),
        "lambda": m.get("lam"),
        "seed": m.get("seed"),
        "n_qubits": m.get("n_qubits") or "",
        "n_layers": m.get("n_layers") or "",
        "n_params": m.get("n_params"),
        "n_coloc": m.get("n_collocation_total"),
        "device": m.get("device"),
        "epochs": m.get("epochs"),
        "final_loss": m.get("final_loss"),
        "l2_rel": m.get("l2_rel"),
        "l_inf": m.get("l_inf"),
        "t_total_s": m.get("total_time_s"),
        "s_iter": m.get("s_per_iter"),
        "evals": m.get("closure_evals"),
        "fuente": fuente,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="CSV unificado de métricas")
    ap.add_argument("salida", nargs="?", default="outputs/metricas_todas.csv")
    ap.add_argument("raices", nargs="*", default=list(RAICES))
    args = ap.parse_args(argv)

    filas, vistos = [], set()
    for raiz in args.raices:
        raiz = Path(raiz)
        if not raiz.is_absolute():
            raiz = REPO / raiz
        if not raiz.exists():
            continue
        etiqueta = raiz.relative_to(REPO) if raiz.is_relative_to(REPO) else raiz
        for f in sorted(raiz.rglob("*_metrics.json")):
            try:
                m = json.loads(f.read_text())
            except (OSError, json.JSONDecodeError):
                continue
            if "l2_rel" not in m:
                continue
            clave = (m.get("model"), m.get("problem"), m.get("lam"),
                     m.get("seed"), m.get("n_qubits"), m.get("n_layers"),
                     m.get("n_collocation_total"), round(m["l2_rel"], 12))
            if clave in vistos:
                continue
            vistos.add(clave)
            rel = f.relative_to(raiz)
            filas.append(fila(m, f"{etiqueta}/{rel}"))

    filas.sort(key=lambda r: (r["modelo"] or "", r["problema"] or "",
                              r["l2_rel"] if r["l2_rel"] is not None else 1e9))
    salida = Path(args.salida)
    if not salida.is_absolute():
        salida = REPO / salida
    with open(salida, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLS)
        w.writeheader()
        w.writerows(filas)

    print(f"{len(filas)} ejecuciones -> {salida}")
    for modelo in ("classical", "fnn_te", "qnn_te"):
        xs = [r["l2_rel"] for r in filas
              if r["modelo"] == modelo and r["l2_rel"] is not None]
        if xs:
            print(f"  {modelo:10s} n={len(xs):3d}  mejor={min(xs):.3e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
