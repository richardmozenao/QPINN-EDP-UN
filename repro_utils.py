"""Utilidades para orquestar la reproducción desde el notebook.

No implementa física ni modelos: localiza la raíz del repositorio, reúne las
métricas ya guardadas, prepara los directorios que esperan los scripts de
figuras y ejecuta esos scripts con el intérprete actual.
"""
from __future__ import annotations

import csv
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

REQUERIDOS = ("train.py", "edp/heat_edp.py", "ClassicalPinn.py",
              "FNN_TE_QPINN.py", "QNN_TE_QPINN.py")


def raiz_repo(inicio: Path | str | None = None) -> Path:
    """Sube desde el directorio actual hasta encontrar los módulos del repo."""
    actual = Path(inicio or Path.cwd()).resolve()
    for base in (actual, *actual.parents):
        if all((base / f).exists() for f in REQUERIDOS):
            return base
    raise FileNotFoundError(
        "no se encontró la raíz del repositorio; abra el notebook desde el repo")


def sha256(ruta: Path | str) -> str:
    h = hashlib.sha256()
    with open(ruta, "rb") as fh:
        for bloque in iter(lambda: fh.read(1 << 20), b""):
            h.update(bloque)
    return h.hexdigest()


def leer_metricas(raices) -> list[dict]:
    """Devuelve todas las métricas con l2_rel, sin duplicados exactos."""
    filas, vistos = [], set()
    for raiz in raices:
        raiz = Path(raiz)
        if not raiz.exists():
            continue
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
            m = dict(m)
            m["_ruta"] = str(f)
            filas.append(m)
    return filas


def leer_csv(ruta: Path | str) -> list[dict]:
    with open(ruta) as fh:
        return list(csv.DictReader(fh))


def preparar_stage(destino: Path | str, mapa) -> list[dict]:
    """Copia artefactos con los nombres que esperan los scripts de figuras.

    mapa: secuencia de (origen, nombre_destino). El directorio se reconstruye
    desde cero para que no queden archivos de una ejecución anterior.
    """
    destino = Path(destino)
    faltan = [str(o) for o, _ in mapa if not Path(o).exists()]
    if faltan:
        raise FileNotFoundError("faltan artefactos:\n" + "\n".join(faltan))
    shutil.rmtree(destino, ignore_errors=True)
    destino.mkdir(parents=True, exist_ok=True)
    filas = []
    for origen, nombre in mapa:
        origen = Path(origen)
        salida = destino / nombre
        shutil.copy2(origen, salida)
        filas.append({"archivo": nombre, "origen": str(origen),
                      "sha256": sha256(salida), "bytes": salida.stat().st_size})
    with open(destino / "procedencia.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["archivo", "origen", "sha256",
                                           "bytes"])
        w.writeheader()
        w.writerows(filas)
    return filas


def ejecutar(script: str, *args, cwd: Path | str | None = None):
    """Ejecuta un script del repo con el mismo intérprete del notebook."""
    raiz = raiz_repo()
    cmd = [sys.executable, str(raiz / script), *map(str, args)]
    print("$", " ".join(cmd))
    r = subprocess.run(cmd, cwd=cwd or raiz, text=True,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if r.stdout:
        print(r.stdout.rstrip())
    if r.returncode != 0:
        raise RuntimeError(f"{script} terminó con código {r.returncode}")
    return r


def tabla_md(cabeceras, filas) -> str:
    """Tabla en Markdown; se muestra con IPython.display.Markdown."""
    lineas = ["| " + " | ".join(str(c) for c in cabeceras) + " |",
              "|" + "|".join("---" for _ in cabeceras) + "|"]
    for fila in filas:
        lineas.append("| " + " | ".join(str(x) for x in fila) + " |")
    return "\n".join(lineas)


def fmt(x, cifras: int = 3) -> str:
    """Notación científica con coma decimal, como en el informe."""
    if x is None:
        return "n/d"
    mantisa, exponente = f"{float(x):.{cifras}e}".split("e")
    return f"{mantisa.replace('.', ',')}e{int(exponente):+d}"

def fmt_tiempo(segundos, cifras: int = 1) -> str:
    """Duración legible: segundos si no supera 1 min; minutos en otro caso."""
    s = float(segundos)
    if s > 60.0:
        return f"{s / 60.0:.{cifras}f}".replace(".", ",") + " min"
    return f"{s:.0f} s"
