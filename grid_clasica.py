"""Grid de la clásica: 4 lambda x 9 semillas = 36 configuraciones.

Objetivo: igualar (y superar) el presupuesto de búsqueda de la FNN, que tiene
20 corridas repartidas en n x lambda x semilla x device. Así el "mejor de k"
de la clásica no queda en desventaja por haber probado menos.

La clásica no tiene dimensión de qubits, así que sus ejes son lambda, semilla
y (opcionalmente) nº de puntos de colocación; aquí se usan lambda y semilla,
que son los mismos ejes que comparte con la FNN.

Reanudable: salta los jobs cuyo metrics.json ya existe.
"""
import json
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime

REPO = os.path.expanduser("~/Work/QPINN-EDP-UN")
BASE = "outputs_grid_clasica"
SEEDS = [0, 1, 2, 3, 7, 42, 53, 99, 123]
LAMS = [10, 30, 100, 300]
WORKERS = 2      # el FNN de n=6 sigue usando 5 hilos
THREADS = 3

os.chdir(REPO)
T0 = time.time()


def log(msg):
    line = f"[{datetime.now():%H:%M:%S}] {msg}"
    print(line, flush=True)
    with open(os.path.expanduser("~/grid_clasica.log"), "a") as f:
        f.write(line + "\n")


def run_one(job):
    lam, seed = job
    outdir = os.path.join(BASE, f"lam{lam}")
    mp = os.path.join(outdir, f"classical_lam{lam}_seed{seed}_metrics.json")
    if os.path.exists(mp):
        return f"SKIP {lam}/{seed}"
    os.makedirs(outdir, exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS=str(THREADS),
               MKL_NUM_THREADS=str(THREADS))
    cmd = [".venv/bin/python", "train.py", "--model", "classical",
           "--lam", str(lam), "--seed", str(seed),
           "--tag-suffix", f"_lam{lam}",
           "--outdir", outdir]
    log(f"run classical lam={lam} seed={seed}")
    try:
        r = subprocess.run(cmd, env=env, timeout=3600,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           text=True)
        if os.path.exists(mp):
            with open(mp) as f:
                m = json.load(f)
            log(f"listo lam={lam} seed={seed} l2={m['l2_rel']:.4e} "
                f"linf={m['l_inf']:.4e}")
            return f"OK {lam}/{seed}"
        log(f"FALLO rc={r.returncode} lam={lam} seed={seed}")
    except subprocess.TimeoutExpired:
        log(f"TIMEOUT lam={lam} seed={seed}")
    return f"FALLO {lam}/{seed}"


def main():
    jobs = [(lam, s) for lam in LAMS for s in SEEDS]
    log(f"grid_clasica INICIO: {len(jobs)} configs (lams={LAMS}, "
        f"{len(SEEDS)} semillas), {WORKERS} workers x {THREADS} hilos")
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        for _ in as_completed([ex.submit(run_one, j) for j in jobs]):
            pass
    log(f"grid_clasica FIN ({(time.time()-T0)/60:.1f} min)")


if __name__ == "__main__":
    main()
