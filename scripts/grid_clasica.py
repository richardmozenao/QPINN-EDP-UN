"""Grid de la clásica: lambda x semilla, para igualar el presupuesto de búsqueda.

La clásica no tiene dimensión de qubits, así que sus ejes son lambda y semilla,
los mismos que comparte con la FNN-TE. Reanudable: salta los trabajos cuyo
metrics.json ya existe.

Uso:
    python scripts/grid_clasica.py --workers 2 --threads 3
    python scripts/grid_clasica.py --lams 10,30 --seeds 0-3 --device cpu
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def lista(texto: str) -> list[int]:
    if "-" in texto:
        a, b = texto.split("-", 1)
        return list(range(int(a), int(b) + 1))
    return [int(x) for x in texto.split(",") if x.strip()]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Grid de la PINN clásica")
    p.add_argument("--base", default="outputs/grid_clasica")
    p.add_argument("--lams", default="10,30,100,300")
    p.add_argument("--seeds", default="0,1,2,3,7,42,53,99,123")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--threads", type=int, default=3)
    p.add_argument("--device", default="cpu")
    p.add_argument("--log", default=None)
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    base = Path(args.base)
    if not base.is_absolute():
        base = REPO / base
    base.mkdir(parents=True, exist_ok=True)
    log_path = Path(args.log) if args.log else base / "grid.log"
    lams = lista(args.lams)
    seeds = lista(args.seeds)
    t0 = time.time()

    def log(msg: str) -> None:
        linea = f"[{datetime.now():%H:%M:%S}] {msg}"
        print(linea, flush=True)
        with open(log_path, "a") as fh:
            fh.write(linea + "\n")

    def run_one(job):
        lam, seed = job
        outdir = base / f"lam{lam}"
        met = outdir / f"classical_lam{lam}_seed{seed}_metrics.json"
        if met.exists():
            return f"SKIP {lam}/{seed}"
        outdir.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ, OMP_NUM_THREADS=str(args.threads),
                   MKL_NUM_THREADS=str(args.threads))
        cmd = [sys.executable, "train.py", "--model", "classical",
               "--lam", str(lam), "--seed", str(seed),
               "--tag-suffix", f"_lam{lam}", "--device", args.device,
               "--outdir", str(outdir)]
        log(f"run classical lam={lam} seed={seed}")
        try:
            r = subprocess.run(cmd, env=env, cwd=REPO, timeout=3600,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               text=True)
        except subprocess.TimeoutExpired:
            log(f"TIMEOUT lam={lam} seed={seed}")
            return f"FALLO {lam}/{seed}"
        if met.exists():
            m = json.loads(met.read_text())
            log(f"listo lam={lam} seed={seed} L2={m['l2_rel']:.4e}")
            return f"OK {lam}/{seed}"
        log(f"FALLO lam={lam} seed={seed} código {r.returncode}")
        return f"FALLO {lam}/{seed}"

    jobs = [(lam, s) for lam in lams for s in seeds]
    log(f"INICIO {len(jobs)} configuraciones, {args.workers} procesos x "
        f"{args.threads} hilos")
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futuros = [ex.submit(run_one, j) for j in jobs]
        for f in as_completed(futuros):
            f.result()
    log(f"FIN ({((time.time() - t0) / 60):.1f} min)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
