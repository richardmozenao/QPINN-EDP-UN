"""Grid pareado clásica/FNN-TE para medir la dispersión entre semillas.

Cada trabajo entrena un modelo con la misma semilla, el mismo lambda y el
mismo número de qubits en otro directorio. Los artefactos no llevan lambda en
el nombre, así que se separan por carpeta (lam10, lam30) y por sufijo.

Reanudable: si el metrics.json del trabajo ya existe, se salta. El presupuesto
se mide en horas de pared y el timeout por trabajo evita dejar colgado un
entrenamiento que no avanza.

Uso:
    python scripts/grid_ruido.py --base outputs/ruido_lab --workers 4 --threads 4
    python scripts/grid_ruido.py --device cuda --lam30-seeds 0-19 --lam10-seeds 0-19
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


def enteros(texto: str) -> list[int]:
    """Acepta "0-19" o "0,1,2"."""
    if "-" in texto:
        a, b = texto.split("-", 1)
        return list(range(int(a), int(b) + 1))
    return [int(x) for x in texto.split(",") if x.strip()]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Grid pareado clásica/FNN-TE")
    p.add_argument("--base", default="outputs/ruido_lab")
    p.add_argument("--models", default="classical,fnn_te")
    p.add_argument("--lam30-seeds", default="0-19")
    p.add_argument("--lam10-seeds", default="0-19")
    p.add_argument("--n-qubits", type=int, default=6)
    p.add_argument("--layers", type=int, default=3)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--device", default="cpu")
    p.add_argument("--budget-h", type=float, default=8.0)
    p.add_argument("--job-timeout-h", type=float, default=3.5)
    p.add_argument("--log", default=None)
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    base = Path(args.base)
    if not base.is_absolute():
        base = REPO / base
    base.mkdir(parents=True, exist_ok=True)
    log_path = Path(args.log) if args.log else base / "grid.log"
    t0 = time.time()

    def log(msg: str) -> None:
        linea = f"[{datetime.now():%H:%M:%S}] {msg}"
        print(linea, flush=True)
        with open(log_path, "a") as fh:
            fh.write(linea + "\n")

    modelos = [m.strip() for m in args.models.split(",") if m.strip()]
    seeds30 = enteros(args.lam30_seeds)
    seeds10 = enteros(args.lam10_seeds)
    jobs = ([(30, s, "classical") for s in seeds30]
            + [(10, s, "classical") for s in seeds10]
            + [(30, s, "fnn_te") for s in seeds30]
            + [(10, s, "fnn_te") for s in seeds10])
    jobs = [j for j in jobs if j[2] in modelos]

    log(f"INICIO {len(jobs)} trabajos, n={args.n_qubits} L={args.layers}, "
        f"{args.workers} procesos x {args.threads} hilos, "
        f"presupuesto {args.budget_h:g} h")

    def run_one(job):
        lam, seed, model = job
        outdir = base / f"lam{lam}"
        met = outdir / f"{model}_lam{lam}_seed{seed}_metrics.json"
        if met.exists():
            return f"SKIP {model} lam={lam} seed={seed}"
        if time.time() - t0 > args.budget_h * 3600:
            return f"SKIP por presupuesto {model} lam={lam} seed={seed}"
        outdir.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ, OMP_NUM_THREADS=str(args.threads),
                   MKL_NUM_THREADS=str(args.threads))
        cmd = [sys.executable, "train.py", "--model", model,
               "--lam", str(lam), "--seed", str(seed),
               "--n-qubits", str(args.n_qubits), "--layers", str(args.layers),
               "--tag-suffix", f"_lam{lam}", "--device", args.device,
               "--outdir", str(outdir)]
        for intento in (1, 2):
            log(f"run {model} lam={lam} seed={seed} intento {intento}")
            try:
                r = subprocess.run(cmd, env=env, cwd=REPO, timeout=int(
                    args.job_timeout_h * 3600), stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT, text=True)
            except subprocess.TimeoutExpired:
                log(f"TIMEOUT {model} lam={lam} seed={seed}")
                continue
            if met.exists():
                m = json.loads(met.read_text())
                extra = "" if r.returncode == 0 else f" (código {r.returncode})"
                log(f"listo {model} lam={lam} seed={seed} "
                    f"L2={m['l2_rel']:.4e} t={m['total_time_s']:.0f}s{extra}")
                return f"OK {model} lam={lam} seed={seed}"
            log(f"FALLO {model} lam={lam} seed={seed} código {r.returncode}")
        return f"FALLO {model} lam={lam} seed={seed}"

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futuros = [ex.submit(run_one, j) for j in jobs]
        for f in as_completed(futuros):
            f.result()
    log(f"FIN ({((time.time() - t0) / 3600):.2f} h)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
