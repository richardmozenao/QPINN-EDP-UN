"""Completa 20 semillas por lambda (30 y 10) para el contraste pareado.

Reanudable: cada trabajo termina en su *_metrics.json y, si ya existe, se
salta. Pensado para correr dentro de tmux en omarchy; un corte de SSH no lo
detiene. El lock evita lanzar dos copias a la vez.

Uso:
    python scripts/correr_pares_20.py --dry-run
    python scripts/correr_pares_20.py --device cuda
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import statistics
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
BASE = REPO / "outputs" / "ruido_lab"
LAMS = (30, 10)
SEEDS = tuple(range(20))
MODELS = ("classical", "fnn_te")
ESTIMACION = {"classical": 90.0, "fnn_te": 1500.0}


def ruta_metrics(lam: int, modelo: str, seed: int) -> Path:
    return (BASE / f"lam{lam}" /
            f"{modelo}_lam{lam}_seed{seed}_metrics.json")


def trabajos() -> list[tuple[int, str, int]]:
    """Primero lambda=30 (se completa antes) y, dentro, la FNN primero."""
    pendientes = []
    for lam in LAMS:
        for modelo in MODELS:
            for seed in SEEDS:
                if not ruta_metrics(lam, modelo, seed).exists():
                    pendientes.append((lam, modelo, seed))
    return pendientes


def ahora() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def main() -> int:
    ap = argparse.ArgumentParser(description="Pares pareados hasta 20 semillas")
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    BASE.mkdir(parents=True, exist_ok=True)
    log_path = BASE / "pares20.log"
    estado_path = BASE / "pares20_estado.txt"
    lock_path = BASE / "pares20.lock"

    lock = open(lock_path, "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("ya hay otra instancia corriendo; no se lanza nada")
        return 0

    pendientes = trabajos()
    if args.dry_run:
        print(f"{len(pendientes)} trabajos pendientes")
        for lam, modelo, seed in pendientes:
            print(f"  lam={lam:<2d} {modelo:9s} seed={seed:2d}")
        return 0

    def log(msg: str) -> None:
        linea = f"[{ahora()}] {msg}"
        print(linea, flush=True)
        with open(log_path, "a") as fh:
            fh.write(linea + "\n")

    duraciones: dict[str, list[float]] = {m: [] for m in MODELS}
    t0 = time.time()
    log(f"INICIO {len(pendientes)} trabajos · device={args.device} · "
        f"epochs={args.epochs}")

    for i, (lam, modelo, seed) in enumerate(pendientes, start=1):
        outdir = BASE / f"lam{lam}"
        outdir.mkdir(parents=True, exist_ok=True)
        log_dir = BASE / "logs"
        log_dir.mkdir(exist_ok=True)
        job_log = log_dir / f"{modelo}_lam{lam}_seed{seed}.log"
        cmd = [
            sys.executable, str(REPO / "train.py"),
            "--problem", "heat", "--model", modelo,
            "--n-qubits", "6", "--layers", "3",
            "--epochs", str(args.epochs), "--seed", str(seed),
            "--lam", str(lam), "--device", args.device,
            "--tag-suffix", f"_lam{lam}", "--outdir", str(outdir),
        ]
        env = os.environ.copy()
        env.update(OMP_NUM_THREADS="2", MKL_NUM_THREADS="2",
                   OPENBLAS_NUM_THREADS="2", NUMEXPR_NUM_THREADS="2")

        exito = False
        for intento in (1, 2):
            log(f"[{i}/{len(pendientes)}] {modelo} lam={lam} seed={seed} "
                f"intento {intento}")
            inicio = time.time()
            with open(job_log, "a") as fh:
                fh.write(f"\n===== {ahora()} intento {intento} =====\n")
                fh.flush()
                r = subprocess.run(cmd, cwd=REPO, env=env, stdout=fh,
                                   stderr=subprocess.STDOUT, timeout=3 * 3600)
            dur = time.time() - inicio
            exito = r.returncode == 0 and ruta_metrics(lam, modelo, seed).exists()
            if exito:
                duraciones[modelo].append(dur)
                log(f"    OK en {dur/60:.1f} min")
                break
            log(f"    fallo rc={r.returncode} tras {dur/60:.1f} min; "
                f"ver {job_log}")
            time.sleep(30)

        if not exito:
            log(f"    se deja pendiente {modelo} lam={lam} seed={seed}")

        restantes = pendientes[i:]
        est = 0.0
        for _, m, _ in restantes:
            xs = duraciones.get(m) or [ESTIMACION[m]]
            est += statistics.median(xs)
        eta = datetime.now() + timedelta(seconds=est)
        estado_path.write_text(
            f"actualizado {ahora()}\n"
            f"hechos {i}/{len(pendientes)} · fallidos "
            f"{sum(1 for j in pendientes[:i] if not ruta_metrics(*j).exists())}\n"
            f"restante estimado {est/3600:.2f} h · ETA {eta:%Y-%m-%d %H:%M}\n"
            f"ultimo: {modelo} lam={lam} seed={seed} "
            f"{'OK' if exito else 'FALLO'}\n")

    log(f"FIN en {(time.time()-t0)/3600:.2f} h")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
