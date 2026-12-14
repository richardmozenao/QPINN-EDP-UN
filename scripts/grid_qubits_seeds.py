"""Grid (n de qubits) x (semilla) para la FNN-TE, pensado para correr horas.

Complementa `scripts/barrido_aporte.py` (que barre n a una sola semilla) y
`scripts/grid_ruido.py` (que barre semillas a un solo n). Aqui se barren las dos
dimensiones a la vez para poder separar el efecto de n del efecto de la
realizacion aleatoria.

Diseno:

* Reanudable: cada trabajo escribe su `*_metrics.json` al terminar; si el JSON
  ya existe se salta. Nada se borra nunca. Relanzar el mismo comando continua
  donde quedo (reboot, corte de ssh, Ctrl-C, OOM puntual).
* Presupuesto duro: `--budget-h` anclado a un fichero de deadline, de modo que
  un reinicio NO reinicia el reloj. Un trabajo solo arranca si su duracion
  estimada (con margen) cabe antes del deadline, y su timeout nunca pasa del
  deadline. Al terminar el presupuesto no se lanza nada mas.
* Orden por bloques de semilla (y dentro del bloque, lo caro primero), para que
  si el presupuesto corta, lo que falte sea un bloque incompleto al final y no
  huecos repartidos. Un diseno balanceado vale mas que muchas corridas sueltas.
* Un proceso por trabajo, con OMP/MKL fijados (mismo reparto de hilos en todas
  las corridas = mismo orden de reduccion en coma flotante).
* Log por trabajo y `estado.txt` con una foto del avance; `grid.log` append-only.

Uso tipico (dentro de tmux en lab):

    python scripts/grid_qubits_seeds.py --qubits 2-7 --seeds 0-5,42 \
        --workers 8 --threads 3 --budget-h 9.5 \
        --outdir outputs/barrido_qubits_seeds

Prueba en seco (no entrena, imprime el plan):

    python scripts/grid_qubits_seeds.py --qubits 2-7 --seeds 0-2 --dry-run
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
FIELDS = ["model", "problem", "n_qubits", "n_layers", "lam", "seed",
          "n_params", "n_collocation_total", "epochs", "final_loss",
          "l2_rel", "l_inf", "total_time_s", "device", "fuente"]


def enteros(texto: str) -> list[int]:
    """Acepta "2-7" o "0,1,2". Respeta el orden dado (el primer bloque es el
    que siempre corre si el presupuesto corta)."""
    out: list[int] = []
    for trozo in texto.split(","):
        trozo = trozo.strip()
        if not trozo:
            continue
        if "-" in trozo:
            a, b = trozo.split("-", 1)
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(trozo))
    return list(dict.fromkeys(out))


def pares(texto: str) -> dict[int, float]:
    """Acepta "2:0.4,6:0.9" -> {2: 0.4, 6: 0.9} (horas por n)."""
    out: dict[int, float] = {}
    for trozo in texto.split(","):
        trozo = trozo.strip()
        if not trozo:
            continue
        n, h = trozo.split(":")
        out[int(n)] = float(h)
    return out


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Grid n x semilla (FNN-TE)")
    p.add_argument("--qubits", default="2-7", help="p. ej. 2-7 o 2,5,6")
    p.add_argument("--seeds", default="0-5",
                   help="p. ej. 0-5 o 0,1,2,42 (la semilla 42 replica el barrido)")
    p.add_argument("--model", default="fnn_te",
                   choices=["fnn_te", "qnn_te", "classical"])
    p.add_argument("--problem", default="heat", choices=["heat", "ou", "fisher"])
    p.add_argument("--lam", type=float, default=10.0)
    p.add_argument("--layers", type=int, default=3)
    p.add_argument("--epochs", type=int, default=150)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--threads", type=int, default=3,
                   help="hilos OMP/MKL por trabajo (workers*threads <= nucleos)")
    p.add_argument("--device", default="cpu")
    p.add_argument("--python", default=None,
                   help="interprete para los trabajos (por defecto, el que "
                        "ejecuta este script); util para un venv con CUDA")
    p.add_argument("--outdir", default="outputs/barrido_qubits_seeds")
    p.add_argument("--budget-h", type=float, default=9.5)
    p.add_argument("--deadline-file", default=None,
                   help="fichero con el epoch del deadline; si existe, manda "
                        "sobre --budget-h (asi un reinicio no reinicia el reloj)")
    p.add_argument("--est", default=None,
                   help="horas estimadas por n, p. ej. '2:0.40,3:0.50,4:0.60,"
                        "5:0.75,6:0.90,7:1.10'; por defecto usa --est-default")
    p.add_argument("--est-default", type=float, default=1.0,
                   help="estimacion para los n que falten en --est")
    p.add_argument("--margin", type=float, default=1.35,
                   help="factor de seguridad: solo arranca si est*1.35 cabe")
    p.add_argument("--timeout-factor", type=float, default=2.0,
                   help="mata un trabajo si tarda est*factor (acotado al deadline)")
    p.add_argument("--chunks", default=None,
                   help="pde-chunks por n, p. ej. '6:4,7:8'; vacio = 1")
    p.add_argument("--retries", type=int, default=1,
                   help="reintentos por trabajo tras fallo o timeout")
    p.add_argument("--heavy-n", type=int, default=6,
                   help="desde este n un trabajo cuenta como 'pesado' (memoria)")
    p.add_argument("--max-heavy", type=int, default=4,
                   help="pesados concurrentes como maximo (guarda de RAM)")
    p.add_argument("--rss", default="2:0.7,3:0.8,4:1.2,5:2.0,6:4.0,7:9.0",
                   help="GB de RAM estimados por trabajo, por n")
    p.add_argument("--rss-default", type=float, default=2.0)
    p.add_argument("--mem-reserve", type=float, default=7.0,
                   help="GB de MemAvailable que deben QUEDAR libres tras "
                        "arrancar un trabajo (guarda global: ve lo que usan "
                        "los demas pools, no solo el propio)")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--log", default=None)
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    base = Path(args.outdir)
    if not base.is_absolute():
        base = REPO / base
    base.mkdir(parents=True, exist_ok=True)
    logs = base / "logs"
    logs.mkdir(exist_ok=True)
    log_path = Path(args.log) if args.log else base / "grid.log"
    estado_path = base / "estado.txt"

    # --- deadline anclado en fichero (sobrevive a reinicios) ----------------
    deadline_file = (Path(args.deadline_file) if args.deadline_file
                     else base / "deadline.epoch")
    ahora = time.time()
    if deadline_file.exists():
        deadline = float(deadline_file.read_text().strip())
    else:
        deadline = ahora + args.budget_h * 3600.0
        deadline_file.write_text(f"{deadline:.0f}\n")
    # Si el deadline ya paso no hacemos nada (relanzar no lo mueve).
    presupuesto_s = deadline - ahora

    est = pares(args.est) if args.est else {}
    def est_h(n: int) -> float:
        return est.get(n, args.est_default)

    chunks = pares(args.chunks) if args.chunks else {}
    def chunks_n(n: int) -> int:
        return int(chunks.get(n, 1))

    qubits = enteros(args.qubits)
    seeds = enteros(args.seeds)
    # bloque de semilla primero; dentro, lo mas caro primero -> los bloques
    # terminan casi juntos y, si el presupuesto corta, corta por bloques.
    jobs = [(n, s) for s in seeds for n in sorted(qubits, key=lambda k: -est_h(k))]

    lock = threading.Lock()
    # Cola compartida con "salto de cola": si el siguiente trabajo es pesado y
    # no hay hueco de RAM, el worker toma el primer trabajo ligero que sí quepa
    # en vez de quedarse esperando (antes 4 de 8 workers se quedaban ociosos
    # mientras la cola solo ofrecía n=7 y n=6).
    pend = deque(jobs)
    disp = threading.Condition()
    heavy_run = 0
    rss_est = pares(args.rss)

    def mem_disponible() -> float:
        try:
            with open("/proc/meminfo") as fh:
                for linea in fh:
                    if linea.startswith("MemAvailable:"):
                        return int(linea.split()[1]) / 1024 / 1024
        except OSError:
            pass
        return 1e9  # si no se puede leer, no se bloquea

    def swap_usado() -> tuple[float, float]:
        tot = lib = 0.0
        try:
            with open("/proc/meminfo") as fh:
                for linea in fh:
                    if linea.startswith("SwapTotal:"):
                        tot = int(linea.split()[1]) / 1024 / 1024
                    elif linea.startswith("SwapFree:"):
                        lib = int(linea.split()[1]) / 1024 / 1024
        except OSError:
            pass
        return tot - lib, tot

    def mem_ok(n: int) -> bool:
        return mem_disponible() - rss_est.get(n, args.rss_default) >= args.mem_reserve
    hechos: dict[tuple[int, int], str] = {}
    arrancados = 0
    total = len(jobs)
    t0 = ahora

    def log(msg: str) -> None:
        linea = f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}"
        print(linea, flush=True)
        with lock, open(log_path, "a") as fh:
            fh.write(linea + "\n")

    def snapshot(extra: str = "") -> None:
        with lock:
            ok = sum(1 for v in hechos.values() if v == "OK")
            otros = {k: v for k, v in hechos.items() if v != "OK"}
            restante = (deadline - time.time()) / 3600
            filas = [
                f"actualizado {datetime.now():%Y-%m-%d %H:%M:%S}",
                f"trabajos {total}  hechos {ok}  fallidos {len(otros)}  "
                f"en curso {arrancados - len(hechos)}",
                f"presupuesto restante {restante:.2f} h  (deadline "
                f"{datetime.fromtimestamp(deadline):%Y-%m-%d %H:%M})",
            ]
            if extra:
                filas.append(extra)
            estado_path.write_text("\n".join(filas) + "\n")

    def ruta_job(n: int, s: int) -> tuple[Path, Path]:
        tag = f"{args.model}_n{n}_seed{s}"
        return (base / f"{tag}_metrics.json", logs / f"n{n}_seed{s}.log")

    def latido() -> None:
        """Reescribe estado.txt cada 120 s: sin esto, con trabajos de 3 h el
        fichero parece congelado y no se sabe si el grid sigue vivo."""
        while not parar.is_set():
            try:
                mem = {}
                for linea in Path("/proc/meminfo").read_text().splitlines():
                    k, v = linea.split(":", 1)
                    mem[k] = int(v.split()[0]) / 1024 / 1024  # GB
                vivo = 0
                for p in Path("/proc").iterdir():
                    if not p.name.isdigit():
                        continue
                    try:
                        cmd = (p / "cmdline").read_bytes().decode(
                            errors="ignore")
                    except OSError:
                        continue
                    if "train.py" in cmd:
                        vivo += 1
                snapshot(f"mem: total {mem.get('MemTotal', 0):.0f} GB · "
                         f"disponible {mem.get('MemAvailable', 0):.0f} GB · "
                         f"train.py vivos {vivo}")
            except Exception:
                pass
            parar.wait(120)

    parar = threading.Event()
    hilo = threading.Thread(target=latido, daemon=True)
    hilo.start()

    pendientes = [j for j in jobs if not ruta_job(*j)[0].exists()]
    ya = total - len(pendientes)
    log(f"INICIO modelo={args.model} problema={args.problem} qubits={qubits} "
        f"seeds={seeds} lam={args.lam:g} L={args.layers} epochs={args.epochs}")
    log(f"{total} trabajos ({ya} ya estaban hechos) · {args.workers} workers x "
        f"{args.threads} hilos · presupuesto {presupuesto_s/3600:.2f} h "
        f"(hasta {datetime.fromtimestamp(deadline):%Y-%m-%d %H:%M})")
    log("estimacion por n (h): "
        + " ".join(f"n{k}={est_h(k):.2f}" for k in qubits))
    log("pde-chunks por n: "
        + " ".join(f"n{k}={chunks_n(k)}" for k in qubits))
    log("RAM estimada por n (GB): "
        + " ".join(f"n{k}={rss_est.get(k, args.rss_default):.1f}"
                   for k in qubits)
        + f" · reserva {args.mem_reserve:.1f} GB")

    if args.dry_run:
        t = ahora
        for i, (n, s) in enumerate(jobs):
            cors = est_h(n)
            print(f"  {i+1:3d}. n={n} seed={s}  est {cors:.2f} h  "
                  f"{'[ya hecho]' if ruta_job(n, s)[0].exists() else ''}")
        makespan = (sum(est_h(n) for n in qubits) / max(args.workers, 1)
                    * len(seeds))
        print(f"\nmakespan optimista: {makespan:.2f} h con "
              f"{args.workers} workers")
        return 0

    if presupuesto_s <= 0:
        log("presupuesto agotado al arrancar: no se lanza nada")
        snapshot("fin: presupuesto agotado")
        return 0

    def run_one(job) -> str:
        nonlocal arrancados
        n, s = job
        met, job_log = ruta_job(n, s)
        if met.exists():
            return "SKIP ya estaba"
        cors = est_h(n)
        restante = deadline - time.time()
        if restante <= 0:
            return "SKIP sin presupuesto"
        if cors * args.margin > restante / 3600:
            log(f"SKIP presupuesto n={n} seed={s}: necesita ~{cors:.2f} h y "
                f"quedan {restante/3600:.2f} h")
            return "SKIP presupuesto"
        with lock:
            arrancados += 1
        timeout_s = min(cors * args.timeout_factor * 3600, restante)
        env = dict(os.environ, OMP_NUM_THREADS=str(args.threads),
                   MKL_NUM_THREADS=str(args.threads),
                   OPENBLAS_NUM_THREADS=str(args.threads),
                   NUMEXPR_NUM_THREADS=str(args.threads))
        # -u: stdout sin buffer, para que el log del trabajo muestre "iter i/150"
        # y se pueda distinguir un trabajo lento de uno colgado.
        cmd = [args.python or sys.executable, "-u", "train.py", "--model", args.model,
               "--problem", args.problem, "--lam", f"{args.lam:g}",
               "--seed", str(s), "--n-qubits", str(n),
               "--layers", str(args.layers), "--epochs", str(args.epochs),
               "--pde-chunks", str(chunks_n(n)), "--device", args.device,
               "--tag-suffix", f"_n{n}", "--no-table",
               "--outdir", str(base)]
        for intento in range(1, args.retries + 2):
            if time.time() >= deadline or restante <= 0:
                return "SKIP sin presupuesto"
            log(f"run n={n} seed={s} (intento {intento}) "
                f"timeout {timeout_s/3600:.2f} h")
            try:
                with open(job_log, "a") as fh:
                    fh.write(f"=== intento {intento} {datetime.now():%F %T}\n")
                    fh.write(" ".join(cmd) + "\n")
                    fh.flush()
                    r = subprocess.run(cmd, env=env, cwd=REPO,
                                       timeout=int(timeout_s), stdout=fh,
                                       stderr=subprocess.STDOUT, text=True)
            except subprocess.TimeoutExpired:
                log(f"TIMEOUT n={n} seed={s} ({timeout_s/3600:.2f} h)")
                timeout_s = min(timeout_s, max(deadline - time.time(), 0))
                continue
            if met.exists():
                try:
                    m = json.loads(met.read_text())
                    detalle = (f"L2={m['l2_rel']:.4e} Linf={m['l_inf']:.3e} "
                               f"t={m['total_time_s']:.0f}s "
                               f"Lpde={m['final_loss_parts']['pde']:.3e}")
                except Exception:
                    detalle = "(JSON sin desglose)"
                extra = "" if r.returncode == 0 else f" (codigo {r.returncode})"
                log(f"listo n={n} seed={s} {detalle}{extra}")
                return "OK"
            log(f"FALLO n={n} seed={s} codigo {r.returncode} "
                f"(ver {job_log.name})")
        return "FALLO"

    ultimo_aviso = [0.0]

    def tomar():
        nonlocal heavy_run
        with disp:
            while True:
                if not pend:
                    return None
                if time.time() >= deadline:
                    log("deadline alcanzado: se descartan los trabajos que "
                        "quedan en cola")
                    pend.clear()
                    return None
                idx = next((i for i, j in enumerate(pend)
                            if (j[0] < args.heavy_n
                                or heavy_run < args.max_heavy)
                            and mem_ok(j[0])), None)
                if idx is not None:
                    j = pend[idx]
                    del pend[idx]
                    if j[0] >= args.heavy_n:
                        heavy_run += 1
                    return j
                # nada ejecutable ahora: o son todos pesados y no hay hueco,
                # o no hay RAM. Se reintenta cada 5 s sin forzar nada.
                ahora = time.time()
                if ahora - ultimo_aviso[0] > 60:
                    ultimo_aviso[0] = ahora
                    sw, swt = swap_usado()
                    log(f"en espera: MemAvailable {mem_disponible():.1f} GB "
                        f"(reserva {args.mem_reserve:.1f}), swap {sw:.2f}/"
                        f"{swt:.1f} GB, pesados {heavy_run}/{args.max_heavy}, "
                        f"cola {len(pend)}")
                disp.wait(5)

    def soltar_pesado():
        nonlocal heavy_run
        with disp:
            heavy_run = max(0, heavy_run - 1)
            disp.notify_all()

    def worker():
        while True:
            j = tomar()
            if j is None:
                return
            n, semilla = j
            try:
                estado = run_one(j)
            except Exception as exc:  # nunca mata el grid por un trabajo
                estado = f"EXC {exc!r}"
                log(f"EXCEPCION en n={n} seed={semilla}: {exc!r}")
            finally:
                if n >= args.heavy_n:
                    soltar_pesado()
            with lock:
                hechos[j] = estado
            snapshot(f"ultimo: n={n} seed={semilla} -> {estado}")

    hilos = [threading.Thread(target=worker, daemon=True)
             for _ in range(max(1, args.workers))]
    for h in hilos:
        h.start()
    snapshot()
    for h in hilos:
        h.join()

    ok = sum(1 for v in hechos.values() if v == "OK")
    fails = [k for k, v in hechos.items() if v not in ("OK", "SKIP ya estaba",
                                                      "SKIP presupuesto",
                                                      "SKIP sin presupuesto")]
    log(f"FIN en {(time.time()-t0)/3600:.2f} h · {ok} completados · "
        f"{len(fails)} fallidos · {len(hechos)-ok-len(fails)} saltados")
    escribir_resumen(base, args)
    snapshot("fin")
    # codigo != 0 solo si hay fallos reales -> el supervisor reintenta
    return 1 if fails else 0


def escribir_resumen(base: Path, args) -> None:
    """CSV consolidado de lo que hay en el directorio (no borra nada)."""
    filas = []
    for f in sorted(base.glob("*_metrics.json")):
        try:
            d = json.loads(f.read_text())
        except Exception:
            continue
        fila = {k: d.get(k, "") for k in FIELDS}
        fila["fuente"] = str(f.relative_to(REPO)) if f.is_relative_to(REPO) else str(f)
        filas.append(fila)
    if not filas:
        return
    csv_path = base / "resumen.csv"
    with csv_path.open("w", newline="") as fh:
        fh.write(",".join(FIELDS) + "\n")
        for fila in filas:
            fh.write(",".join(str(fila[k]) for k in FIELDS) + "\n")
    print(f"resumen: {csv_path} ({len(filas)} corridas)")


if __name__ == "__main__":
    raise SystemExit(main())
