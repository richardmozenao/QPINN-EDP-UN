"""Barrido de qubits: efecto de n en el error de las QPINNs (rubrica §4).

Ejecuta train.py para cada combinación (n_qubits × modelo) con los artefactos
sufijados por n, de forma **reanudable**:

* Si el JSON de métricas de una combinación ya existe, se salta: si la
  ejecución se corta (ssh caído, reboot, Ctrl-C), relanzar este mismo script
  continúa donde quedó, sin perder lo ya entrenado. Si una corrida muere a
  media (sin JSON), solo se rehace esa combinación.
* Tras completar cada valor de n: aviso en pantalla (banner + campana),
  mejor esfuerzo con notify-send, registro en <outdir>/estado.txt y guardado
  del resumen <outdir>/barrido_resumen.csv.
* Al final, el resumen incluye también las corridas oficiales previas que
  apliquen (n=4 de outputs/heat/ o outputs/aporte/ y la línea de referencia
  classical), marcadas como "oficial_previo".

Salidas por corrida (nombres inequívocos: modelo + qubits + semilla):
  <outdir>/fnn_te_n6_seed42_metrics.json | _loss.csv | _loss.png | _ckpt.pt
  <outdir>/comparison_n6.csv             (fnn_te vs qnn_te en ese n)
  <outdir>/barrido_log.txt, estado.txt, barrido_resumen.csv

Uso (la semilla, capas y epochs son los del benchmark: 42, 3, 150):
  python barrido_aporte.py --problem heat --qubits 2,3,5,6 --device cuda
  python barrido_aporte.py --epochs 5 --outdir /tmp/barrido_smoke   # humo
"""
import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent
FIELDS = ["problem", "n_qubits", "n_layers", "model", "seed", "epochs",
          "n_params", "final_loss", "l2_rel", "l_inf", "s_per_iter",
          "total_time_s", "device", "fuente"]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Barrido de qubits (n × modelo)")
    p.add_argument("--problem", default="heat",
                   choices=["heat", "ou", "fisher"])
    p.add_argument("--qubits", default="2,3,5,6",
                   help="valores de n separados por coma")
    p.add_argument("--models", default="fnn_te,qnn_te",
                   help="modelos cuánticos separados por coma")
    p.add_argument("--layers", type=int, default=3)
    p.add_argument("--epochs", type=int, default=150)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--pde-chunks", type=int, default=1,
                   help="se pasa a train.py (≥8 para qnn n≥7 / fnn n≥8 en "
                        "GPU de 8 GB; ver --pde-chunks de train.py)")
    p.add_argument("--lam", type=float, default=None,
                   help="λ_BC=λ_IC; se pasa a train.py (vacío = 100)")
    p.add_argument("--device", default="cuda", help="cuda en omarchy, cpu en local")
    p.add_argument("--outdir", default="outputs/barrido")
    p.add_argument("--force", action="store_true",
                   help="reentrena aunque el JSON de la corrida ya exista")
    return p.parse_args(argv)


def log(msg, logfile):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with logfile.open("a") as f:
        f.write(line + "\n")


def notify(title, body):
    """Aviso de escritorio: mejor esfuerzo (en tmux vía ssh suele fallar el
    DBUS; el banner + estado.txt son el aviso garantizado)."""
    print("\a", end="", flush=True)  # campana: tmux la marca en la ventana
    if shutil.which("notify-send"):
        try:
            subprocess.run(["notify-send", title, body],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                           timeout=10)
        except Exception:
            pass


def fila(m, fuente):
    return {k: m.get(k, "") for k in FIELDS} | {
        "n_qubits": m.get("n_qubits") or "",
        "problem": m.get("problem", ""),
        "fuente": fuente,
    }


def write_resumen(outdir, problem, seed, qubits, logfile):
    """CSV consolidado: corridas del barrido + oficiales previos aplicables
    (n fuera del barrido, p. ej. n=4, y classical como referencia)."""
    rows = []
    for p in sorted(outdir.glob("*_n*_seed*_metrics.json")):
        m = json.loads(p.read_text())
        if m.get("problem") == problem and m.get("seed") == seed:
            rows.append(fila(m, "barrido"))
    oficial_dir = (REPO / "outputs" / "heat" if problem == "heat"
                   else REPO / "outputs" / "aporte")
    prefijo = "" if problem == "heat" else f"{problem}_"
    for model in ("classical", "fnn_te", "qnn_te"):
        p = oficial_dir / f"{prefijo}{model}_seed{seed}_metrics.json"
        if not p.exists():
            continue
        m = json.loads(p.read_text())
        nq = m.get("n_qubits")
        if model != "classical" and nq in qubits:
            continue  # ya cubierto por el barrido (mismo n)
        rows.append(fila(m, "oficial_previo"))
    for r in rows:  # los JSON oficiales previos a --problem no lo traen
        if not r["problem"]:
            r["problem"] = problem
    # orden: classical de referencia primero, luego por n, luego por modelo
    rows.sort(key=lambda r: (r["model"] != "classical",
                             r["n_qubits"] if r["n_qubits"] != "" else -1,
                             r["model"]))
    csv_path = outdir / "barrido_resumen.csv"
    with csv_path.open("w", newline="") as f:
        f.write(",".join(FIELDS) + "\n")
        for r in rows:
            f.write(",".join(str(r[k]) for k in FIELDS) + "\n")
    log(f"resumen guardado: {csv_path.name} ({len(rows)} filas)", logfile)
    print("| " + " | ".join(FIELDS) + " |")
    print("|" + "|".join("---" for _ in FIELDS) + "|")
    for r in rows:
        print("| " + " | ".join(str(r[k]) for k in FIELDS) + " |")
    return csv_path


def main(argv=None):
    args = parse_args(argv)
    qubits = [int(x) for x in args.qubits.split(",") if x.strip()]
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    outdir = REPO / args.outdir
    outdir.mkdir(parents=True, exist_ok=True)
    logfile = outdir / "barrido_log.txt"
    estado = outdir / "estado.txt"

    log("=" * 60, logfile)
    log(f"BARRIDO problema={args.problem} qubits={qubits} models={models} "
        f"layers={args.layers} epochs={args.epochs} seed={args.seed} "
        f"device={args.device} outdir={args.outdir}", logfile)
    log("reanudable: se saltan las corridas cuyo JSON ya existe", logfile)
    log("=" * 60, logfile)

    fallidas = []
    for n in qubits:
        for model in models:
            json_path = outdir / f"{model}_n{n}_seed{args.seed}_metrics.json"
            if json_path.exists() and not args.force:
                log(f"n={n} {model}: ya existe ({json_path.name}) → salto",
                    logfile)
                continue
            cmd = [sys.executable, str(REPO / "train.py"),
                   "--problem", args.problem, "--model", model,
                   "--n-qubits", str(n), "--layers", str(args.layers),
                   "--epochs", str(args.epochs), "--seed", str(args.seed),
                   "--device", args.device, "--outdir", str(outdir),
                   "--pde-chunks", str(args.pde_chunks),
                   "--tag-suffix", f"_n{n}"]
            if args.lam is not None:
                cmd += ["--lam", str(args.lam)]
            log(f"n={n} {model}: entrenando {args.epochs} iters en "
                f"{args.device}...", logfile)
            t0 = time.time()
            rc = subprocess.run(cmd, cwd=REPO).returncode
            if rc != 0 or not json_path.exists():
                fallidas.append((n, model))
                log(f"n={n} {model}: FALLÓ (rc={rc}, JSON "
                    f"{'ok' if json_path.exists() else 'ausente'}); "
                    f"se continúa con el resto", logfile)
                continue
            m = json.loads(json_path.read_text())
            log(f"n={n} {model}: listo — loss {m['final_loss']:.4e} | "
                f"L2 {m['l2_rel']:.4e} | L∞ {m['l_inf']:.4e} | "
                f"{m['s_per_iter']:.3f} s/iter | {time.time() - t0:.0f} s "
                f"de reloj", logfile)

        # --- fin de todos los modelos de este n: avisar y guardar ---
        hechos = [mm for mm in models
                  if (outdir / f"{mm}_n{n}_seed{args.seed}_metrics.json").exists()]
        if len(hechos) == len(models):
            with estado.open("a") as f:
                f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} "
                        f"n={n} COMPLETO ({', '.join(hechos)})\n")
            log(f"### AVISO: n={n} COMPLETO ({', '.join(hechos)}) — "
                f"resumen guardado", logfile)
            notify(f"Barrido {args.problem}: n={n}",
                   f"completado ({', '.join(hechos)})")
            write_resumen(outdir, args.problem, args.seed, qubits, logfile)
        else:
            faltan = [mm for mm in models if mm not in hechos]
            log(f"### n={n} incompleto (falta: {', '.join(faltan)}) — "
                f"re-lanzar este script lo reanuda", logfile)

    # --- cierre ---
    pendientes = [(n, mm) for n in qubits for mm in models
                  if not (outdir / f"{mm}_n{n}_seed{args.seed}_metrics.json").exists()]
    log("=" * 60, logfile)
    if pendientes:
        log(f"BARRIDO INCOMPLETO — pendientes: {pendientes}; "
            f"relanzar para reanudar", logfile)
    else:
        log("BARRIDO TERMINADO — todas las combinaciones tienen JSON",
            logfile)
    write_resumen(outdir, args.problem, args.seed, qubits, logfile)
    return 1 if (pendientes or fallidas) else 0


if __name__ == "__main__":
    sys.exit(main())
