"""Entrenamiento 1D contra la referencia (fases 1-4: clásica, FNN-TE, QNN-TE;
fase 5: problemas del aporte con --problem).

Uso: python train.py --dim 1 --model classical --epochs 150
     python train.py --model fnn_te --n-qubits 4 --layers 3 --epochs 150
     python train.py --model qnn_te --n-qubits 4 --layers 3 --epochs 150
     python train.py --problem ou --model classical --outdir outputs/aporte
Salidas en outputs/heat/: curva de loss, métricas (L2_rel, L_inf) y tiempo.
Con --model fnn_te / qnn_te además se escribe la tabla comparativa
outputs/heat/comparison.csv con los 3 modelos (lee los JSON existentes).

--problem heat (por defecto) no cambia nada respecto de las fases 1-4: la
misma referencia RK45, los mismos samplers de edp/heat_edp.py y el mismo tag de
artefactos. ou/fisher usan edp/aporte_edp.py + edp/aporte_reference.py.
"""
import argparse
import json
import random
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # sin display: los artefactos van a outputs/heat/
import matplotlib.pyplot as plt
import numpy as np
import torch

# float64 obligatorio: L-BFGS con strong_wolfe y las segundas derivadas de
# u_xx no se estabilizan en float32 (AGENTS.md §3).
torch.set_default_dtype(torch.float64)

from ClassicalPinn import ClassicalPINN
from FNN_TE_QPINN import FNN_TE_QPINN
from QNN_TE_QPINN import QNN_TE_QPINN
from edp.heat_edp import (LAMBDA_BC_IC, sample_boundary, sample_initial,
                          sample_interior, total_loss, total_loss_chunked)
from edp.heat_reference import ALPHA_1D, solve_heat_1d_rk45
import edp.aporte_edp as pa
import edp.aporte_reference as refa

MODEL_NAMES = {"classical": "ClassicalPINN", "fnn_te": "FNN-TE-QPINN",
               "qnn_te": "QNN-TE-QPINN"}
PROBLEM_NAMES = {"heat": "1D", "ou": "Fokker-Planck/OU 1D",
                 "fisher": "Fisher-KPP 1D"}
QUANTUM_MODELS = ("fnn_te", "qnn_te")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="PINN 1D (clásica / FNN-TE / QNN-TE)")
    p.add_argument("--problem", default="heat",
                   choices=["heat", "ou", "fisher"],
                   help="heat (fases 1-4), ou o fisher (aporte, fase 5)")
    p.add_argument("--dim", type=int, default=1, choices=[1],
                   help="solo 1D en la fase 1+2 (2D es fase opcional)")
    p.add_argument("--model", default="classical",
                   choices=["classical", "fnn_te", "qnn_te"],
                   help="classical (fase 1+2), fnn_te (fase 3) o qnn_te (fase 4)")
    p.add_argument("--n-qubits", type=int, default=4,
                   help="qubits de U_var y del embedding (fnn_te/qnn_te; AGENTS.md §7)")
    p.add_argument("--layers", type=int, default=3,
                   help="capas L de U_var y del embedding (fnn_te/qnn_te; AGENTS.md §7)")
    p.add_argument("--epochs", type=int, default=150,
                   help="iteraciones L-BFGS (presupuesto del paper)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--lr", type=float, default=1.0)
    p.add_argument("--lam", type=float, default=LAMBDA_BC_IC,
                   help="λ_BC = λ_IC (λ_PDE = 1)")
    p.add_argument("--alpha", type=float, default=ALPHA_1D)
    p.add_argument("--n-interior", type=int, default=2000)
    p.add_argument("--n-boundary", type=int, default=200)
    p.add_argument("--n-initial", type=int, default=200)
    p.add_argument("--nx-eval", type=int, default=401,
                   help="rejilla densa de evaluación (distinta del entrenamiento)")
    p.add_argument("--nt-eval", type=int, default=101)
    p.add_argument("--pde-chunks", type=int, default=1,
                   help="trozos de la PDE con backward por trozo (memoria ÷ "
                        "chunks; gradiente equivalente hasta redondeo FP). 1 = "
                        "sin troceo. ≥8 para qnn n≥7 / fnn n≥8 en GPU de 8 GB")
    p.add_argument("--device", default="auto", help="auto|cpu|cuda")
    p.add_argument("--outdir", default="outputs/heat")
    p.add_argument("--no-table", action="store_true",
                   help="no imprime la tabla comparativa; el cuaderno la "
                        "renderiza al terminar los tres modelos")
    p.add_argument("--tag-suffix", default="",
                   help="sufijo del tag de artefactos (barrido de qubits: "
                        "_n2, _n6...); vacío = comportamiento clásico")
    return p.parse_args(argv)


def set_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def pick_device(name):
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev = torch.device(name)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("--device cuda pedido pero CUDA no está disponible")
    return dev


def evaluate(model, x_eval, t_eval, u_ref, device):
    """Métricas en la rejilla densa: L2_rel y L_inf."""
    x = torch.as_tensor(x_eval, device=device).reshape(-1, 1)
    t = torch.as_tensor(t_eval, device=device).reshape(-1, 1)
    X, T = torch.meshgrid(x[:, 0], t[:, 0], indexing="ij")  # (nx, nt)
    with torch.no_grad():
        u_pred = model(X.reshape(-1, 1), T.reshape(-1, 1)).reshape(X.shape)
    ref = torch.as_tensor(np.ascontiguousarray(u_ref.T), device=device)  # (nx, nt)
    diff = (u_pred - ref).reshape(-1)
    ref_flat = ref.reshape(-1)
    l2_rel = float(torch.linalg.norm(diff) / torch.linalg.norm(ref_flat))
    linf = float(diff.abs().max())
    return l2_rel, linf


def write_comparison(outdir, metrics, prefix="", suffix="", verbose=True):
    """Tabla comparativa de los 3 modelos en <outdir>/comparison.csv (+ stdout).

    Lee los JSON de los modelos que ya existen para la misma semilla (mismos
    puntos de colocación, misma pérdida, mismo optimizador y misma rejilla de
    evaluación: comparación controlada) y añade el modelo recién entrenado.
    No reescribe outputs/heat/classical_* ni outputs/heat/fnn_te_*.
    prefix = "" para heat (sin cambios respecto de las fases 1-4) y
    "<problema>_" para ou/fisher. suffix = "" (normal) o "_n6" (barrido de
    qubits: tablas por n y CSV comparison_n6.csv).
    """
    seed = metrics["seed"]
    rows_src = []
    missing = []
    for name in ("classical", "fnn_te", "qnn_te"):
        path = outdir / f"{prefix}{name}{suffix}_seed{seed}_metrics.json"
        if path.exists():
            rows_src.append(json.loads(path.read_text()))
        else:
            missing.append(name)
    if missing:
        print(f"[aviso] sin JSON de {', '.join(missing)}: la tabla comparativa "
              "se muestra cuando estén los tres modelos")

    fields = ["model", "seed", "epochs", "n_collocation_total", "n_params",
              "final_loss", "l2_rel", "l_inf", "total_time_s", "s_per_iter",
              "s_per_iter_ratio_vs_classical"]
    base = next((m["s_per_iter"] for m in rows_src
                 if m["model"] == "classical"), None)
    rows = []
    for m in rows_src:
        ratio = (f"{m['s_per_iter'] / base:.2f}" if base else "n/a")
        rows.append({
            "model": m["model"], "seed": m["seed"], "epochs": m["epochs"],
            "n_collocation_total": m["n_collocation_total"],
            "n_params": m["n_params"], "final_loss": f"{m['final_loss']:.6e}",
            "l2_rel": f"{m['l2_rel']:.6e}", "l_inf": f"{m['l_inf']:.6e}",
            "total_time_s": f"{m['total_time_s']:.2f}",
            "s_per_iter": f"{m['s_per_iter']:.4f}",
            "s_per_iter_ratio_vs_classical": ratio,
        })

    # prefix también en el nombre: sin él, ou y fisher se pisan el mismo
    # comparison.csv (heat queda igual: prefix = "" → comparison.csv).
    # suffix tras "comparison": en el barrido hay un comparison_n6.csv por n.
    csv_path = outdir / f"{prefix}comparison{suffix}.csv"
    with csv_path.open("w") as f:
        f.write(",".join(fields) + "\n")
        for r in rows:
            f.write(",".join(str(r[k]) for k in fields) + "\n")

    if not verbose:
        return csv_path
    if missing:
        print(f"tabla comparativa pendiente: {csv_path}")
        return csv_path
    print("\n=== Comparación classical vs FNN-TE vs QNN-TE (controlada, seed "
          f"{seed}) ===")
    print("| " + " | ".join(fields) + " |")
    print("|" + "|".join("---" for _ in fields) + "|")
    for r in rows:
        print("| " + " | ".join(str(r[k]) for k in fields) + " |")
    print(f"tabla comparativa: {csv_path}")
    return csv_path


def main(argv=None):
    args = parse_args(argv)
    set_seeds(args.seed)
    device = pick_device(args.device)
    if device.type == "cuda":
        # PennyLane 0.45 (default.qubit + backprop) fabrica el estado |0⟩
        # con np.zeros -> torch.as_tensor, que queda en CPU aunque los
        # parámetros del circuito estén en GPU: el primer RY falla con
        # "Expected all tensors to be on the same device". Movemos ese
        # estado al dispositivo pedido. Solo se aplica con --device cuda:
        # en CPU local no se toca nada (reproducibilidad fases 1-4).
        # importlib: "from pennylane.devices.qubit import simulate" trae la
        # función simulate del __init__, no el submódulo donde vive el global.
        import importlib

        _pl_sim = importlib.import_module("pennylane.devices.qubit.simulate")
        _pl_orig_state = _pl_sim.create_initial_state

        def _pl_state_on_device(wires, prep=None, like=None):
            state = _pl_orig_state(wires, prep, like)
            if isinstance(state, torch.Tensor):
                return state.to(device)
            return state

        _pl_sim.create_initial_state = _pl_state_on_device
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    tag_prefix = "" if args.problem == "heat" else f"{args.problem}_"
    # tag-suffix: en el barrido de qubits queda p. ej. fnn_te_n6_seed42
    tag = f"{tag_prefix}{args.model}{args.tag_suffix}_seed{args.seed}"

    # Referencia ground truth y puntos de colocación fijos con semilla.
    # heat: idéntico a las fases 1-4 (RK45 + samplers de edp/heat_edp.py).
    if args.problem == "heat":
        x_eval, t_eval, u_ref = solve_heat_1d_rk45(args.nx_eval, args.nt_eval,
                                                   args.alpha)
        x_range, t_range = (-1.0, 1.0), (0.0, 1.0)
        problem_params = {"alpha": args.alpha}
        points = {
            "interior": sample_interior(args.n_interior, args.seed, device),
            "boundary": sample_boundary(args.n_boundary, args.seed + 1, device),
            "initial": sample_initial(args.n_initial, args.seed + 2, device),
        }

        def loss_fn(u_fn, pts, lam):
            return total_loss(u_fn, pts, args.alpha, lam)
    else:
        cfg = pa.PROBLEMS[args.problem]
        x_range, t_range = cfg["x_range"], cfg["t_range"]
        x_eval = np.linspace(x_range[0], x_range[1], args.nx_eval)
        t_eval = np.linspace(t_range[0], t_range[1], args.nt_eval)
        u_ref = refa.GRIDS[args.problem](x_eval, t_eval)  # (nt, nx)
        problem_params = dict(cfg["params"])
        points = pa.sample_points(args.problem, args.n_interior,
                                  args.n_boundary, args.n_initial, args.seed,
                                  device)

        def loss_fn(u_fn, pts, lam):
            return pa.total_loss(args.problem, u_fn, pts, lam)

    if args.model == "classical":
        model = ClassicalPINN().to(device)
    elif args.model == "fnn_te":
        model = FNN_TE_QPINN(n_qubits=args.n_qubits,
                             n_layers=args.layers).to(device)
    else:
        model = QNN_TE_QPINN(n_qubits=args.n_qubits,
                             n_layers=args.layers).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    # tolerance_grad/tolerance_change más estrictas que las de torch: con los
    # valores por defecto (1e-7/1e-9) L-BFGS declara convergencia en el paso ~70
    # con ||grad|| ~ 2e-3 y los pasos 71-150 no hacen nada. lr y strong_wolfe
    # quedan como en AGENTS.md §3.
    opt = torch.optim.LBFGS(model.parameters(), lr=args.lr,
                            line_search_fn="strong_wolfe",
                            tolerance_grad=1e-10, tolerance_change=1e-14)

    eval_losses = []
    step_losses = []

    # --pde-chunks >1 solo para heat (total_loss_chunked usa edp/heat_edp.py);
    # ou/fisher conservan total_loss tal cual.
    pde_chunks = args.pde_chunks
    if pde_chunks > 1 and args.problem != "heat":
        print("aviso: --pde-chunks solo está implementado para heat "
              "→ se usa 1")
        pde_chunks = 1

    def closure():
        opt.zero_grad(set_to_none=True)
        if pde_chunks > 1:
            loss, _ = total_loss_chunked(model, points, args.alpha, args.lam,
                                         chunks=pde_chunks, backward=True)
        else:
            loss, _ = loss_fn(model, points, args.lam)
            loss.backward()
        eval_losses.append(loss.item())
        return loss

    n_total = (args.n_interior + args.n_boundary + args.n_initial)
    print(f"problema={args.problem} modelo={args.model} dim={args.dim} "
          f"seed={args.seed} epochs={args.epochs} device={device.type} "
          f"params={n_params}")
    print(f"puntos de colocación: {n_total} "
          f"({args.n_interior} interior / {args.n_boundary} BC / {args.n_initial} IC)")
    if pde_chunks > 1:
        print(f"pde troceada en {pde_chunks} trozos (pico de memoria ÷ "
              f"{pde_chunks}; gradientes equivalentes hasta redondeo FP)")

    t0 = time.perf_counter()
    final_parts = None
    for step in range(args.epochs):
        opt.step(closure)
        # Eval explícita tras el paso: el último closure puede ser un punto
        # de prueba de la búsqueda de línea, no el aceptado.
        if pde_chunks > 1:
            _, parts = total_loss_chunked(model, points, args.alpha, args.lam,
                                          chunks=pde_chunks, backward=False)
        else:
            _, parts = loss_fn(model, points, args.lam)
        final_parts = {k: float(v.detach()) for k, v in parts.items()}
        step_losses.append(final_parts["loss"])
        cada = 1 if args.epochs <= 20 else 10
        if step == 0 or (step + 1) % cada == 0 or step + 1 == args.epochs:
            print(f"  iter {step + 1:3d}/{args.epochs}  loss={step_losses[-1]:.6e}")
    total_s = time.perf_counter() - t0

    l2_rel, linf = evaluate(model, x_eval, t_eval, u_ref, device)
    s_per_iter = total_s / args.epochs

    # --- artefactos ---
    csv_path = outdir / f"{tag}_loss.csv"
    with csv_path.open("w") as f:
        f.write("eval,loss\n")
        f.writelines(f"{i},{v:.16e}\n" for i, v in enumerate(eval_losses))

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.semilogy(range(len(eval_losses)), eval_losses, lw=1.2)
    ax.set_xlabel("evaluación de pérdida (L-BFGS)")
    ax.set_ylabel("loss")
    ax.set_title(f"{MODEL_NAMES[args.model]} {PROBLEM_NAMES[args.problem]} — "
                 f"loss por iteración (seed {args.seed}, {args.epochs} pasos)")
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(outdir / f"{tag}_loss.png", dpi=150)
    plt.close(fig)

    metrics = {
        "model": args.model, "dim": args.dim, "seed": args.seed,
        "problem": args.problem, "problem_params": problem_params,
        "epochs": args.epochs,
        "alpha": args.alpha if args.problem == "heat" else None,
        "lam": args.lam, "lr": args.lr,
        "x_range": list(x_range), "t_range": list(t_range),
        "n_qubits": args.n_qubits if args.model in QUANTUM_MODELS else None,
        "n_layers": args.layers if args.model in QUANTUM_MODELS else None,
        # La codificación cambia la inferencia aunque el state_dict encaje.
        "encoding": getattr(model, "encoding", None),
        "n_interior": args.n_interior, "n_boundary": args.n_boundary,
        "n_initial": args.n_initial, "n_collocation_total": n_total,
        "n_eval_grid": args.nx_eval * args.nt_eval,
        "nx_eval": args.nx_eval, "nt_eval": args.nt_eval,
        "n_params": n_params, "device": str(device),
        "pde_chunks": pde_chunks,
        "torch_version": torch.__version__,
        "final_loss": step_losses[-1],
        "final_loss_parts": final_parts,
        "loss_min": min(step_losses),
        "l2_rel": l2_rel, "l_inf": linf,
        "total_time_s": total_s, "s_per_iter": s_per_iter,
        "closure_evals": len(eval_losses),
        "evals_per_s": len(eval_losses) / total_s,
    }
    (outdir / f"{tag}_metrics.json").write_text(json.dumps(metrics, indent=2))
    torch.save(model.state_dict(), outdir / f"{tag}_ckpt.pt")
    if args.model in QUANTUM_MODELS:
        write_comparison(outdir, metrics, prefix=tag_prefix,
                         suffix=args.tag_suffix, verbose=not args.no_table)

    print("\n=== Resultados ===")
    print(f"iteraciones L-BFGS : {args.epochs}")
    print(f"evaluaciones loss  : {len(eval_losses)}")
    print(f"loss final         : {step_losses[-1]:.6e} "
          f"(PDE {final_parts['pde']:.2e} | BC {final_parts['bc']:.2e} | "
          f"IC {final_parts['ic']:.2e})")
    print(f"L2_rel             : {l2_rel:.6e}")
    print(f"L_inf              : {linf:.6e}")
    print(f"tiempo total       : {total_s:.1f} s "
          f"({s_per_iter:.3f} s/iteración, {len(eval_losses) / total_s:.1f} eval/s)")
    print(f"dispositivo        : {device.type} (torch {torch.__version__})")
    print(f"rejilla evaluación : {args.nx_eval}x{args.nt_eval} "
          f"= {args.nx_eval * args.nt_eval} puntos (distinta del entrenamiento)")
    print(f"artefactos         : {outdir}/{tag}_loss.csv, _loss.png, "
          f"_metrics.json, _ckpt.pt")
    return metrics


if __name__ == "__main__":
    main()
