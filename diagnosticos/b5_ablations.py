#!/usr/bin/env python
"""B5: ablations del embedding cuántico (QNN-TE) — test de capacidad (B3a).

Cada variante cambia SOLO el circuito auxiliar (o la init de θ_emb); U_var y
todo lo demás es idéntico al modelo base. Métrica primaria: L2 del ajuste de
u_exact SIN PDE (protocolo B3a, mismos puntos semilla 7, 150 iters L-BFGS).

Variantes:
  base        : control (RY(πx) → RZ(πt) + L capas) — debe reproducir 0.252
  init0       : θ_emb = 0 (arranca casi independiente de t: la solución solo
                varía ~3% en t, así que un modelo casi-estático ya da L2≈0.01)
  init_small  : θ_emb ~ U(0, 0.1π) (ángulos chicos, paisaje suave)
  t_ry        : codificación de t con RY(πt) en vez de RZ(πt)
  reupload    : re-codificar (x,t) antes de CADA capa variacional
  shallow     : circuito auxiliar de 1 capa (paper: "shallow auxiliary")
  deep        : circuito auxiliar de 6 capas (¿falta de capacidad?)

Uso:
  b5_ablations.py --mode fit  --all | --variant NAME   [--fit-iters 150]
  b5_ablations.py --mode pde  --all | --variant NAME   [--pde-iters 150 --lam 10]
Filas nuevas se agregan a b5_results.csv (reanudable: NAME+mode ya presentes
se saltan salvo --force).
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

torch.set_default_dtype(torch.float64)

REPO = Path("/home/richard/Work/QPINN-EDP-UN")
sys.path.insert(0, str(REPO))
CSV = Path("/tmp/opencode/b5_results.csv")

import pennylane as qml                      # noqa: E402
from QNN_TE_QPINN import QNN_TE_QPINN        # noqa: E402
from physics import (exact_solution_1d, sample_boundary,   # noqa: E402
                     sample_initial, sample_interior, total_loss)
from reference_rk45 import ALPHA_1D          # noqa: E402

alpha = ALPHA_1D
NX, NT = 401, 101
x_g = torch.linspace(-1, 1, NX)
t_g = torch.linspace(0, 1, NT)
Xg, Tg = torch.meshgrid(x_g, t_g, indexing="ij")
ref = exact_solution_1d(Xg, Tg, alpha).numpy()

pts = {"interior": sample_interior(2000, 42),
       "boundary": sample_boundary(200, 43),
       "initial": sample_initial(200, 44)}

VARIANTS = ["base", "init0", "init_small", "t_ry", "reupload", "shallow",
            "deep", "berger", "tran"]


def make_variant_qnode(n, depth, variant):
    dev = qml.device("default.qubit", wires=n)

    @qml.qnode(dev, interface="torch", diff_method="backprop")
    def circuit(x, t, theta_emb):
        th = theta_emb.reshape(depth, n, 3)

        if variant == "tran":
            # Diseño EXACTO de la Fig. 3 de arXiv:2602.09291 (Tran et al.,
            # el trabajo previo de los mismos autores del paper que replicamos):
            #   - entradas normalizadas a [-1,1]² (t̃ = 2t-1; §III-B, Alg. 1)
            #   - reparto por paridad: pares ← x̃ (RX), impares ← t̃ (RY)
            #   - RE-UPLOADING: los datos se recodifican antes de CADA capa
            #   - capa = [datos] + [RX RY RZ] + escalera de CNOT
            xr = x[:, 0]
            tr = 2.0 * t[:, 0] - 1.0
            for ell in range(depth):
                for w in range(n):
                    if w % 2 == 0:
                        qml.RX(torch.pi * xr, wires=w)
                    else:
                        qml.RY(torch.pi * tr, wires=w)
                for w in range(n):
                    qml.RX(th[ell, w, 0], wires=w)
                    qml.RY(th[ell, w, 1], wires=w)
                    qml.RZ(th[ell, w, 2], wires=w)
                for w in range(n - 1):
                    qml.CNOT(wires=[w, w + 1])
            return tuple(qml.expval(qml.PauliZ(w)) for w in range(n))

        def encode():
            # Convención references/te-qpinns (Berger): datos SIEMPRE en RY,
            # rescale a [-0.95, 0.95], y reparto de coordenadas por qubit
            # (pares ← x, impares ← t, como allen_cahn.ipynb). El ángulo
            # Chebyshev 2(i+1)arccos rompe la simetría entre qubits.
            xr = 1.9 * (x[:, 0] + 1.0) / 2.0 - 0.95   # x∈[-1,1] → [-0.95,0.95]
            tr = 1.9 * t[:, 0] - 0.95                  # t∈[0,1]  → [-0.95,0.95]
            for w in range(n):
                c = xr if w % 2 == 0 else tr
                if variant == "berger":
                    qml.RY(2.0 * (w + 1) * torch.arccos(c), wires=w)
                elif variant == "t_ry":
                    qml.RY(torch.pi * x[:, 0], wires=w)
                    qml.RY(torch.pi * t[:, 0], wires=w)
                else:
                    qml.RY(torch.pi * x[:, 0], wires=w)
                    qml.RZ(torch.pi * t[:, 0], wires=w)

        if variant != "reupload":
            encode()
        th = theta_emb.reshape(depth, n, 3)
        for ell in range(depth):
            if variant == "reupload":
                encode()
            for w in range(n):
                qml.RX(th[ell, w, 0], wires=w)
                qml.RY(th[ell, w, 1], wires=w)
                qml.RZ(th[ell, w, 2], wires=w)
            for w in range(n - 1):
                qml.CNOT(wires=[w, w + 1])
        return tuple(qml.expval(qml.PauliZ(w)) for w in range(n))

    return circuit


class QNNVariant(QNN_TE_QPINN):
    """QNN-TE con el circuito auxiliar (o su init) reemplazado."""

    def __init__(self, n_qubits=4, n_layers=3, variant="base"):
        super().__init__(n_qubits, n_layers)
        depth = {"shallow": 1, "deep": 6}.get(variant, n_layers)
        self.qnode_emb = make_variant_qnode(n_qubits, depth, variant)
        if depth != n_layers:
            self.theta_emb = nn.Parameter(
                torch.rand(n_qubits * 3 * depth) * 2.0 * torch.pi)
        if variant == "init0":
            self.theta_emb.data.zero_()
        elif variant == "init_small":
            self.theta_emb.data.uniform_(0.0, 0.1 * torch.pi)


def build(variant, seed=42, n_qubits=4, n_layers=3):
    torch.manual_seed(seed)
    return QNNVariant(n_qubits=n_qubits, n_layers=n_layers, variant=variant)


def l2_grid(model):
    with torch.no_grad():
        pred = model(Xg.reshape(-1, 1),
                     Tg.reshape(-1, 1)).numpy().reshape(Xg.shape)
    return float(np.linalg.norm(pred - ref) / np.linalg.norm(ref))


def ut_rms(pred):
    dt = (t_g[1] - t_g[0]).item()
    u_t = np.gradient(pred, dt, axis=1)
    return float(np.sqrt(np.mean(u_t[1:-1, 1:-1] ** 2)))


def make_lbfgs(model):
    return torch.optim.LBFGS(model.parameters(), lr=1.0,
                             line_search_fn="strong_wolfe",
                             tolerance_grad=1e-10, tolerance_change=1e-14)


def fit_u_exact(model, iters):
    g = torch.Generator().manual_seed(7)
    x = torch.rand(4000, 1, generator=g) * 2 - 1
    t = torch.rand(4000, 1, generator=g)
    target = exact_solution_1d(x, t, alpha)
    opt = make_lbfgs(model)
    hist = []

    def closure():
        opt.zero_grad(set_to_none=True)
        loss = torch.mean((model(x, t) - target) ** 2)
        loss.backward()
        hist.append(loss.item())
        return loss

    t0 = time.perf_counter()
    for _ in range(iters):
        opt.step(closure)
    return time.perf_counter() - t0, hist


def train_pde(model, iters, lam):
    opt = make_lbfgs(model)
    hist = []

    def closure():
        opt.zero_grad(set_to_none=True)
        loss, _ = total_loss(model, pts, alpha, lam)
        loss.backward()
        hist.append(loss.item())
        return loss

    t0 = time.perf_counter()
    for _ in range(iters):
        opt.step(closure)
    return time.perf_counter() - t0, hist


def append_row(row):
    CSV.parent.mkdir(parents=True, exist_ok=True)
    new = not CSV.exists()
    with CSV.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if new:
            w.writeheader()
        w.writerow(row)
        f.flush()


def done(mode, variant):
    if not CSV.exists():
        return False
    with CSV.open() as f:
        return any(r["mode"] == mode and r["variant"] == variant
                   for r in csv.DictReader(f))


def main():
    global CSV
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["fit", "pde"], required=True)
    ap.add_argument("--variant", default=None)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--fit-iters", type=int, default=150)
    ap.add_argument("--pde-iters", type=int, default=150)
    ap.add_argument("--lam", type=float, default=10.0)
    ap.add_argument("--csv", default=str(CSV),
                    help="archivo de resultados (p.ej. uno por proceso)")
    ap.add_argument("--n-qubits", type=int, default=4)
    ap.add_argument("--n-layers", type=int, default=3)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    CSV = Path(args.csv)

    todo = VARIANTS if args.all else [args.variant]
    for v in todo:
        if v not in VARIANTS:
            sys.exit(f"variante desconocida: {v}")
        if not args.force and done(args.mode, v):
            print(f"[skip] {args.mode}/{v} ya está en {CSV}", flush=True)
            continue
        print(f"=== {args.mode}: {v} (n={args.n_qubits}, L={args.n_layers}) ===",
              flush=True)
        m = build(v, n_qubits=args.n_qubits, n_layers=args.n_layers)
        if args.mode == "fit":
            dt, hist = fit_u_exact(m, args.fit_iters)
            row = dict(mode="fit", variant=v, iters=args.fit_iters,
                       lam="", secs=round(dt, 1), evals=len(hist),
                       loss=hist[-1], l2=l2_grid(m), l2_final="")
        else:
            dt, hist = train_pde(m, args.pde_iters, args.lam)
            row = dict(mode="pde", variant=v, iters=args.pde_iters,
                       lam=args.lam, secs=round(dt, 1), evals=len(hist),
                       loss=hist[-1], l2="", l2_final=l2_grid(m))
        append_row(row)
        key = row["l2"] if args.mode == "fit" else row["l2_final"]
        print(f"  -> {v}: {args.mode} L2={float(key):.4e} "
              f"loss={hist[-1]:.3e} ({dt:.0f}s, {len(hist)} evals)",
              flush=True)
    print("LISTO", flush=True)


if __name__ == "__main__":
    main()
