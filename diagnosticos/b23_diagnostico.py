#!/usr/bin/env python
"""B2/B3: gradientes y test de capacidad del QNN-TE (diagnóstico).

B0: RMS(u_t) de la predicción en el INIT (¿la representación ya nace
    oscilando en t?).
B2a: normas de gradiente por grupo en el INIT (θ_emb vs θ_var).
B2b: normas de gradiente en el PUNTO ESTANCADO (ckpt entrenado).
B3a: test de CAPACIDAD — ajustar u_exact directamente (MSE, SIN PDE) con
    el mismo L-BFGS/150 iters. Si falla → representación; si funciona →
    optimización bajo la pérdida de PDE.
B3c: warm-start — continúa con la pérdida de PDE desde el ajuste bueno:
    ¿se mantiene o vuelve al agujero?
"""
import sys
import time
from pathlib import Path

import numpy as np
import torch

torch.set_default_dtype(torch.float64)

REPO = Path("/home/richard/Work/QPINN-EDP-UN")
sys.path.insert(0, str(REPO))
ART = REPO / "outputs_previos" / "outputs"

from FNN_TE_QPINN import FNN_TE_QPINN                 # noqa: E402
from QNN_TE_QPINN import QNN_TE_QPINN                 # noqa: E402
from physics import (exact_solution_1d, sample_boundary,  # noqa: E402
                     sample_initial, sample_interior, total_loss)
from reference_rk45 import ALPHA_1D                    # noqa: E402

alpha = ALPHA_1D
NX, NT = 401, 101
x_g = torch.linspace(-1, 1, NX)
t_g = torch.linspace(0, 1, NT)
Xg, Tg = torch.meshgrid(x_g, t_g, indexing="ij")
ref = exact_solution_1d(Xg, Tg, alpha).numpy()

pts = {"interior": sample_interior(2000, 42),
       "boundary": sample_boundary(200, 43),
       "initial": sample_initial(200, 44)}


def build(name, seed=42):
    torch.manual_seed(seed)
    if name == "fnn":
        return FNN_TE_QPINN(n_qubits=4, n_layers=3)
    return QNN_TE_QPINN(n_qubits=4, n_layers=3)


def l2_grid(model):
    with torch.no_grad():
        pred = model(Xg.reshape(-1, 1),
                     Tg.reshape(-1, 1)).numpy().reshape(Xg.shape)
    return float(np.linalg.norm(pred - ref) / np.linalg.norm(ref)), pred


def ut_rms(pred):
    dt = (t_g[1] - t_g[0]).item()
    u_t = np.gradient(pred, dt, axis=1)
    return float(np.sqrt(np.mean(u_t[1:-1, 1:-1] ** 2)))


def grad_norms(model, label):
    model.zero_grad(set_to_none=True)
    loss, _ = total_loss(model, pts, alpha, 100.0)
    loss.backward()
    out = [f"{label}: loss={loss.item():.4e}"]
    if hasattr(model, "theta_emb"):
        out.append(f"||dL/dθ_emb||={model.theta_emb.grad.norm().item():.3e}")
        out.append(f"||dL/dθ_var||={model.theta.grad.norm().item():.3e}")
    else:
        gn = torch.cat([p.grad.flatten() for p in model.embed.parameters()])
        out.append(f"||dL/dFNN||={gn.norm().item():.3e}")
        out.append(f"||dL/dθ_var||={model.theta.grad.norm().item():.3e}")
    return "  ".join(out)


def make_lbfgs(model):
    return torch.optim.LBFGS(model.parameters(), lr=1.0,
                             line_search_fn="strong_wolfe",
                             tolerance_grad=1e-10, tolerance_change=1e-14)


def fit_u_exact(model, iters=150, npts=4000, seed=7):
    """B3a: ajustar u_exact con MSE puro (sin PDE)."""
    g = torch.Generator().manual_seed(seed)
    x = torch.rand(npts, 1, generator=g) * 2 - 1
    t = torch.rand(npts, 1, generator=g)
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
    dt = time.perf_counter() - t0
    l2, _ = l2_grid(model)
    return l2, hist, dt


def train_pde(model, iters):
    """Entrenamiento PDE estándar (como train.py) desde los params actuales."""
    opt = make_lbfgs(model)
    hist = []

    def closure():
        opt.zero_grad(set_to_none=True)
        loss, _ = total_loss(model, pts, alpha, 100.0)
        loss.backward()
        hist.append(loss.item())
        return loss

    t0 = time.perf_counter()
    for i in range(iters):
        opt.step(closure)
        if (i + 1) % 25 == 0:
            l2, _ = l2_grid(model)
            print(f"    pde iter {i+1:3d}/{iters}: loss={hist[-1]:.4e} "
                  f"L2={l2:.4e}", flush=True)
    return hist, time.perf_counter() - t0


print("=== B0: RMS(u_t) en el INIT (semilla 42, sin entrenar) ===", flush=True)
for name in ["fnn", "qnn"]:
    m = build(name)
    l2, pred = l2_grid(m)
    print(f"  {name}: L2_init={l2:.3f}  RMS(u_t)_init={ut_rms(pred):.3e}",
          flush=True)

print("\n=== B2a: gradientes en el INIT ===", flush=True)
for name in ["fnn", "qnn"]:
    m = build(name)
    print("  " + grad_norms(m, name), flush=True)

print("\n=== B2b: gradientes en el PUNTO ESTANCADO (ckpt oficial) ===",
      flush=True)
import json                                        # noqa: E402
for name, cls in [("fnn", FNN_TE_QPINN), ("qnn", QNN_TE_QPINN)]:
    meta = json.loads((ART / f"{name}_te_seed42_metrics.json").read_text())
    m = cls(n_qubits=meta["n_qubits"], n_layers=meta["n_layers"])
    m.load_state_dict(torch.load(ART / f"{name}_te_seed42_ckpt.pt",
                                 map_location="cpu", weights_only=True))
    print("  " + grad_norms(m, name + "_trained"), flush=True)

print("\n=== B3a: CAPACIDAD — ajustar u_exact SIN PDE (150 iters LBFGS) ===",
      flush=True)
fitted = {}
for name in ["fnn", "qnn"]:
    m = build(name)
    l2, hist, dt = fit_u_exact(m, iters=150)
    fitted[name] = m
    print(f"  {name}: L2_fit={l2:.4e}  loss_fit={hist[-1]:.3e}  "
          f"({dt:.0f} s, {len(hist)} evals)  tray: "
          f"{hist[0]:.2e} -> {hist[len(hist)//3]:.2e} -> {hist[-1]:.2e}",
          flush=True)
    l2p, pred = l2_grid(m)
    print(f"    RMS(u_t) del ajuste = {ut_rms(pred):.3e}", flush=True)

print("\n=== B3c: warm-start — PDE desde el ajuste bueno (100 iters) ===",
      flush=True)
m = fitted["qnn"]
hist, dt = train_pde(m, iters=100)
l2, _ = l2_grid(m)
print(f"  qnn warm: L2_final={l2:.4e}  loss_final={hist[-1]:.4e}  ({dt:.0f} s)",
      flush=True)
print("LISTO", flush=True)
