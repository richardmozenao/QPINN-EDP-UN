"""Test de gradientes del FNN-TE-QPINN (criterio de aceptación fase 3).

Verifica que a través del QNode fluyen de verdad:
  1. ∂u/∂t y ∂²u/∂x² respecto de las entradas (create_graph=True),
  2. ∂L/∂θ respecto de todos los parámetros (embedding + U_var),
  3. la evaluación en torch.no_grad() (ruta de evaluate() en train.py),
  4. reproducibilidad del forward con la misma semilla.

Uso: .venv/bin/python tests/test_fnn_te_gradients.py
"""

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:  # el test se ejecuta desde tests/
    sys.path.insert(0, str(REPO))

import torch

# float64 obligatorio (AGENTS.md §3.1)
torch.set_default_dtype(torch.float64)

from FNN_TE_QPINN import FNN_TE_QPINN
from edp.heat_edp import (LAMBDA_BC_IC, sample_boundary, sample_initial,
                          sample_interior, total_loss)
from edp.heat_reference import ALPHA_1D


def check(name, ok, detail=""):
    print(f"[{'OK ' if ok else 'FALLA'}] {name} {detail}")
    return ok


def main():
    torch.manual_seed(42)
    model = FNN_TE_QPINN(n_qubits=4, n_layers=3)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"params={n_params} (FNN {sum(p.numel() for n, p in model.named_parameters() if n.startswith('embed'))}"
          f" + U_var {model.theta.numel()})")

    x, t = sample_interior(64, seed=0)
    u = model(x, t)
    ok = check("forward (N,1) finito", u.shape == (64, 1)
               and torch.isfinite(u).all(), f"shape={tuple(u.shape)}")

    # Derivadas de 2.º orden respecto de las entradas.
    u_t = torch.autograd.grad(u, t, torch.ones_like(u), create_graph=True)[0]
    u_x = torch.autograd.grad(u, x, torch.ones_like(u), create_graph=True)[0]
    u_xx = torch.autograd.grad(u_x, x, torch.ones_like(u), create_graph=True)[0]
    ok &= check("u_t finito y no nulo", torch.isfinite(u_t).all()
                and u_t.abs().max() > 0, f"max|u_t|={u_t.abs().max():.3e}")
    ok &= check("u_xx finito y no nulo", torch.isfinite(u_xx).all()
                and u_xx.abs().max() > 0, f"max|u_xx|={u_xx.abs().max():.3e}")

    # Pérdida completa y retropropagación hasta θ (embedding + U_var).
    points = {
        "interior": sample_interior(256, seed=1),
        "boundary": sample_boundary(64, seed=2),
        "initial": sample_initial(64, seed=3),
    }
    loss, parts = total_loss(model, points, ALPHA_1D, LAMBDA_BC_IC)
    loss.backward()
    grads = [(n, p.grad) for n, p in model.named_parameters()]
    all_finite = all(g is not None and torch.isfinite(g).all() for _, g in grads)
    any_nonzero = any(g is not None and g.abs().max() > 0 for _, g in grads)
    theta_nz = model.theta.grad is not None and model.theta.grad.abs().max() > 0
    embed_nz = any(g.abs().max() > 0 for n, g in grads if n.startswith("embed"))
    ok &= check("∂L/∂θ finita", all_finite)
    ok &= check("∂L/∂θ no nula (embedding + U_var)", theta_nz and embed_nz,
                f"loss={loss.item():.3e} max|grad_theta|="
                f"{model.theta.grad.abs().max():.3e}")

    # evaluate() de train.py corre bajo torch.no_grad().
    with torch.no_grad():
        u_ng = model(x, t)
    ok &= check("forward bajo no_grad", torch.isfinite(u_ng).all())

    # Reproducibilidad: mismo seed ⇒ mismos parámetros ⇒ mismo forward.
    torch.manual_seed(42)
    model2 = FNN_TE_QPINN(n_qubits=4, n_layers=3)
    same_params = all(torch.equal(a, b) for a, b in
                      zip(model.parameters(), model2.parameters()))
    with torch.no_grad():
        same_out = torch.equal(model(x, t), model2(x, t))
    ok &= check("reproducible con misma semilla", same_params and same_out)

    print("OK (< todo verde)" if ok else "FALLA")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
