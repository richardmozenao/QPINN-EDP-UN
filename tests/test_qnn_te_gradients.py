"""Test de gradientes del QNN-TE-QPINN (criterio de aceptación fase 4).

Igual que test_fnn_te_gradients.py, más el punto crítico de esta fase:
  0. el embedding produce φ_k ∈ [−π, π] a partir de ⟨Z_k⟩ ∈ [−1, 1],
  1. ∂u/∂t y ∂²u/∂x² finitas y no nulas (create_graph=True),
  2. ∂L/∂θ_fin de U_var finito y no nulo,
  3. ∂L/∂θ_emb del circuito auxiliar NO nulo (gradiente a través del
     embedding cuántico: es lo que distingue a esta fase),
  4. evaluación en torch.no_grad() (ruta de evaluate() en train.py),
  5. reproducibilidad del forward con la misma semilla.

Uso: .venv/bin/python tests/test_qnn_te_gradients.py
"""

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:  # el test se ejecuta desde tests/
    sys.path.insert(0, str(REPO))

import torch

# float64 obligatorio (AGENTS.md §3.1)
torch.set_default_dtype(torch.float64)

from QNN_TE_QPINN import QNN_TE_QPINN
from edp.heat_edp import (LAMBDA_BC_IC, sample_boundary, sample_initial,
                          sample_interior, total_loss)
from edp.heat_reference import ALPHA_1D


def check(name, ok, detail=""):
    print(f"[{'OK ' if ok else 'FALLA'}] {name} {detail}")
    return ok


def main():
    torch.manual_seed(42)
    model = QNN_TE_QPINN(n_qubits=4, n_layers=3)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"params={n_params} (θ_emb {model.theta_emb.numel()}"
          f" + U_var {model.theta.numel()})")

    x, t = sample_interior(64, seed=0)
    u = model(x, t)
    ok = check("forward (N,1) finito", u.shape == (64, 1)
               and torch.isfinite(u).all(), f"shape={tuple(u.shape)}")

    # 0. Rango del embedding: ⟨Z_k⟩ ∈ [−1,1] ⇒ φ_k = π⟨Z_k⟩ ∈ [−π,π].
    with torch.no_grad():
        z = torch.stack(model.qnode_emb(x, t, model.theta_emb), dim=-1)
    ok &= check("φ = π⟨Z⟩ dentro de [−π, π]",
                torch.isfinite(z).all() and z.abs().max() <= 1.0 + 1e-12,
                f"max|⟨Z⟩|={z.abs().max():.6f} → max|φ|/π={z.abs().max():.6f}")

    # Derivadas de 2.º orden respecto de las entradas.
    u_t = torch.autograd.grad(u, t, torch.ones_like(u), create_graph=True)[0]
    u_x = torch.autograd.grad(u, x, torch.ones_like(u), create_graph=True)[0]
    u_xx = torch.autograd.grad(u_x, x, torch.ones_like(u), create_graph=True)[0]
    ok &= check("u_t finito y no nulo", torch.isfinite(u_t).all()
                and u_t.abs().max() > 0, f"max|u_t|={u_t.abs().max():.3e}")
    ok &= check("u_xx finito y no nulo", torch.isfinite(u_xx).all()
                and u_xx.abs().max() > 0, f"max|u_xx|={u_xx.abs().max():.3e}")

    # Pérdida completa y retropropagación hasta θ (U_var) y θ_emb (auxiliar).
    points = {
        "interior": sample_interior(256, seed=1),
        "boundary": sample_boundary(64, seed=2),
        "initial": sample_initial(64, seed=3),
    }
    loss, parts = total_loss(model, points, ALPHA_1D, LAMBDA_BC_IC)
    loss.backward()
    grads = [(n, p.grad) for n, p in model.named_parameters()]
    all_finite = all(g is not None and torch.isfinite(g).all() for _, g in grads)
    theta_nz = model.theta.grad is not None and model.theta.grad.abs().max() > 0
    ok &= check("∂L/∂θ_fin (U_var) finita y no nula", all_finite and theta_nz,
                f"loss={loss.item():.3e} max|grad_theta|="
                f"{model.theta.grad.abs().max():.3e}")

    # Crítico de la fase 4: el gradiente debe atravesar el embedding cuántico.
    emb_g = model.theta_emb.grad
    if emb_g is None:
        emb_max, emb_zeros = float("nan"), float("nan")
    else:
        emb_max = float(emb_g.abs().max())
        emb_zeros = float((emb_g == 0).float().mean())
    emb_nz = emb_g is not None and torch.isfinite(emb_g).all() and emb_max > 0
    ok &= check("∂L/∂θ_emb (circuito auxiliar) finita y no nula", emb_nz,
                f"max|grad_theta_emb|={emb_max:.3e} (frac. ceros={emb_zeros:.2%})")

    # evaluate() de train.py corre bajo torch.no_grad().
    with torch.no_grad():
        u_ng = model(x, t)
    ok &= check("forward bajo no_grad", torch.isfinite(u_ng).all())

    # Reproducibilidad: mismo seed ⇒ mismos parámetros ⇒ mismo forward.
    torch.manual_seed(42)
    model2 = QNN_TE_QPINN(n_qubits=4, n_layers=3)
    same_params = all(torch.equal(a, b) for a, b in
                      zip(model.parameters(), model2.parameters()))
    with torch.no_grad():
        same_out = torch.equal(model(x, t), model2(x, t))
    ok &= check("reproducible con misma semilla", same_params and same_out)

    print("OK (< todo verde)" if ok else "FALLA")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
