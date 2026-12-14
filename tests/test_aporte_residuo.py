"""Test del residuo de los problemas del aporte (fase 5) ANTES de entrenar.

1. Residuos de la EDP + BC + IC evaluados sobre la solucion exacta:
   deben ser ~0 (autograd bien cableado, umbral 1e-12, igual que physics.py).
2. Cruce independiente de la referencia: RK45 (metodo de lineas) vs la
   analitica, y numero de truncamiento de dominio.
3. Backprop de la perdida completa hasta los parametros de los 3 modelos.

Uso: .venv/bin/python tests/test_aporte_residuo.py
"""

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:  # el test se ejecuta desde tests/
    sys.path.insert(0, str(REPO))

import torch

# float64 obligatorio (AGENTS.md §3.1)
torch.set_default_dtype(torch.float64)

from ClassicalPinn import ClassicalPINN
from FNN_TE_QPINN import FNN_TE_QPINN
from QNN_TE_QPINN import QNN_TE_QPINN
import edp.aporte_edp as pa
import edp.aporte_reference as refa

TOL = 1e-12


def check(name, ok, detail=""):
    print(f"[{'OK ' if ok else 'FALLA'}] {name} {detail}")
    return ok


def test_residuals(problem):
    """Residuos sobre la solucion exacta: PDE, BC e IC ~ 0."""
    cfg = pa.PROBLEMS[problem]
    pts = pa.sample_points(problem, 1000, 500, 500, seed=0)
    exact = cfg["exact"]
    r_pde = pa.pde_residual(problem, exact, *pts["interior"])
    r_bc = pa.bc_residual(problem, exact, *pts["boundary"])
    r_ic = pa.ic_residual(problem, exact, pts["initial"][0])
    loss, _ = pa.total_loss(problem, exact, pts)
    print(f"  max|R_PDE| = {r_pde.abs().max():.3e}   "
          f"max|R_BC| = {r_bc.abs().max():.3e}   "
          f"max|R_IC| = {r_ic.abs().max():.3e}   "
          f"L(exacta) = {loss.item():.3e}")
    worst = max(r_pde.abs().max(), r_bc.abs().max(), r_ic.abs().max())
    return check(f"{problem}: residuos < {TOL:g}", worst < TOL,
                 f"max={worst:.3e}")


def test_backprop(problem):
    """La perdida completa retropropaga a los 3 modelos (grad finito y no nulo)."""
    ok = True
    for name, model in (("classical", ClassicalPINN()),
                        ("fnn_te", FNN_TE_QPINN(n_qubits=4, n_layers=3)),
                        ("qnn_te", QNN_TE_QPINN(n_qubits=4, n_layers=3))):
        torch.manual_seed(42)
        pts = pa.sample_points(problem, 64, 32, 32, seed=1)
        loss, _ = pa.total_loss(problem, model, pts)
        loss.backward()
        grads = [p.grad for p in model.parameters()]
        finite = all(g is not None and torch.isfinite(g).all() for g in grads)
        nonzero = any(g.abs().max() > 0 for g in grads)
        ok &= check(f"{problem}/{name}: backward finito y no nulo", finite
                    and nonzero, f"loss={loss.item():.3e}")
    return ok


def main():
    ok = True
    print("=== 1. Residuos sobre la solucion exacta ===")
    for problem in ("ou", "fisher"):
        ok &= test_residuals(problem)

    print("\n=== 2. Referencia: RK45 vs analitica + truncamiento ===")
    vals = refa.validate_all()
    for k, v in vals.items():
        print(f"  {k:32s} = {v:.6e}")
    ok &= check("fisher: RK45 vs analitica < 1e-4 (truncamiento O(h^2))",
                vals["fisher_rk45_vs_analitica"] < 1e-4)
    ok &= check("ou: RK45 vs analitica < 1e-4 (truncamiento O(h^2))",
                vals["ou_rk45_vs_analitica"] < 1e-4)

    print("\n=== 3. Backprop de la perdida completa ===")
    for problem in ("ou", "fisher"):
        ok &= test_backprop(problem)

    print("\nOK (todo verde)" if ok else "\nFALLA")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
