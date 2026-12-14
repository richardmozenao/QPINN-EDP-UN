"""Referencia (numpy) de los problemas del aporte: solucion exacta en la
rejilla densa de evaluacion, cuantificacion del truncamiento de dominio y
cruce independiente con RK45 (metodo de lineas, mismo esquema que
edp/heat_reference.py).

Convenio de formas identico a edp/heat_reference.py: u_ref[i, j] = u(t_i, x_j),
shape (nt, nx).
"""
import sys
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import erf

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:  # permite ejecutar el archivo directamente
    sys.path.insert(0, str(REPO))

from edp.aporte_edp import (FISHER_A, FISHER_D, FISHER_R, FISHER_T_RANGE,
                            FISHER_V, FISHER_X_RANGE, OU_D, OU_M0, OU_THETA,
                            OU_T_RANGE, OU_V0, OU_X_RANGE)


def exact_ou_grid(x, t):
    """Gaussiana con media y varianza dependientes del t. Devuelve (nt, nx)."""
    x = np.asarray(x)
    t = np.asarray(t)
    m = OU_M0 * np.exp(-OU_THETA * t)
    v = (OU_V0 * np.exp(-2.0 * OU_THETA * t)
         + (OU_D / OU_THETA) * (1.0 - np.exp(-2.0 * OU_THETA * t)))
    return (np.exp(-(x[None, :] - m[:, None]) ** 2 / (2.0 * v[:, None]))
            / np.sqrt(2.0 * np.pi * v[:, None]))


def exact_fisher_grid(x, t):
    """Onda viajera (1 + exp(a (x - v t)))^{-2}. Devuelve (nt, nx)."""
    x = np.asarray(x)
    t = np.asarray(t)
    z = x[None, :] - FISHER_V * t[:, None]
    return (1.0 + np.exp(FISHER_A * z)) ** (-2.0)


GRIDS = {"ou": exact_ou_grid, "fisher": exact_fisher_grid}


def truncation_report():
    """Error que introduce truncar la solucion de R a un dominio finito.

    ou:    masa de probabilidad fuera de [-2, 2] (maximo sobre t) y valor de
           la traza en el borde; la referencia usa Dirichlet = traza exacta,
           asi que el error sobre la referencia es 0 (unicidad).
    fisher: valores que impondrian las condiciones "naturales" u(-4)=1,
           u(4)=0 frente a la traza exacta (maximo sobre t).
    """
    t = np.linspace(0.0, 1.0, 1001)
    m = OU_M0 * np.exp(-OU_THETA * t)
    v = (OU_V0 * np.exp(-2.0 * OU_THETA * t)
         + (OU_D / OU_THETA) * (1.0 - np.exp(-2.0 * OU_THETA * t)))
    s = np.sqrt(v)
    L = max(abs(OU_X_RANGE[0]), abs(OU_X_RANGE[1]))
    tail = (0.5 * (1.0 + erf((-L - m) / (np.sqrt(2.0) * s)))
            + 0.5 * (1.0 - erf((L - m) / (np.sqrt(2.0) * s))))
    bc_edge = np.exp(-(L - m) ** 2 / (2.0 * v)) / np.sqrt(2.0 * np.pi * v)

    xf = np.linspace(FISHER_X_RANGE[0], FISHER_X_RANGE[1], 401)
    uf = exact_fisher_grid(xf, t)
    return {
        "ou_mass_outside_max": float(tail.max()),
        "ou_mass_outside_t0": float(tail[0]),
        "ou_bc_abs_value_max": float(bc_edge.max()),
        "fisher_vs_homogeneous_bc_max": float(
            max(1.0 - uf[:, 0].min(), uf[:, -1].max())),
        "fisher_bc_left_min": float(uf[:, 0].min()),
        "fisher_bc_left_max": float(uf[:, 0].max()),
        "fisher_bc_right_min": float(uf[:, -1].min()),
        "fisher_bc_right_max": float(uf[:, -1].max()),
    }


def _rk45_mol(grid_fn, x_range, t_range, rhs_extra, nx, nt):
    """Metodo de lineas + RK45 con Dirichlet = traza exacta en ambos bordes.

    rhs_extra(u_interior, x_interior, u_full, x_full) devuelve el termino
    no difusivo (0 para la parte lineal del laplaciano).
    """
    x = np.linspace(x_range[0], x_range[1], nx)
    t_eval = np.linspace(t_range[0], t_range[1], nt)
    h = x[1] - x[0]
    u_exact = grid_fn(x, t_eval)                    # (nt, nx)
    u0 = u_exact[0, 1:-1]

    def rhs(tt, u):
        full = np.empty(nx)
        edge = grid_fn(x, np.array([tt]))[0]        # traza exacta en los bordes
        full[0], full[-1] = edge[0], edge[-1]
        full[1:-1] = u
        lap = (full[:-2] - 2.0 * full[1:-1] + full[2:]) / h ** 2
        return lap + rhs_extra(u, x[1:-1], full, x)

    sol = solve_ivp(rhs, (t_range[0], t_range[1]), u0, t_eval=t_eval,
                    method="RK45", rtol=1e-10, atol=1e-12)
    if not sol.success:
        raise RuntimeError(f"RK45 fallo: {sol.message}")
    u_num = u_exact.copy()
    u_num[:, 1:-1] = sol.y.T
    return x, t_eval, u_num, u_exact


def validate_fisher_rk45(nx=801, nt=101):
    """|RK45 - analitica| para Fisher-KPP con D = 1: u_t = u_xx + r u (1-u).

    rhs = lap + extra, asi que extra aporta el termino de reaccion.
    """
    def extra(u, xi, full, x):
        return FISHER_R * u * (1.0 - u)

    _, _, u_num, u_ex = _rk45_mol(exact_fisher_grid, FISHER_X_RANGE,
                                  FISHER_T_RANGE, extra, nx, nt)
    return float(np.max(np.abs(u_num - u_ex)))


def validate_ou_rk45(nx=801, nt=101):
    """|RK45 - analitica| para Fokker-Planck/OU (theta, D, m0, v0).

    rhs = lap + extra con lap ~ p_xx: extra aporta theta*p + theta*x*p_x
    mas la correccion (D-1)*lap para que el coeficiente total sea D.
    """
    def extra(u, xi, full, x):
        h = x[1] - x[0]
        lap = (full[:-2] - 2.0 * full[1:-1] + full[2:]) / h ** 2
        px = (full[2:] - full[:-2]) / (2.0 * h)
        return (OU_THETA * u + OU_THETA * xi * px) + (OU_D - 1.0) * lap
    _, _, u_num, u_ex = _rk45_mol(exact_ou_grid, OU_X_RANGE, OU_T_RANGE,
                                  extra, nx, nt)
    return float(np.max(np.abs(u_num - u_ex)))


def validate_all():
    return {
        "fisher_rk45_vs_analitica": validate_fisher_rk45(),
        "ou_rk45_vs_analitica": validate_ou_rk45(),
        **truncation_report(),
    }


if __name__ == "__main__":
    for k, v in validate_all().items():
        print(f"{k:32s} = {v:.3e}")
