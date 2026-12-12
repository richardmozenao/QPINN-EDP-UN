"""Referencia de la EDP: método de líneas + scipy.integrate.solve_ivp (RK45).

Resuelve  u_t = alpha * u_xx  en x in [-1,1], t in [0,1] con Dirichlet
u(+-1,t)=0 e IC u(x,0)=sin(pi*x). Se expone tambien la solucion analítica
u = exp(-alpha*pi^2*t)*sin(pi*x) para validacion cruzada.

Convenio de formas: u_ref[i, j] = u(t_i, x_j), shape (nt, nx).
"""
import numpy as np
from scipy.integrate import solve_ivp

# Escenario A del paper (AGENTS.md §4)
ALPHA_1D = 0.01 / np.pi


def analytical_solution_1d(x, t, alpha):
    """Solución exacta: u(x,t) = exp(-alpha*pi^2*t)*sin(pi*x)."""
    x = np.asarray(x)
    t = np.asarray(t)
    return np.exp(-alpha * np.pi**2 * t[..., None]) * np.sin(np.pi * x)


def solve_heat_1d_rk45(nx, nt, alpha):
    """Método de líneas: D2 finito (3 puntos) + RK45 adaptativo.

    Devuelve (x, t, u_ref) con x:(nx,), t:(nt,), u_ref:(nt, nx).
    """
    if nx < 3 or nt < 2:
        raise ValueError("nx >= 3 y nt >= 2 requeridos")
    x = np.linspace(-1.0, 1.0, nx)
    t_eval = np.linspace(0.0, 1.0, nt)
    h = x[1] - x[0]

    # Solo nodos interiores son incógnitas; Dirichlet queda exacto en x=+-1.
    u0 = np.sin(np.pi * x)[1:-1]

    def rhs(_, u):
        full = np.zeros(nx)
        full[1:-1] = u
        return alpha * (full[:-2] - 2.0 * full[1:-1] + full[2:]) / h**2

    sol = solve_ivp(rhs, (0.0, 1.0), u0, t_eval=t_eval, method="RK45",
                    rtol=1e-10, atol=1e-12)
    if not sol.success:
        raise RuntimeError(f"RK45 falló: {sol.message}")

    u_full = np.zeros((nx, sol.y.shape[1]))
    u_full[1:-1] = sol.y
    return x, t_eval, u_full.T  # (nt, nx)


def solve_heat_2d_rk45(n, nt, alpha):
    """Reservado para la fase opcional 2D (no implementado en la fase 1+2)."""
    raise NotImplementedError("solve_heat_2d_rk45: fase 2D opcional posterior")


def validate_1d(nx=801, nt=101, alpha=ALPHA_1D):
    """Error máximo |RK45 - analítica| sobre la rejilla (criterio: < 1e-6)."""
    x, t, u_ref = solve_heat_1d_rk45(nx, nt, alpha)
    u_ex = analytical_solution_1d(x, t, alpha)
    return float(np.max(np.abs(u_ref - u_ex)))


if __name__ == "__main__":
    err = validate_1d()
    print(f"RK45 vs analítica (nx=801, nt=101): max|error| = {err:.3e}")
    print("OK (< 1e-6)" if err < 1e-6 else "FALLA (>= 1e-6)")
