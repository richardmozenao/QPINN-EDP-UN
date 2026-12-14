"""Residuos, muestreo y solución exacta (torch) de los problemas del aporte
propio (fase 5): Fokker-Planck/Ornstein-Uhlenbeck ("ou") y Fisher-KPP
("fisher"). Pérdida idéntica a physics.py: L = L_PDE + lam*(L_BC + L_IC),
lam = 100.

Fórmulas y fuentes (verificadas contra la literatura, no de memoria):

  ou      d p/dt = theta * d/dx (x p) + D * d2p/dx2 ,  D = sigma^2/2
          p(x,t) gaussiana con media m0*exp(-theta t) y varianza
          v0*exp(-2 theta t) + (D/theta)*(1 - exp(-2 theta t))
          -> "Ornstein-Uhlenbeck process", Wikipedia, seccion
             Fokker-Planck equation representation (cita Risken 1989,
             Gardiner 1985; SDE en Karatzas & Shreve 1991, p. 358).
          Aplicacion en ciencias de la vida: evolucion de fenotipos con
             estabilizante (Martins 1994; Hunt 2007, PNAS).

  fisher  du/dt = D u_xx + r u (1 - u)
          u(x,t) = (1 + exp(a (x - v t)))^{-2},  a = sqrt(r/(6D)),
          v = 5 sqrt(D r/6)
          -> EqWorld "Fisher Equation" (Polyanin & Zaitsev, Handbook of
             Nonlinear Partial Differential Equations, 2004) y Ablowitz &
             Zeppetella, Bull. Math. Biology 41 (1979) 835-840,
             doi:10.1007/BF02462380.  Constantes verificadas numericamente
             (max|R| ~ 1e-16; el enunciado c=5/6 de Wikipedia NO satisface
             la EDP: max|R| = 2.1e-1).
          Aplicacion: dispersion de alelos ventajosos (Fisher 1937).

Ambos dominios se TRUNCAN y se imponen condiciones de Dirichlet
inhomogéneas iguales a la traza de la solucion exacta: por unicidad de la
EDP parabólica semilineal en el dominio acotado, la restriccion de la
solucion de R es la solucion del problema acotado (el error de truncamiento
sobre la referencia es 0; ver edp/aporte_reference.truncation_report para la
masa fuera del dominio).
"""
import math

import torch

# Igual que physics.py (BOUNDARY_SCALE de references/te-qpinns).
LAMBDA_BC_IC = 100.0

# --- Ornstein-Uhlenbeck / Fokker-Planck (mu = 0) ---
OU_THETA = 1.0                     # tasa de revercion a la media
OU_D = 1.0 / math.pi               # D = sigma^2/2  ->  sigma^2 = 2/pi
OU_M0 = 0.5                        # media inicial
OU_V0 = 1.0 / (2.0 * math.pi)      # varianza inicial: pico = 1/sqrt(2*pi*v0) = 1
OU_X_RANGE = (-2.0, 2.0)
OU_T_RANGE = (0.0, 1.0)

# --- Fisher-KPP ---
FISHER_D = 1.0
FISHER_R = 1.0
FISHER_X_RANGE = (-4.0, 4.0)
FISHER_T_RANGE = (0.0, 1.0)
FISHER_A = math.sqrt(FISHER_R / (6.0 * FISHER_D))
FISHER_V = 5.0 * math.sqrt(FISHER_D * FISHER_R / 6.0)


def default_device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def _generator(seed):
    # Muestreo en CPU con generador propio: mismo seed => mismos puntos
    # (mismo criterio que physics.py).
    g = torch.Generator()
    g.manual_seed(seed)
    return g


def sample_interior(n, seed, x_range, t_range, device=None):
    """x ~ U(x_range), t ~ U(t_range); hojas con requires_grad."""
    device = device or default_device()
    g = _generator(seed)
    a, b = x_range
    x = torch.rand(n, 1, generator=g) * (b - a) + a
    t = torch.rand(n, 1, generator=g) * (t_range[1] - t_range[0]) + t_range[0]
    x, t = x.to(device), t.to(device)
    x.requires_grad_(True)
    t.requires_grad_(True)
    return x, t


def sample_boundary(n, seed, x_range, t_range, device=None):
    """x fijo en un extremo del dominio (lado aleatorio), t ~ U(t_range)."""
    device = device or default_device()
    g = _generator(seed)
    left = torch.rand(n, 1, generator=g) < 0.5
    a, b = x_range
    x = torch.where(left, a, b)
    t = torch.rand(n, 1, generator=g) * (t_range[1] - t_range[0]) + t_range[0]
    return x.to(device), t.to(device)


def sample_initial(n, seed, x_range, device=None):
    """t = t_min, x ~ U(x_range)."""
    device = device or default_device()
    g = _generator(seed)
    a, b = x_range
    x = torch.rand(n, 1, generator=g) * (b - a) + a
    t = torch.zeros(n, 1)
    return x.to(device), t.to(device)


def exact_ou(x, t):
    """Gaussiana N(m0 e^{-theta t}, v(t)); traza exacta de IC y BC."""
    m = OU_M0 * torch.exp(-OU_THETA * t)
    v = (OU_V0 * torch.exp(-2.0 * OU_THETA * t)
         + (OU_D / OU_THETA) * (1.0 - torch.exp(-2.0 * OU_THETA * t)))
    return torch.exp(-(x - m) ** 2 / (2.0 * v)) / torch.sqrt(2.0 * torch.pi * v)


def exact_fisher(x, t):
    """Onda viajera u = (1 + exp(a (x - v t)))^{-2}."""
    return (1.0 + torch.exp(FISHER_A * (x - FISHER_V * t))) ** (-2.0)


def _derivatives(u, x, t):
    # create_graph=True: u_xx es de 2.º orden y la perdida se deriva otra vez
    # respecto de los parametros (backprop doble); igual que physics.py.
    ones = torch.ones_like(u)
    u_t = torch.autograd.grad(u, t, ones, create_graph=True)[0]
    u_x = torch.autograd.grad(u, x, ones, create_graph=True)[0]
    u_xx = torch.autograd.grad(u_x, x, ones, create_graph=True)[0]
    return u_t, u_x, u_xx


def pde_residual(problem, u_fn, x, t):
    """ou:    R = p_t - (theta*p + theta*x*p_x + D*p_xx)
    fisher: R = u_t - (D*u_xx + r*u*(1-u))"""
    u = u_fn(x, t)
    u_t, u_x, u_xx = _derivatives(u, x, t)
    if problem == "ou":
        return u_t - (OU_THETA * u + OU_THETA * x * u_x + OU_D * u_xx)
    if problem == "fisher":
        return u_t - (FISHER_D * u_xx + FISHER_R * u * (1.0 - u))
    raise KeyError(f"problema desconocido: {problem}")


def bc_residual(problem, u_fn, x_b, t_b):
    """Dirichlet inhomogéneo: R = u(borde, t) - solucion_exacta(borde, t)."""
    exact = {"ou": exact_ou, "fisher": exact_fisher}[problem]
    return u_fn(x_b, t_b) - exact(x_b, t_b)


def ic_residual(problem, u_fn, x_i):
    """R_IC = u(x, t_min) - solucion_exacta(x, t_min)."""
    exact = {"ou": exact_ou, "fisher": exact_fisher}[problem]
    t0 = torch.zeros_like(x_i)
    return u_fn(x_i, t0) - exact(x_i, t0)


def sample_points(problem, n_interior, n_boundary, n_initial, seed,
                  device=None):
    xr, tr = PROBLEMS[problem]["x_range"], PROBLEMS[problem]["t_range"]
    return {
        "interior": sample_interior(n_interior, seed, xr, tr, device),
        "boundary": sample_boundary(n_boundary, seed + 1, xr, tr, device),
        "initial": sample_initial(n_initial, seed + 2, xr, device),
    }


def total_loss(problem, u_fn, points, lam=LAMBDA_BC_IC):
    """L = L_PDE + lam*(L_BC + L_IC) (medias de cuadrados)."""
    x_i, t_i = points["interior"]
    x_b, t_b = points["boundary"]
    x_0, _ = points["initial"]
    l_pde = torch.mean(pde_residual(problem, u_fn, x_i, t_i) ** 2)
    l_bc = torch.mean(bc_residual(problem, u_fn, x_b, t_b) ** 2)
    l_ic = torch.mean(ic_residual(problem, u_fn, x_0) ** 2)
    loss = l_pde + lam * (l_bc + l_ic)
    return loss, {"loss": loss, "pde": l_pde, "bc": l_bc, "ic": l_ic}


PROBLEMS = {
    "ou": {
        "x_range": OU_X_RANGE,
        "t_range": OU_T_RANGE,
        "exact": exact_ou,
        "params": {"theta": OU_THETA, "D": OU_D, "m0": OU_M0, "v0": OU_V0},
    },
    "fisher": {
        "x_range": FISHER_X_RANGE,
        "t_range": FISHER_T_RANGE,
        "exact": exact_fisher,
        "params": {"D": FISHER_D, "r": FISHER_R, "a": FISHER_A,
                   "v": FISHER_V},
    },
}
