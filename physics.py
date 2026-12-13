"""Dominio, puntos de colocación y residuos de la ecuación del calor 1D.

Pérdida: L = L_PDE + lam*(L_BC + L_IC) con lam = 100 (BOUNDARY_SCALE de
references/te-qpinns; el paper no reporta λ, ver Obsidian/plan.md).
"""
import math

import torch

X_RANGE = (-1.0, 1.0)
T_RANGE = (0.0, 1.0)
LAMBDA_BC_IC = 100.0


def default_device():
    """CPU canónico; CUDA solo si está disponible (rúbrica: reproducibilidad)."""
    return "cuda" if torch.cuda.is_available() else "cpu"


def _generator(seed):
    # Muestreo en CPU con generador propio: mismo seed ⇒ mismos puntos,
    # independientemente del dispositivo de cómputo.
    g = torch.Generator()
    g.manual_seed(seed)
    return g


def sample_interior(n, seed, device=None):
    """x ~ U(-1,1), t ~ U(0,1); hojas con requires_grad para los residuos."""
    device = device or default_device()
    g = _generator(seed)
    x = torch.rand(n, 1, generator=g) * 2.0 - 1.0
    t = torch.rand(n, 1, generator=g)
    x, t = x.to(device), t.to(device)
    x.requires_grad_(True)
    t.requires_grad_(True)
    return x, t


def sample_boundary(n, seed, device=None):
    """x fijo en +-1 (lado aleatorio), t ~ U(0,1)."""
    device = device or default_device()
    g = _generator(seed)
    left = torch.rand(n, 1, generator=g) < 0.5
    x = torch.where(left, -1.0, 1.0)
    t = torch.rand(n, 1, generator=g)
    return x.to(device), t.to(device)


def sample_initial(n, seed, device=None):
    """t = 0, x ~ U(-1,1)."""
    device = device or default_device()
    g = _generator(seed)
    x = torch.rand(n, 1, generator=g) * 2.0 - 1.0
    t = torch.zeros(n, 1)
    return x.to(device), t.to(device)


def exact_solution_1d(x, t, alpha):
    """Solución exacta (torch) para testear que los residuos dan ~0."""
    return torch.exp(-alpha * torch.pi**2 * t) * torch.sin(torch.pi * x)


def pde_residual(u_fn, x, t, alpha):
    """R_PDE = u_t - alpha*u_xx.

    x y t deben ser hojas con requires_grad=True; create_graph=True porque
    u_xx es una derivada de 2.º orden y la pérdida se deriva otra vez
    respecto de los parámetros del modelo (backprop doble).
    """
    u = u_fn(x, t)
    ones = torch.ones_like(u)
    u_t = torch.autograd.grad(u, t, ones, create_graph=True)[0]
    u_x = torch.autograd.grad(u, x, ones, create_graph=True)[0]
    u_xx = torch.autograd.grad(u_x, x, ones, create_graph=True)[0]
    return u_t - alpha * u_xx


def bc_residual(u_fn, x_b, t_b):
    """Dirichlet homogéneo: R_BC = u(+-1, t)."""
    return u_fn(x_b, t_b)


def ic_residual(u_fn, x_i):
    """R_IC = u(x, 0) - sin(pi*x)."""
    return u_fn(x_i, torch.zeros_like(x_i)) - torch.sin(torch.pi * x_i)


def mse(residual):
    return torch.mean(residual**2)


def total_loss(u_fn, points, alpha, lam=LAMBDA_BC_IC):
    """L = L_PDE + lam*(L_BC + L_IC) (medias de cuadrados)."""
    x_i, t_i = points["interior"]
    x_b, t_b = points["boundary"]
    x_0, _ = points["initial"]
    l_pde = mse(pde_residual(u_fn, x_i, t_i, alpha))
    l_bc = mse(bc_residual(u_fn, x_b, t_b))
    l_ic = mse(ic_residual(u_fn, x_0))
    loss = l_pde + lam * (l_bc + l_ic)
    return loss, {"loss": loss, "pde": l_pde, "bc": l_bc, "ic": l_ic}


def total_loss_chunked(u_fn, points, alpha, lam=LAMBDA_BC_IC, chunks=4,
                       backward=True):
    """Igual que total_loss, pero la parte PDE se evalúa en `chunks` trozos.

    Cada trozo acumula su contribución y hace backward de inmediato, con lo
    que su grafo (u, u_t, u_x, u_xx con create_graph=True → el estado del
    circuito por compuerta en backprop) se libera al instante: el pico de
    memoria cae ≈ ÷ chunks. Sin esto, qnn n≥7 o fnn n≥8 necesitan ~7.5 GB
    en batch completo y revientan una GPU de 8 GB.

    Las medias ponderadas de los trozos suman la media global: misma pérdida
    y mismos gradientes que total_loss hasta redondeo FP (~1e-16 por orden de
    suma distinto), despreciable frente al ruido de entorno ya documentado.

    backward=True (closure de L-BFGS) acumula gradiente en los parámetros;
    backward=False (evaluación por paso) solo devuelve valores, liberando
    cada trozo con detach.
    """
    x_i, t_i = points["interior"]
    n = x_i.shape[0]
    paso = math.ceil(n / chunks)
    l_pde = torch.zeros((), device=x_i.device)
    for s in range(0, n, paso):
        e = min(s + paso, n)
        lc = mse(pde_residual(u_fn, x_i[s:e], t_i[s:e], alpha)) * ((e - s) / n)
        if backward:
            lc.backward()  # libera el grafo de este trozo
        l_pde = l_pde + lc.detach()
    x_b, t_b = points["boundary"]
    x_0, _ = points["initial"]
    l_bc = mse(bc_residual(u_fn, x_b, t_b))
    l_ic = mse(ic_residual(u_fn, x_0))
    loss = l_pde + lam * (l_bc + l_ic)
    if backward:
        loss.backward()  # solo BC/IC (l_pde ya está detached); grafo pequeño
    return loss, {"loss": loss, "pde": l_pde, "bc": l_bc, "ic": l_ic}


if __name__ == "__main__":
    # Test: los residuos sobre la solución exacta deben ser ~0 (autograd bien cableado).
    torch.set_default_dtype(torch.float64)
    alpha = 0.01 / torch.pi
    points = {
        "interior": sample_interior(1000, seed=0),
        "boundary": sample_boundary(500, seed=1),
        "initial": sample_initial(500, seed=2),
    }
    u_exact = lambda x, t: exact_solution_1d(x, t, alpha)
    r_pde = pde_residual(u_exact, *points["interior"], alpha)
    r_bc = bc_residual(u_exact, *points["boundary"])
    r_ic = ic_residual(u_exact, points["initial"][0])
    loss, _ = total_loss(u_exact, points, alpha)
    print(f"max|R_PDE| = {r_pde.abs().max():.3e}")
    print(f"max|R_BC|  = {r_bc.abs().max():.3e}")
    print(f"max|R_IC|  = {r_ic.abs().max():.3e}")
    print(f"L (exacta) = {loss.item():.3e}")
    ok = max(r_pde.abs().max(), r_bc.abs().max(), r_ic.abs().max()) < 1e-12
    print("OK (< 1e-12)" if ok else "FALLA (>= 1e-12)")
