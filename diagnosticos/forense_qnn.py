#!/usr/bin/env python
"""B1+A3: forense de los checkpoints oficiales (outputs_previos/outputs).

Para classical / fnn_te / qnn_te (seed 42, n=4, L=3):
  1. Predicción en la rejilla densa 401x101 + estadísticos.
  2. Métricas en 3 convenciones (rel / RMSE-abs / L-inf) vs paper (n=6).
  3. Componentes de pérdida recomputeados en los puntos de entrenamiento.
  4. Diagnóstico de la PDE por diferencias finitas: RMS(u_t), RMS(alpha*u_xx),
     RMS(residuo), frecuencia dominante en x (FFT) y en t (FFT).
  5. Estadísticos del embedding phi_k (FNN y QNN).
  6. Figuras: heatmaps pred/|error| y cortes en t.
Salida: tabla por consola + PNGs en /tmp/opencode/forense/.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

torch.set_default_dtype(torch.float64)

REPO = Path("/home/richard/Work/QPINN-EDP-UN")
sys.path.insert(0, str(REPO))
ART = REPO / "outputs_previos" / "outputs"
OUT = Path("/tmp/opencode/forense")
OUT.mkdir(parents=True, exist_ok=True)

from ClassicalPinn import ClassicalPINN            # noqa: E402
from FNN_TE_QPINN import FNN_TE_QPINN             # noqa: E402
from QNN_TE_QPINN import QNN_TE_QPINN             # noqa: E402
from physics import (sample_boundary, sample_initial,  # noqa: E402
                     sample_interior, total_loss)
from reference_rk45 import ALPHA_1D, solve_heat_1d_rk45  # noqa: E402

import matplotlib                                 # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                   # noqa: E402

PAPER = {  # Tran et al. 2026, 1D, n=6 (tabla reportada)
    "classical": (1.0438e-3, 1.8992e-3),
    "fnn_te": (9.7227e-4, 2.1647e-3),
    "qnn_te": (3.3843e-3, 6.4558e-3),
}

x_eval, t_eval, u_ref = solve_heat_1d_rk45(401, 101, ALPHA_1D)  # (nx,),(nt,),(nt,nx)
X, T = np.meshgrid(x_eval, t_eval, indexing="ij")               # (nx,nt)
ref = np.ascontiguousarray(u_ref.T)                              # (nx,nt)
N = ref.size
dx = x_eval[1] - x_eval[0]
dt = t_eval[1] - t_eval[0]
alpha = ALPHA_1D

# Puntos de entrenamiento (mismas semillas que train.py) para los residuos.
pts = {
    "interior": sample_interior(2000, 42),
    "boundary": sample_boundary(200, 43),
    "initial": sample_initial(200, 44),
}


def load_model(name):
    meta = json.loads((ART / f"{name}_seed42_metrics.json").read_text())
    if name == "classical":
        model = ClassicalPINN()
    elif name == "fnn_te":
        model = FNN_TE_QPINN(n_qubits=meta["n_qubits"], n_layers=meta["n_layers"])
    else:
        model = QNN_TE_QPINN(n_qubits=meta["n_qubits"], n_layers=meta["n_layers"])
    state = torch.load(ART / f"{name}_seed42_ckpt.pt", map_location="cpu",
                       weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model, meta


def predict(model, name):
    xt = torch.as_tensor(X.reshape(-1, 1))
    tt = torch.as_tensor(T.reshape(-1, 1))
    if name == "classical":
        with torch.no_grad():
            u = model(xt, tt)
    else:
        with torch.no_grad():
            u = model(xt, tt)
    return u.reshape(X.shape).numpy()


def phi_stats(model, name):
    """Estadísticos de los ángulos de encoding sobre la rejilla (submuestra)."""
    if name == "classical":
        return None
    idx = np.random.default_rng(0).choice(X.size, 4000, replace=False)
    xt = torch.as_tensor(X.reshape(-1)[idx].reshape(-1, 1))
    tt = torch.as_tensor(T.reshape(-1)[idx].reshape(-1, 1))
    with torch.no_grad():
        if name == "fnn_te":
            phi = torch.pi * torch.tanh(model.embed(torch.cat([xt, tt], -1)))
        else:
            z = model.qnode_emb(xt, tt, model.theta_emb)
            phi = torch.pi * torch.stack(z, dim=-1)
    phi = phi.numpy()
    return phi.std(axis=0), np.abs(np.fft.rfft(phi - phi.mean(0), axis=0)).max(0)


def dominant_mode(arr, axis, spacing):
    """Modo dominante de la FFT (k para sin(k*pi*x) en x; periodos en t)."""
    f = np.fft.rfftfreq(arr.shape[axis], d=spacing)
    amp = np.abs(np.fft.rfft(arr - arr.mean(axis, keepdims=True), axis=axis))
    amp = np.moveaxis(amp, axis, -1)
    k = np.argmax(amp[..., 1:]) + 1
    return f[k]


rows = []
for name in ["classical", "fnn_te", "qnn_te"]:
    model, meta = load_model(name)
    pred = predict(model, name)

    # --- métricas en 3 convenciones ---
    diff = pred - ref
    l2_rel = np.linalg.norm(diff) / np.linalg.norm(ref)
    rmse = np.linalg.norm(diff) / np.sqrt(N)
    l2_abs_norm = np.linalg.norm(diff)          # norma sin normalizar (depende de N)
    linf_abs = np.abs(diff).max()
    linf_rel = linf_abs / np.abs(ref).max()
    corr = np.corrcoef(pred.ravel(), ref.ravel())[0, 1]
    dist_cero = np.linalg.norm(pred) / np.linalg.norm(ref)  # 1.0 si pred=0

    # --- residuo PDE por diferencias finitas sobre la rejilla ---
    u_t = np.gradient(pred, dt, axis=1)
    u_xx = np.gradient(pred, dx, axis=0)
    res = u_t - alpha * u_xx
    interior = (slice(1, -1), slice(1, -1))
    rms_t = np.sqrt(np.mean(u_t[interior] ** 2))
    rms_xx = np.sqrt(np.mean((alpha * u_xx[interior]) ** 2))
    rms_res = np.sqrt(np.mean(res[interior] ** 2))

    # --- frecuencias dominantes ---
    kx = dominant_mode(pred[:, 50], axis=0, spacing=dx) * 2  # modo k de sin(k*pi*x)
    cut = pred[200, :]                                       # x=0
    freq_t = dominant_mode(cut[None, :], axis=1, spacing=dt)
    period_t = np.inf if freq_t == 0 else 1.0 / freq_t

    # --- residuos en los puntos de entrenamiento (autograd, como train.py) ---
    model.train()
    loss, parts = total_loss(model, pts, alpha, 100.0)
    model.eval()
    parts = {k: float(v.detach()) for k, v in parts.items()}

    ph = phi_stats(model, name)
    phi_txt = ("—" if ph is None else
               "std(φ)=" + np.array2string(ph[0], precision=3, suppress_small=True))

    rows.append(dict(name=name, l2_rel=l2_rel, rmse=rmse, l2n=l2_abs_norm,
                     linf=linf_abs, linf_rel=linf_rel, corr=corr,
                     dist_cero=dist_cero, rms_t=rms_t, rms_xx=rms_xx,
                     rms_res=rms_res, kx=kx, period_t=period_t,
                     pde=parts["pde"], bc=parts["bc"], ic=parts["ic"],
                     phi=phi_txt, pred_min=pred.min(), pred_max=pred.max(),
                     pred_rms=np.sqrt(np.mean(pred ** 2))))

    # --- figuras ---
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.8))
    for ax, (img, ttl, cmap) in zip(axes, [
            (pred, "predicción", "viridis"),
            (np.abs(diff), "|error|", "magma"),
            (res, "residuo u_t−αu_xx", "RdBu_r")]):
        vmax = np.abs(img).max() if ttl != "residuo" else np.percentile(np.abs(img), 99)
        im = ax.imshow(img.T, origin="lower", aspect="auto", cmap=cmap,
                       extent=[-1, 1, 0, 1], vmin=-vmax if ttl.startswith("u_") else 0,
                       vmax=vmax)
        ax.set_title(f"{name}: {ttl}")
        ax.set_xlabel("x"); ax.set_ylabel("t")
        fig.colorbar(im, ax=ax, shrink=0.85)
    fig.tight_layout()
    fig.savefig(OUT / f"heat_{name}.png", dpi=130)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(14, 3.6))
    for ax, tv in zip(axes, [0.0, 0.1, 0.5]):
        j = int(round(tv / dt))
        ax.plot(x_eval, ref[:, j], "k-", lw=2, label="RK45")
        ax.plot(x_eval, pred[:, j], "r--", lw=1.6, label="modelo")
        ax.set_title(f"{name}: t={t_eval[j]:.2f}")
        ax.set_xlabel("x"); ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / f"cortes_{name}.png", dpi=130)
    plt.close(fig)

# --- tabla resumen ---
hdr = (f"{'modelo':10s} {'L2_rel':>10s} {'RMSE':>10s} {'Linf':>10s} "
       f"{'corr':>7s} {'|pred|/|ref|':>11s} {'RMS ut':>9s} {'RMS axx':>9s} "
       f"{'RMS res':>9s} {'kx':>4s} {'T_t':>7s}")
print("\n=== B1: forense de predicciones (rejilla 401x101) ===")
print(hdr); print("-" * len(hdr))
for r in rows:
    print(f"{r['name']:10s} {r['l2_rel']:10.4e} {r['rmse']:10.4e} "
          f"{r['linf']:10.4e} {r['corr']:7.3f} {r['dist_cero']:11.3f} "
          f"{r['rms_t']:9.2e} {r['rms_xx']:9.2e} {r['rms_res']:9.2e} "
          f"{r['kx']:4.0f} {r['period_t']:7.3f}")

print("\n=== residuos en puntos de entrenamiento (autograd, lam=100) ===")
print(f"{'modelo':10s} {'pde':>12s} {'bc':>12s} {'ic':>12s} {'100*(bc+ic)':>12s}")
for r in rows:
    print(f"{r['name']:10s} {r['pde']:12.4e} {r['bc']:12.4e} {r['ic']:12.4e} "
          f"{100*(r['bc']+r['ic']):12.4e}")

print("\n=== A3: convenciones de metrica vs paper (n=6) ===")
print(f"{'modelo':10s} {'nuestro L2_rel':>15s} {'RMSE-abs':>12s} "
      f"{'||diff||2':>11s} {'Linf abs':>11s} | {'paper L2':>10s} {'paper Linf':>11s}")
for r in rows:
    pl2, pli = PAPER[r["name"]]
    print(f"{r['name']:10s} {r['l2_rel']:15.4e} {r['rmse']:12.4e} "
          f"{r['l2n']:11.4e} {r['linf']:11.4e} | {pl2:10.4e} {pli:11.4e}")

print("\n=== predicción: rangos y embedding ===")
for r in rows:
    print(f"{r['name']:10s} pred[{r['pred_min']:7.3f},{r['pred_max']:7.3f}] "
          f"rms={r['pred_rms']:.4f}  {r['phi']}")
print(f"\nref rms={np.sqrt(np.mean(ref**2)):.4f}  ref max={np.abs(ref).max():.3f}")
print(f"figuras en {OUT}/")
