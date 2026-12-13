# Celdas para el notebook — figuras A, B y C

Estas celdas están pensadas para **pegarse en `QPINN_calor.ipynb`**, después de
las celdas que definen `ClassicalPINN`, `FNN_TE_QPINN`, `QNN_TE_QPINN` y la
función de referencia. No importan nada del repo: solo `json`, `pathlib`,
`numpy`, `torch` y `matplotlib`, y leen de `outputs*` / escriben en
`outputs_notebook/`.

Los scripts equivalentes del repo son `scripts_figuras/fig07_pares_1d.py` y
`scripts_figuras/fig08_tres_modelos_1d.py`.

## Celda 1 — utilidades

```python
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

torch.set_default_dtype(torch.float64)
FIG_OUT = Path("outputs_notebook") / "figuras"
FIG_OUT.mkdir(parents=True, exist_ok=True)

MODELOS = ("classical", "fnn_te", "qnn_te")
ETIQUETAS = {"classical": "PINN clásico",
             "fnn_te": "FNN-TE-QPINN",
             "qnn_te": "QNN-TE-QPINN"}


def predecir(modelo, x, t):
    """u_pred (nx, nt) sobre la rejilla densa, en float64 y sin gradientes."""
    xt = torch.as_tensor(x).reshape(-1, 1)
    tt = torch.as_tensor(t).reshape(-1, 1)
    X, T = torch.meshgrid(xt[:, 0], tt[:, 0], indexing="ij")
    with torch.no_grad():
        u = modelo(X.reshape(-1, 1), T.reshape(-1, 1))
    return u.reshape(X.shape).numpy()
```

## Celda 2 — figura C: dispersión pareada (λ=30, 16 semillas, `lab`)

```python
def figura_pares(dir_datos="outputs_ruido_lab/lam30", lam=30.0,
                 nombre="fig07_pares_heat_lambda30.png"):
    pares = {}
    for f in sorted(Path(dir_datos).glob("*_metrics.json")):
        m = json.loads(f.read_text())
        if m.get("problem") != "heat" or abs(float(m["lam"]) - lam) > 1e-12:
            continue
        pares.setdefault(int(m["seed"]), {})[m["model"]] = float(m["l2_rel"])
    pares = {s: v for s, v in pares.items()
             if "classical" in v and "fnn_te" in v}
    cl = [v["classical"] for v in pares.values()]
    fn = [v["fnn_te"] for v in pares.values()]
    gana_cl = sum(1 for c, f in zip(cl, fn) if c < f)

    fig, ax = plt.subplots(figsize=(5.2, 5.2))
    lim = [min(cl + fn) * 0.75, max(cl + fn) * 1.35]
    ax.plot(lim, lim, ls="--", lw=1.0, color="0.45", label="empate")
    ax.fill_between(lim, lim, [lim[1]] * 2, color="#C44E25", alpha=0.06)
    ax.fill_between(lim, [lim[0]] * 2, lim, color="#2E6F9E", alpha=0.06)
    ax.scatter(cl, fn, s=42, color="#C44E25", edgecolor="black",
               linewidth=0.5, zorder=3, label=f"pares ({len(pares)} semillas)")
    for s, (c, f) in zip(pares, zip(cl, fn)):
        ax.annotate(str(s), (c, f), fontsize=6.5, xytext=(3, 3),
                    textcoords="offset points", color="0.25")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(lim); ax.set_ylim(lim); ax.set_aspect("equal")
    ax.set_xlabel(r"$L_2$ relativo, PINN clásica")
    ax.set_ylabel(r"$L_2$ relativo, FNN-TE-QPINN")
    ax.grid(True, which="both", ls=":", lw=0.4, color="0.85")
    ax.text(0.03, 0.97, "gana la clásica", transform=ax.transAxes,
            ha="left", va="top", fontsize=9, color="#7A2E14")
    ax.text(0.97, 0.03, "gana la FNN-TE", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=9, color="#1C4A6B")
    ax.set_title(rf"Pares en igualdad de condiciones ($\lambda={lam:.0f}$, "
                 rf"$n=6$, mismas {len(pares)} semillas)"
                 f"\nla clásica gana en {gana_cl} de {len(pares)}", fontsize=10)
    ax.legend(loc="lower right", fontsize=8, framealpha=0.9)
    fig.tight_layout()
    fig.savefig(FIG_OUT / nombre, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"{nombre}: la clásica gana {gana_cl}/{len(pares)}")


figura_pares()
```

## Celda 3 — figuras A y B: los tres modelos

```python
def figura_tres_modelos(artefactos, seed, titulo, nombre):
    """artefactos: {clave: (dir, tag)} con <dir>/<tag>_ckpt.pt, _loss.csv y
    _metrics.json. titulo: pie de la figura."""
    x = np.linspace(-1.0, 1.0, 401)
    t = np.linspace(0.0, 1.0, 101)
    _, _, u_ref_nt = solve_heat_1d_rk45(len(x), len(t), ALPHA)  # referencia
    u_ref = np.ascontiguousarray(u_ref_nt.T)                    # (nx, nt)

    filas = ("Pérdida", "Solución predicha $u(t,x)$", "Error $|u_{ref}-u|$")
    fig, axes = plt.subplots(len(filas), len(MODELOS), figsize=(13.5, 9.6))
    for j, clave in enumerate(MODELOS):
        d, tag = artefactos[clave]
        d = Path(d)
        m = json.loads((d / f"{tag}_metrics.json").read_text())
        if clave == "classical":
            modelo = ClassicalPINN()
        else:
            cls = FNN_TE_QPINN if clave == "fnn_te" else QNN_TE_QPINN
            modelo = cls(n_qubits=int(m["n_qubits"]), n_layers=int(m["n_layers"]))
        modelo.load_state_dict(torch.load(d / f"{tag}_ckpt.pt",
                                          map_location="cpu", weights_only=True))
        modelo.eval()

        u = predecir(modelo, x, t)
        dif = u - u_ref
        l2 = float(np.linalg.norm(dif) / np.linalg.norm(u_ref))
        linf = float(np.abs(dif).max())

        ax = axes[0, j]
        curva = np.loadtxt(d / f"{tag}_loss.csv", delimiter=",", skiprows=1)
        ax.semilogy(curva[:, 1], color="#C44E25", lw=1.4)
        ax.set_title(f"({chr(97 + j)}) {ETIQUETAS[clave]}", fontsize=11)
        ax.set_xlabel("evaluación de la pérdida"); ax.set_ylabel("pérdida")
        ax.grid(True, which="both", ls=":", lw=0.4, color="0.85")
        ax.text(0.97, 0.93, f"$L_2$={l2:.2e}\n$L_\\infty$={linf:.2e}",
                transform=ax.transAxes, ha="right", va="top", fontsize=8.5,
                bbox=dict(fc="white", ec="0.7", lw=0.5, alpha=0.9))

        for fila, campo, cmap, cb in ((1, u, "PuOr_r", "$u$"),
                                      (2, np.abs(dif), "YlOrRd", "$|u_{ref}-u|$")):
            a = axes[fila, j]
            im = a.imshow(campo, origin="lower", aspect="auto", cmap=cmap,
                          extent=[t[0], t[-1], x[0], x[-1]])
            a.set_xlabel("t"); a.set_ylabel("x")
            a.figure.colorbar(im, ax=a, pad=0.02).set_label(cb, fontsize=9)

    for i, texto in enumerate(filas):
        pos = axes[i, 0].get_position()
        fig.text(0.012, (pos.y0 + pos.y1) / 2, texto, rotation=90,
                 va="center", ha="center", fontsize=11)
    fig.tight_layout(rect=(0.045, 0.02, 0.99, 0.96))
    fig.suptitle("Ecuación del calor 1D — " + titulo, fontsize=12)
    fig.savefig(FIG_OUT / nombre, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("escrito", FIG_OUT / nombre)


# Figura A: configuración del paper (n=6, lambda=10, seed 42)
figura_tres_modelos(
    {"classical": ("outputs_sens", "classical_lam10_seed42"),
     "fnn_te": ("outputs_fnn_n6_local", "fnn_te_seed42"),
     "qnn_te": ("outputs_barrido", "qnn_te_n6_seed42")},
    seed=42,
    titulo=r"configuración del paper: $n=6$, $L=3$, $\lambda=10$, semilla 42",
    nombre="fig08_heat_n6_lam10.png")

# Figura B: mejor corrida de cada modelo
figura_tres_modelos(
    {"classical": ("outputs_ruido_lab/lam30", "classical_lam30_seed14"),
     "fnn_te": ("outputs_barrido", "fnn_te_n5_seed42"),
     "qnn_te": ("outputs_barrido", "qnn_te_n5_seed42")},
    seed=42,
    titulo=r"mejor de cada modelo (clásica $\lambda=30$; FNN y QNN $n=5$, $\lambda=10$)",
    nombre="fig09_heat_mejores.png")
```

**Requisito de datos en el notebook:** las figuras A, B y C leen de
`outputs_sens/`, `outputs_barrido/`, `outputs_fnn_n6_local/` y
`outputs_ruido_lab/lam30/`. Conviene que el notebook incluya esos directorios
(solo `*_metrics.json`, `*_loss.csv` y los `ckpt.pt` usados, ~6 MB) y que las
celdas avisen con un `print` si falta alguno, en vez de fallar.
