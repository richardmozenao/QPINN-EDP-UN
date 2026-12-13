"""QNN-TE-QPINN (fase 4): embedding totalmente cuántico + VQC compartido.

Arquitectura (§II-C "Fully Quantum Embedding (QNN-based)" de Tran et al. 2026):
  - Circuito auxiliar (QNN embedding) con el MISMO nº de qubits n y la misma
    profundidad L que U_var (AGENTS.md §5): codificación de (x, t) + L capas
    RX-RY-RZ con escalera de CNOT → n esperanzas ⟨Z_k⟩.
  - ⟨Z_k⟩ ∈ [−1, 1] se escala a φ_k ∈ [−π, π] (×π): paso que el paper omite,
    AGENTS.md §3.3 lo exige para ángulos de rotación válidos.
  - U_enc = ∏_k Ry(φ_k) y U_var (HEA) idénticos a FNN_TE_QPINN.py: la única
    diferencia entre ambos modelos es el mecanismo de embedding (comparación
    controlada del paper).
  - Salida: ⟨⊗_k Z_k⟩ ∈ [−1, 1].

Codificación de la entrada del circuito auxiliar (`encoding`, 13-dic-2026):
El paper no publica este circuito por dentro; se probaron tres convenciones
con el protocolo B5 (fit de u_exact sin PDE + PDE completo, semilla 42,
n=4, λ=10; ver Obsidian/observaciones.md §8):

  - "berger" (DEFAULT, con evidencia): convención de references/te-qpinns
    (Berger et al. 2025): datos solo en RY, entradas a [-0.95, 0.95], reparto
    por paridad, ángulo Chebyshev 2(w+1)·arccos. fit 2.52e-1 → 1.23e-2 y
    PDE 1.0988 → 5.4635e-2 (**20× en ambas métricas**): primera variante
    que escapa del foso ≈1.17.
  - "base": codificación original de este repo RY(πx) → RZ(πt) una vez
    (fit 2.52e-1, PDE 1.17): queda documentada como la réplica inicial.
  - "tran": Fig. 3 de arXiv:2602.09291 (Tran et al., trabajo previo de los
    mismos autores): RX par / RY impar + re-uploading + t̃ = 2t−1
    (fit 7.09e-2 a n=4 y 7.27e-2 a n=6; no supera a "berger").
"""
import pennylane as qml
import torch
from torch import nn

from FNN_TE_QPINN import make_qnode  # U_var HEA compartido (misma estructura)

ENCODINGS = ("berger", "base", "tran")


def make_embed_qnode(n_qubits, n_layers, encoding="berger"):
    """Circuito auxiliar (embedding cuántico) como QNode torch.

    Mismo n y misma profundidad L que U_var: la comparación con FNN-TE debe
    aislar solo el mecanismo de embedding. diff_method="backprop" por la misma
    razón que en FNN_TE_QPINN.make_qnode (derivadas de 2.º orden respecto de
    las entradas re-diferenciables en default.qubit).
    """
    if encoding not in ENCODINGS:
        raise ValueError(f"encoding desconocido: {encoding!r} (uso: {ENCODINGS})")
    dev = qml.device("default.qubit", wires=n_qubits)

    @qml.qnode(dev, interface="torch", diff_method="backprop")
    def circuit(x, t, theta_emb):
        if encoding == "berger":
            # Convención references/te-qpinns (Berger et al. 2025): datos
            # SIEMPRE en RY (nunca RZ), entradas escaladas a [-0.95, 0.95] y
            # reparto por paridad (pares ← x, impares ← t, como en su
            # allen_cahn.ipynb). El ángulo Chebyshev 2(w+1)·arccos rompe la
            # simetría entre qubits. arccos tiene derivada acotada (≤ 3.2) en
            # ese rango, así que u_xx sigue siendo estable.
            xr = 1.9 * (x[:, 0] + 1.0) / 2.0 - 0.95   # x∈[-1,1] → [-0.95,0.95]
            tr = 1.9 * t[:, 0] - 0.95                  # t∈[0,1]  → [-0.95,0.95]
            for w in range(n_qubits):
                c = xr if w % 2 == 0 else tr
                qml.RY(2.0 * (w + 1) * torch.arccos(c), wires=w)
        elif encoding == "tran":
            # Fig. 3 de arXiv:2602.09291: entradas en [-1,1]² (t̃ = 2t−1),
            # RX en qubits pares / RY en impares, y RE-UPLOADING (los datos se
            # recodifican antes de CADA capa).
            xr = x[:, 0]
            tr = 2.0 * t[:, 0] - 1.0
            for ell in range(n_layers):
                for w in range(n_qubits):
                    if w % 2 == 0:
                        qml.RX(torch.pi * xr, wires=w)
                    else:
                        qml.RY(torch.pi * tr, wires=w)
                for w in range(n_qubits):
                    qml.RX(theta_emb.reshape(n_layers, n_qubits, 3)[ell, w, 0],
                           wires=w)
                    qml.RY(theta_emb.reshape(n_layers, n_qubits, 3)[ell, w, 1],
                           wires=w)
                    qml.RZ(theta_emb.reshape(n_layers, n_qubits, 3)[ell, w, 2],
                           wires=w)
                for w in range(n_qubits - 1):
                    qml.CNOT(wires=[w, w + 1])
            return tuple(qml.expval(qml.PauliZ(w)) for w in range(n_qubits))
        else:  # encoding == "base": codificación original RY(πx) → RZ(πt)
            # (el orden importa: RZ sobre |0⟩ sería fase global y no medible).
            for w in range(n_qubits):
                qml.RY(torch.pi * x[:, 0], wires=w)
                qml.RZ(torch.pi * t[:, 0], wires=w)
        # θ_emb: (P,) parámetros del circuito auxiliar, compartidos entre los
        # N puntos; el resto del circuito es puramente variacional.
        th = theta_emb.reshape(n_layers, n_qubits, 3)
        for ell in range(n_layers):
            for w in range(n_qubits):
                qml.RX(th[ell, w, 0], wires=w)
                qml.RY(th[ell, w, 1], wires=w)
                qml.RZ(th[ell, w, 2], wires=w)
            for w in range(n_qubits - 1):
                qml.CNOT(wires=[w, w + 1])
        # n esperanzas (una por qubit): φ_1..φ_n, como en el paper (§II-C).
        return tuple(qml.expval(qml.PauliZ(w)) for w in range(n_qubits))

    return circuit


class QNN_TE_QPINN(nn.Module):
    """Embedding cuántico (circuito auxiliar) + U_var HEA; firma forward(x, t) -> (N,1)."""

    def __init__(self, n_qubits=4, n_layers=3, encoding="berger"):
        super().__init__()
        if encoding not in ENCODINGS:
            raise ValueError(f"encoding desconocido: {encoding!r} (uso: {ENCODINGS})")
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.encoding = encoding
        # θ_emb: 3 rotaciones por qubit y por capa del circuito auxiliar.
        n_emb = n_qubits * 3 * n_layers
        self.theta_emb = nn.Parameter(torch.rand(n_emb) * 2.0 * torch.pi)
        # U_var en U(0, 2π), como la inicialización de references/te-qpinns.
        n_var = n_qubits * (4 + 3 * n_layers)
        self.theta = nn.Parameter(torch.rand(n_var) * 2.0 * torch.pi)
        self.qnode = make_qnode(n_qubits, n_layers)          # U_var (HEA)
        self.qnode_emb = make_embed_qnode(n_qubits, n_layers,
                                          encoding=encoding)  # QNN embedding

    def forward(self, x, t):
        """(N,1), (N,1) -> (N,1)"""
        z = self.qnode_emb(x, t, self.theta_emb)  # (N, n), cada ⟨Z_k⟩ ∈ [−1, 1]
        # ×π tras medir: φ_k ∈ [−π, π] (AGENTS.md §3.3; el paper lo omite).
        phi = torch.pi * torch.stack(z, dim=-1)
        u = self.qnode(phi, self.theta)  # (N,)
        return u.unsqueeze(-1)  # (N, 1)
