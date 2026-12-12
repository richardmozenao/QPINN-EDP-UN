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
"""
import pennylane as qml
import torch
from torch import nn

from FNN_TE_QPINN import make_qnode  # U_var HEA compartido (misma estructura)


def make_embed_qnode(n_qubits, n_layers):
    """Circuito auxiliar (embedding cuántico) como QNode torch.

    Mismo n y misma profundidad L que U_var: la comparación con FNN-TE debe
    aislar solo el mecanismo de embedding. diff_method="backprop" por la misma
    razón que en FNN_TE_QPINN.make_qnode (derivadas de 2.º orden respecto de
    las entradas re-diferenciables en default.qubit).
    """
    dev = qml.device("default.qubit", wires=n_qubits)

    @qml.qnode(dev, interface="torch", diff_method="backprop")
    def circuit(x, t, theta_emb):
        # Codificación de la entrada: RY(πx) en cada qubit y DESPUÉS RZ(πt)
        # (el orden importa: RZ sobre |0⟩ sería fase global y no medible).
        # Mismo escalado ×π que la salida Tanh del embedding FNN.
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

    def __init__(self, n_qubits=4, n_layers=3):
        super().__init__()
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        # θ_emb: 3 rotaciones por qubit y por capa del circuito auxiliar.
        n_emb = n_qubits * 3 * n_layers
        self.theta_emb = nn.Parameter(torch.rand(n_emb) * 2.0 * torch.pi)
        # U_var en U(0, 2π), como la inicialización de references/te-qpinns.
        n_var = n_qubits * (4 + 3 * n_layers)
        self.theta = nn.Parameter(torch.rand(n_var) * 2.0 * torch.pi)
        self.qnode = make_qnode(n_qubits, n_layers)          # U_var (HEA)
        self.qnode_emb = make_embed_qnode(n_qubits, n_layers)  # QNN embedding

    def forward(self, x, t):
        """(N,1), (N,1) -> (N,1)"""
        z = self.qnode_emb(x, t, self.theta_emb)  # (N, n), cada ⟨Z_k⟩ ∈ [−1, 1]
        # ×π tras medir: φ_k ∈ [−π, π] (AGENTS.md §3.3; el paper lo omite).
        phi = torch.pi * torch.stack(z, dim=-1)
        u = self.qnode(phi, self.theta)  # (N,)
        return u.unsqueeze(-1)  # (N, 1)
