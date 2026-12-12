"""FNN-TE-QPINN (fase 3): embedding clásico + VQC compartido (Tran et al. 2026).

Arquitectura (§II-C/D y Fig. 2 del paper):
  - Embedding FNN: 2 capas ocultas × 10 neuronas, Tanh → ×π → φ_k ∈ [−π, π].
  - U_enc = ∏_k Ry(φ_k) sobre n qubits.
  - U_var (HEA): bloque inicial RY-RX-RY-RZ por qubit → escalera de CNOT
    (0→1→…→n−1) → L bloques RX-RY-RZ con escalera de CNOT.
  - Salida: ⟨⊗_k Z_k⟩ ∈ [−1, 1].
"""
import pennylane as qml
import torch
from torch import nn


def make_qnode(n_qubits, n_layers):
    """Circuito HEA como QNode torch.

    diff_method="backprop": en default.qubit el circuito se ejecuta con
    operaciones torch puras, así que las derivadas de 2.º orden respecto de
    las entradas (u_t, u_xx con create_graph=True) y ∂L/∂θ fluyen por el
    mismo grafo; parameter-shift no produce un grafo re-diferenciable.
    """
    dev = qml.device("default.qubit", wires=n_qubits)
    observable = qml.PauliZ(0)
    for w in range(1, n_qubits):
        observable = observable @ qml.PauliZ(w)

    @qml.qnode(dev, interface="torch", diff_method="backprop")
    def circuit(phi, theta):
        # phi: (N, n) ángulos del embedding (broadcast sobre los N puntos);
        # theta: (P,) parámetros de U_var, compartidos entre todos los puntos.
        for w in range(n_qubits):
            qml.RY(phi[:, w], wires=w)  # U_enc
        th_init = theta[: 4 * n_qubits].reshape(n_qubits, 4)
        for w in range(n_qubits):
            qml.RY(th_init[w, 0], wires=w)
            qml.RX(th_init[w, 1], wires=w)
            qml.RY(th_init[w, 2], wires=w)
            qml.RZ(th_init[w, 3], wires=w)
        for w in range(n_qubits - 1):
            qml.CNOT(wires=[w, w + 1])
        th_layers = theta[4 * n_qubits:].reshape(n_layers, n_qubits, 3)
        for ell in range(n_layers):
            for w in range(n_qubits):
                qml.RX(th_layers[ell, w, 0], wires=w)
                qml.RY(th_layers[ell, w, 1], wires=w)
                qml.RZ(th_layers[ell, w, 2], wires=w)
            for w in range(n_qubits - 1):
                qml.CNOT(wires=[w, w + 1])
        return qml.expval(observable)

    return circuit


class FNN_TE_QPINN(nn.Module):
    """Embedding clásico (FNN 2×10) + U_var HEA; firma forward(x, t) -> (N,1)."""

    def __init__(self, n_qubits=4, n_layers=3, hidden=10):
        super().__init__()
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.embed = nn.Sequential(
            nn.Linear(2, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, n_qubits),
        )
        # U_var en U(0, 2π), como la inicialización de references/te-qpinns.
        n_var = n_qubits * (4 + 3 * n_layers)
        self.theta = nn.Parameter(torch.rand(n_var) * 2.0 * torch.pi)
        self.qnode = make_qnode(n_qubits, n_layers)

    def forward(self, x, t):
        """(N,1), (N,1) -> (N,1)"""
        # Tanh + ×π tras la última capa: φ_k ∈ [−π, π] (AGENTS.md §3.3).
        phi = torch.pi * torch.tanh(self.embed(torch.cat([x, t], dim=-1)))
        u = self.qnode(phi, self.theta)  # (N,)
        return u.unsqueeze(-1)  # (N, 1)
