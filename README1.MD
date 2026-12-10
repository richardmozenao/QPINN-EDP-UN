# QPINN-EDP-UN — Notas para agentes (leer primero)

Proyecto de la **clase de computación cuántica (UNAL, 2026)**. Se eligió el **Proyecto 1** del
documento `rubric_proyectos_cuantica_2026.pdf`: replicar *Tran et al., arXiv:2602.14596* —
**QPINN con embedding entrenable para la ecuación del calor** (EDP parabólica).

Estado: solo están los documentos (paper + rúbrica). No hay código todavía.

---

## 1. Contexto de la clase (de la rúbrica)

Ruta de 4 semanas:

| Semana | Entregable |
|---|---|
| 1 | Nota de 1 página: modelo, parámetros y dudas. Criterio: explicar el circuito/Hamiltoniano sin mirar el texto. |
| 2 | Notebook mínimo que corra de principio a fin con **semilla fija** (Qiskit+Aer, PennyLane o Stim). |
| 3 | **Tabla de replicación** (valor reportado vs. obtenido) + análisis de discrepancias. |
| 4 | Aporte propio + notebook final + presentación 10 min + informe corto. |

Evaluación: presentación **25%**, informe final **50%** (paper corto de 6–8 páginas), repositorio
**25%** (debe correr desde cero, semilla fija, README claro). El repo se entrega por **GitHub
Classroom**. El aporte sugerido por el profesor para este proyecto: **cambiar el número de qubits y
medir el efecto en el error**.

Estructura exigida del informe: título+resumen (≤150 palabras), introducción, modelo y métodos,
replicación (tabla reportado/obtenido), aporte propio, discusión, conclusiones, referencias.

> `README1.MD` (este archivo) es para agentes. El README del curso debe ser `README.md` con
> instrucciones de ejecución; GitHub no muestra `README1.MD` como portada del repo.

## 2. Qué hay que replicar

Tres modelos sobre la **ecuación del calor 1D** (y 2D como extensión):

1. **PINN clásica** (baseline): 4 capas ocultas × 50 neuronas.
2. **FNN-TE-QPINN**: embedding clásico — una FNN (2 capas × 10 neuronas, `tanh`) mapea `(x,t)` a los
   ángulos de rotación de un circuito cuántico.
3. **QNN-TE-QPINN**: embedding cuántico — un circuito auxiliar shallow genera esos ángulos.

Comparar error (L2/L∞) y convergencia. Los tres comparten el mismo VQC aguas abajo y la misma pérdida.

## 3. EDP reconstruida (el paper NO la escribe explícita)

El paper dice “1D/2D Heat equation”, `D = 0.01/π` (1D) y `D = 2/π` (2D), pero **no da condición
inicial ni de frontera**. La reconstrucción que reproduce las figuras (alta confianza, verificar al
implementar):

| | 1D | 2D |
|---|---|---|
| Dominio | `x ∈ [-1,1]`, `t ∈ [0,1]` | `x,y ∈ [-1,1]²`, `t ∈ [0,0.1]` |
| EDP | `u_t = (0.01/π) u_xx` | `u_t = (2/π)(u_xx + u_yy)` |
| Frontera | `u(±1,t)=0` | `u=0` en el borde del cuadrado |
| Inicial | `u(x,0)=sin(πx)` | `u(x,y,0)=sin(πx)·sin(πy)` |
| **Solución exacta** | `e^{-0.01π t} sin(πx)` | `e^{-4π t} sin(πx) sin(πy)` |

Por qué: con `D=2/π`, `u=e^{-4πt} sin(πx)sin(πy)` da `0.61, 0.48, 0.29` en `t=0.039, 0.058, 0.097`,
que coincide con los máximos de la Fig. 7. En 1D `e^{-0.01π}≈0.969` → el campo casi no cambia en `t`,
como en la Fig. 4. **Ventaja:** la referencia es analítica; no hace falta RK45 (el paper lo usó, así
que para la tabla se puede reportar también `scipy.integrate.solve_ivp(..., method="RK45")`).

## 4. Arquitectura tal como la describe el paper

- Estado: `|ψ⟩ = U_var(θ_var) · U_enc(x,t; θ_emb) |0⟩^n`.
- `U_enc = ∏_k Ry(φ_k)`, con `φ = Γ(x,t)` generado por la FNN o el circuito auxiliar (rango de
  ángulos `[-π,π]`; en la FNN se garantiza con `tanh` + escalado).
- **VQC (Fig. 2, p. 4)**: HEA. Bloque `RY-RX-RY-RZ` por qubit → escalera de CNOT (0→1→2→…→n-1)
  → bloques `RX-RY-RZ` → CNOT → …; medición de todos los qubits. La Fig. 3 es el circuito de
  embedding (misma plantilla HEA de 4 qubits).
- Observable: `O = ⊗_{i=1}^n σ_z` (producto de Z en todos los qubits) → salida en `[-1,1]`.
- Pérdida: `L = L_PDE + λ_BC L_BC + λ_IC L_IC` (suma de cuadrados de residuales; **λ no reportados**).
- Entrenamiento: PyTorch + **PennyLane**, **L-BFGS** con `strong_wolfe`, 150 “epochs”. Gradientes:
  parameter-shift para `θ_var`; autograd clásico o reglas cuánticas para `θ_emb`.
- Config declarada: **6 qubits** (1D) y **4 qubits** (2D); hasta 8 qubits/20 capas (1D) y 6/15 (2D).
  Datos 2D: 2,500 puntos IC + 9,604 BC + 112,896 interior = **125,000** colocaciones (rejilla
  espacial reducida ×4 → 50×50). Nº de parámetros 2D: PINN 271, FNN-TE-QPINN 8,114, QNN-TE-QPINN 96.
- Hardware de ellos: nodos con H100; en local hay que reducir puntos y usar batching/submuestreo.

## 5. Valores a replicar (paper)

**1D (150 epochs)** — dos conjuntos de números que **no coinciden entre sí**:

| Modelo | Loss total | L2 (texto) | L∞ (texto) | L2 (Fig. 6) | L∞ (Fig. 6) |
|---|---|---|---|---|---|
| PINN | 8.9515e-6 | 1.0438e-3 | 5.2349e-7 | 1.0438e-3 | 1.8992e-3 |
| FNN-TE-QPINN | 4.8670e-6 | 9.7227e-4 | 4.5431e-7 | 9.7227e-4 | 2.1647e-3 |
| QNN-TE-QPINN | 1.3406e-4 | 3.3843e-3 | 5.5036e-6 | 3.3843e-3 | 6.4558e-3 |

**2D**: loss FNN `1.2013e-4` < PINN `3.9738e-3` < QNN `1.6305`; error máx. absoluto a `t=0.485`:
`0.00135 / 0.0576 / 0.054`. Pero la Fig. 9 reporta L2 ≈ `0.71–0.96` y L∞ ≈ `0.53–0.86`, incompatible
con esos máximos (ver §6).

**Objetivo realista**: reproducir el *orden* FNN < PINN < QNN en 1D y errores relativos del orden de
`1e-3`; no perseguir los dígitos exactos.

## 6. Inconsistencias y ambigüedades del paper (decidir y documentar)

1. **Métricas contradictorias**: el texto da `L∞≈5e-7` y la Fig. 6 `2e-3` para el mismo modelo; en 2D
   el error máximo es `1e-3` pero el “L2” es `0.7`. Hay que **definir las métricas** (recomendado:
   `L2rel = ||u-u_ref||₂/||u_ref||₂`, `L∞ = max|u-u_ref|`) y reportarlas explícitamente.
2. **Nº de qubits**: texto dice 6 (1D)/4 (2D), las figuras muestran 4, y luego habla de “hasta 8/20 y
   6/15”. Elegir una config (p. ej. 4 qubits, 3 capas para 1D) y fijarla.
3. **2D evaluado en `t=0.485`** cuando el dominio declarado es `t∈[0,0.1]`. La Fig. 9 muestra campos
   ~1e-3 (solución ya decaída), así que el 2D del paper es poco fiable → usarlo solo como extensión.
4. **No hay IC/BC explícitas** (§3): son una reconstrucción; justificarlo en el informe.
5. **λ_BC, λ_IC, learning rate y muestreo** no se reportan (¿rejilla fija o remuestreo?). Fijar y documentar.
6. **“Epochs” con L-BFGS**: L-BFGS es full-batch; “epoch” ≈ iteración. Reportar iteraciones y tiempo.
7. **Nº de parámetros** (271 para una PINN de 4×50 con 3 entradas) no cuadra; no usar como referencia.
8. El embedding QNN devuelve expectaciones en `[-1,1]`; para usarlas como ángulos hay que **escalarlas
   a `[-π,π]`** (el paper lo omite, igual que hace con `tanh`).
9. Producto de Z en `n` qubits ⇒ señal pequeña y gradientes planos con `n` grande: esperable que QNN
   (más qubits) empeore. Candidato natural de análisis para el aporte propio.

## 7. Notas de implementación (PennyLane + PyTorch)

- Usar `diff_method="backprop"` con `default.qubit` (o `lightning.qubit`): se necesitan derivadas
  **respecto a las entradas** (`u_t, u_x, u_xx`), no solo respecto a parámetros. Con parameter-shift
  puro habría que derivar numéricamente las entradas.
- Construir `u(x,t)` con tensores `requires_grad=True` y usar `torch.autograd.grad` (segundas
  derivadas incluidas). `qml.qnn.TorchLayer` para el bloque cuántico.
- `torch.optim.LBFGS` exige `closure`; alternativa robusta: Adam (unos cientos de pasos) y luego
  L-BFGS sobre un subconjunto. Full-batch de 125k puntos con `t` en 2D es inviable en un portátil.
- Fijar semillas: `torch.manual_seed`, `np.random.seed`, `random.seed`; `shots=None` (analítico) para
  que los resultados sean deterministas y comparables.
- Batch de circuitos: vectorizar con `qml.broadcast`/parámetros por lotes; `lightning.qubit` acelera
  mucho 4–8 qubits.
- Referencia: usar la forma cerrada de §3 (validar contra `solve_ivp` en una malla gruesa).
- Gráficas a replicar: loss vs iteración (Fig. 5/8) y mapas de error (Fig. 6/9); tabla reportado/obtenido.

## 8. Plan sugerido

1. Semana 1: fijar EDP + solución exacta + nota de 1 página (§3 y §4 son la base).
2. Semana 2: PINN clásica 1D en PyTorch (rápida, sin cuántica) → validar pipeline de pérdidas y métricas.
3. Semana 2–3: FNN-TE-QPINN y QNN-TE-QPINN con `n=4`, 3 capas, 1D; tabla comparativa.
4. Semana 3: barrido `n ∈ {2,3,4,6}` (aporte del profesor) + (opcional) 2D reducido.
5. Semana 4: aporte propio (p. ej. observable `Z` simple vs producto, ruido depolarizante, o
   re-uploading) + notebook final + README.md con instrucciones + presentación.

## 9. Archivos y referencias

- `2602.14596v1.pdf` — paper (8 págs.). Fig. 2–3 circuitos (p. 4); Figs. 4–6 resultados 1D; Figs. 7–9 2D.
- `paper.txt` — texto extraído para `grep` (regenerar: `pdftotext -layout 2602.14596v1.pdf paper.txt`).
- `rubric_proyectos_cuantica_2026.pdf` — rúbrica y lista de los 10 proyectos.
- Paper relacionado del mismo grupo (base del framework): *A trainable-embedding quantum PINN
  framework for multi-species reaction-diffusion systems*, arXiv:2602.09291.
- DQC originales: Kyriienko, Paine, Elfving, *Solving nonlinear differential equations with
  differentiable quantum circuits*, PRA 103, 052416 (2021), arXiv:2011.10395.
- PennyLane `qml.qnn.TorchLayer`:
  https://docs.pennylane.ai/en/stable/code/api/pennylane.qnn.TorchLayer.html
- No se encontró código público de los autores (arXiv v1, feb. 2026); la replicación es desde cero.

## 10. Plan propuesto (queda ~1 semana) — *propuesta, no decidida*

Objetivo doble: cumplir la réplica (peso alto) y un aporte con sabor biológico.

| Día | Trabajo |
|---|---|
| 0 | Cerrar alcance (1D; 2D fuera), esqueleto del repo, nota de 1 página (semana 1). |
| 1 | PINN clásica calor 1D + referencia analítica + métricas + loss vs iteración. |
| 2 | FNN-TE-QPINN y QNN-TE-QPINN (4 qubits, 3 capas, 2–5k puntos, L-BFGS 150). Tabla de réplica. |
| 3 | 3 semillas, barrido `n ∈ {2,3,4,6}`, ablación `⊗Z` vs `Z₀` (cubre la sugerencia del profesor). |
| 4 | Fisher–KPP (`u_t = D u_xx + ρu(1−u)`) + solución exacta + BC/IC exactas + PINN clásica. |
| 5 | Los 3 modelos en Fisher–KPP; velocidad de frente vs `2√(ρD)`, sensibilidad `D, ρ`. |
| 6 | Informe 6–8 págs, slides, `README.md` con comandos, smoke test en entorno limpio. |
| 7 | Buffer + ensayo + entrega. |

Aporte candidato (elegir uno; A es el de menor riesgo):

- **A. Invasión tumoral / Fisher–KPP (recomendado)**: misma EDP parabólica + término logístico;
  solución exacta `u=(1+e^{k(x-vt)})^{-2}`, `k=√(ρ/6D)`, `v=5√(ρD/6)` (verificada numéricamente).
  Métricas biológicas: posición del frente, velocidad medida vs teoría, sensibilidad a `D,ρ`.
  Respaldo: los autores ya publicaron el marco TE-QPINN para reacción–difusión (arXiv:2602.09291).
- **B. Penetración de binder/fármaco en tejido** (`u_t = D u_xx − k_on u(B−b)`, `b_t = …`): muy
  alineado con la línea de binders del autor del repo, pero sin solución exacta y con 2 campos.
- **C. Genómica de poblaciones** (difusión de Kimura/Wright–Fisher): coeficientes variables, sin
  referencia exacta; riesgo alto para 1 semana.

Regla de recorte: si falta tiempo, se sacrifica el barrido de qubits antes que la tabla de réplica;
plan B del aporte = barrido de qubits + discusión citando arXiv:2602.09291.
