# Plan de trabajo — QPINN-EDP-UN

Proyecto de clase (UNAL, 2026): replicar *Tran et al., arXiv:2602.14596* (TE-QPINNs para la
ecuación del calor 1D/2D). Rúbrica y entregables en `rubrica.md`. Reglas de implementación en
`../AGENTS.md` (leerlo primero).

**Regla transversal:** en cada etapa se testea y se buscan resultados similares o equivalentes a
los del paper (`Tran et al. (2026).md`), basándose en el código existente en `references/`.

---

## Fases 1+2 (fusionadas) — PINN clásica 1D de punta a punta

**Objetivo:** infraestructura + baseline clásico funcionando contra la referencia, con métricas y
timing medido en CPU (equipo local).

### Decisiones ya tomadas (no reabrir sin motivo)

| Decisión | Valor | Fundamento |
|---|---|---|
| Python | **3.12** | Compatibilidad con Google Colab (no 3.14 del sistema). |
| Entorno | `uv venv .venv` | `uv` ya instalado; `.venv/` ya está en `.gitignore`. |
| λ_BC, λ_IC | **100.0** (λ_PDE = 1.0) | El paper no reporta valores; los scripts de `references/te-qpinns` usan `BOUNDARY_SCALE = 10e1` = 100 en todos sus ejemplos (ODE, Burgers, Poisson, LidDrivenCavity, SingleQubit). |
| Pérdida | **media** de cuadrados (no suma como el paper) | Igual que los scripts de referencia; así λ no depende del nº de puntos de colocación. |
| Muestreo | aleatorio **fijo con semilla** | Reproducibilidad; el paper no aclara si remuestrea. |
| Métricas | `L2_rel = ‖u−u_ref‖₂/‖u_ref‖₂`, `L∞ = max|u−u_ref|`, evaluadas en **rejilla densa separada** del entrenamiento | El paper es ambiguo en métricas; definimos las nuestras y las reportamos explícitamente. |
| Hardware | **CPU primero** (i5-1245U, sin GPU); 3070 vía `ssh omarchy` solo para corridas pesadas si amerita | Reproducibilidad (rúbrica): el repo debe correr en máquinas sin GPU. Paper: nodo con 4×H100 NVL. Ver `../AGENTS.md` §7. |

### Tareas

1. **Entorno** — `uv venv .venv --python 3.12` + `requirements.txt` en la raíz (torch con CUDA,
   pennylane, scipy, matplotlib, numpy). Verificar `torch.cuda.is_available() == True`.
2. **`reference_rk45.py`** — método de líneas + `scipy.integrate.solve_ivp(..., method="RK45")`
   para `u_t = α u_xx`, `x∈[-1,1]`, `t∈[0,1]`, `α=0.01/π`, IC `sin(πx)`, BC `u(±1,t)=0`;
   más la solución analítica `u = e^{−απ²t} sin(πx)` para validación cruzada.
   *Test: RK45 vs analítica, error < 1e-6.* (2D: firma + stub para la fase opcional.)
3. **`physics.py`** — dominio, samplers de colocación (interior, frontera `x=±1`, inicial `t=0`)
   fijos con semilla, residuos `R_PDE = u_t − α u_xx`, `R_BC`, `R_IC` vía
   `torch.autograd.grad(..., create_graph=True)`, pérdida `100·(L_BC + L_IC) + L_PDE`.
   *Test: residuos ≈ 0 evaluados sobre la solución exacta.*
4. **`ClassicalPinn.py`** — solo `ClassicalPINN` (los demás viven en `FNN_TE_QPINN.py` y
   `QNN_TE_QPINN.py`, fases 3–4): MLP **4 capas ocultas ×
   50 neuronas**, `Tanh`, interfaz `forward(x, t) -> (N, 1)`.
5. **`train.py`** — CLI (`--dim 1 --model classical --epochs 150`), `float64`, semillas
   (`torch`/`numpy`/`random`), `torch.optim.LBFGS(lr=1.0, line_search_fn="strong_wolfe")` con
   `closure()`, registro de loss por iteración (estilo Fig. 5 del paper), métricas en rejilla
   densa, artefactos en `outputs/` (curva de loss, tabla de métricas, tiempo, it/s).

### Criterios de aceptación

1. Corre de cero en entorno limpio, reproducible con semilla fija.
2. Referencia RK45 validada contra la analítica (< 1e-6).
3. Residuos ≈ 0 sobre la solución exacta (el grafo de autograd está bien construido).
4. 150 iteraciones L-BFGS completas, reportando loss final + `L2_rel` + `L∞`.
5. **Timing medido en CPU** (s/iteración) → con ese número se dimensiona la Fase 3
   (2–5k puntos, 4 qubits, 3 capas) y se decide si entran el barrido de qubits y el 2D.

---

## Fase 3 — FNN-TE-QPINN (embedding clásico)

- FNN 2×10 neuronas `Tanh` → ×π → ángulos `φ_k ∈ [−π,π]` → `U_enc = ∏ Ry(φ_k)` → VQC HEA
  (`AGENTS.md` §5) → `⟨⊗Z⟩`.
- Misma pérdida, mismo optimizador, mismos puntos de colocación que la PINN clásica
  (comparación controlada, como en el paper).
- Base de código: `references/te-qpinns/SingleQubitQPINN/*.py` (patrón `qml.qnode(interface=
  "torch")` + FNN embedding).
- **Test:** convergencia de loss con `diff_method="backprop"`/`default.qubit` y gradientes de
  2.ª orden respecto a las entradas.

## Fase 4 — QNN-TE-QPINN (embedding cuántico)

- Circuito auxiliar con el mismo nº de qubits/capas que `U_var` genera `φ_k` (esperaciones en
  `[−1,1]` → escalar a `[−π,π]`, paso que el paper omite).
- Tabla comparativa: PINN vs FNN-TE vs QNN-TE (loss, `L2_rel`, `L∞`, nº de parámetros, tiempo).

## Fase 5 — Réplica + aporte propio

- **Réplica:** tabla valor reportado vs obtenido + análisis de discrepancias (objetivo: el
  **orden** FNN < PINN < QNN y errores ~1e-3, no los dígitos exactos).
- **Aporte:** barrido `n ∈ {2,3,4,6}` (sugerencia del profesor) y/o un segundo benchmark —otra
  EDP con aplicaciones en ciencias de la vida (genómica, oncología, farmacogenómica)— ver
  `../AGENTS.md` §8.
- **Recorte por tiempo:** primero cae el barrido de qubits y el 2D; **nunca** la tabla de
  replicación 1D.

  aporte propio:
  Temas:
    1. Ornstein-Uhlenbeck (caso de Fokker-Planck con deriva lineal)
    2. Fisher-KPP (reacción-difusión logística)

    Tarea: investiga cada tema, propón un plan rápido de implementación (ecuación, dominio, condiciones iniciales y de contorno, solución de referencia, métricas, parámetros que mantengan la amplitud en [0,1] o escalable), impleméntalo sobre mi pipeline existente y evalúalo.

    Reglas:
    - Valida el residuo con una prueba unitaria antes de entrenar.
    - Verifica cada fórmula y cita contra fuentes; no asumas nada de memoria.
    - Reporta resultados tal cual salgan, incluyendo los fallos, y distingue entre límite del código, del optimizador y del circuito.

---

## Fase 5b — Réplica + informe (PLAN; NO iniciar sin visto bueno del usuario)

> Instrucción del usuario (12-dic-2026): dejar el plan escrito aquí, **no empezar**
> hasta su confirmación.

1. **Tabla de replicación 1D** (entregable de semana 3, `rubrica.md`): valor reportado
   vs obtenido para PINN / FNN-TE / QNN-TE.
   - Paper (Fig. 6 y texto, `Tran et al. (2026).md`): L2 `1.0438e-3` / `9.7227e-4` /
     `3.3843e-3`; L∞ `1.8992e-3` / `2.1647e-3` / `6.4558e-3`; loss 1D
     `8.9515e-6` / `4.8670e-6` / `1.3406e-4`.
   - Nuestros (`outputs/comparison.csv`): L2 `1.55e-3` / `1.82e-3` / `1.17`;
     loss `3.88e-5` / `3.02e-5` / `1.92`.
   - Análisis de discrepancias: orden de los modelos, magnitudes, configuración
     (6 qubits en el paper vs 4 nuestros), definición de métricas.
2. **Informe** (`latex/main.tex` — ya trae título, resumen stub y la tabla de
   configuración experimental): completar secciones — marco teórico; métodos
   (tablas de hardware/tiempos desde `Obsidian/tiempos-hardware.md`); replicación
   (ítem 1); aporte (Fisher-KPP como oficial + OU como apéndice, material de
   `Obsidian/investigacion-aporte.md`); discusión (límites código/optimizador/
   circuito, sensibilidad al nº de hilos, nota GPU); conclusiones; referencias.
3. **README final**: tabla de estado completa + cómo correr desde cero en CPU
   (GPU opcional con `--device cuda`).
4. **Opcional (primero que se recorta si falta tiempo):** corrida a 6 qubits
   (configuración del paper) y/o barrido `n ∈ {2,3,4,6}`.

---

## Estado

- [x] Fase 1+2 documentada (este archivo)
- [x] Fase 1+2: entorno + `reference_rk45.py` + `physics.py` + `ClassicalPinn.py` + `train.py`
  — ✅ los 5 criterios cumplidos (RK45 vs analítica 1.57e-7; residuos ≈0; 150 iter L-BFGS;
  loss final 3.88e-5, **L2_rel 1.55e-3**, L∞ 3.02e-3; reproducible byte a byte con semilla 42;
  timing CPU **0.748 s/iter** con 2400 puntos → 2000–5000 pts ≈ 75–155 s/corrida)
- [x] Fase 3: FNN-TE-QPINN — ✅ 5 criterios (gradientes OK, reproducible byte a byte, 150 iters:
  loss 3.02e-5, L2_rel 1.82e-3, L∞ 3.06e-3, 236 params, 9.14 s/iter = 12.2× la clásica).
  ⚠️ El orden del paper (FNN mejor que clásica en error) **no se reprodujo** con 1 semilla:
  gana en loss (−22%) pero es +17% peor en L2_rel → empate técnico, revisar con más semillas.
  Escalado medido: n=2 → 1.76, n=3 → 3.53, n=4 → 9.19, n=6 → 44.8 s/iter.
- [x] Fase 4: QNN-TE-QPINN — ✅ 5 criterios (gradientes 8/8, `∂L/∂θ_emb`=25.2 sin ceros;
  reproducible byte a byte; 150 iters: loss **1.917**, L2_rel **1.173**, L∞ 1.927, 88 params,
  9.69 s/iter = 12.9×). **Orden del paper reproducido:** QNN la peor de las tres
  (paper: FNN<PINN<QNN ↔ nosotros: 3.02e-5 < 3.88e-5 < 1.92). FNN vs PINN en L2 sigue en
  empate. Diagnóstico: mínimo local — cumple IC pero decae lineal en t (cruza cero en t=0.5)
  en vez del exponencial tasa απ²=0.031. Barrido `n∈{2,3,4,6}`×3 semillas×3 modelos
  ≈ 15–21 h CPU (parcial `n∈{2,3,4}` ≈ 6 h).
- [x] Fase 5a: aporte propio (OU + Fisher-KPP) — ✅ subagente (reporte completo con citas):
  residuo ≈0 **antes** de entrenar (OU 5.55e-16, Fisher 1.94e-16); fórmulas verificadas
  contra fuentes (hallazgo: typo en Wikipedia — `c=5/6` de Fisher no cumple la EDP,
  max|R|=2.08e-1; nuestras constantes `a=√(r/6D)`, `v=5√(Dr/6)` → max|R|=1.9e-16).
  Resultados 150 iters, seed 42, 2400 pts, λ=100 (`outputs_aporte/{ou,fisher}_comparison.csv`):
  - **OU:** classical 6.34e-4 < **fnn_te 5.42e-4** < qnn_te 0.837 → **orden exacto del paper**
  - **Fisher:** **classical 3.30e-4** ≈ fnn_te 3.52e-4 << qnn_te 0.544 → mismo patrón que el calor
  - Cuánticos corrieron en **omarchy GPU** (`device: cuda`, 4.7–8.9 s/iter, 4 en paralelo
    ~23 min); clásicas en local ~2 min. A/B con `train.py` de git: byte-idéntico → la
    integración `--problem` no altera la ruta `heat`.
  - Diagnóstico QNN (no código/optimizador): 92–98% de la loss = BC+IC; el embedding
    cuántico ni fitea fronteras. Misma historia que el calor.
  - **Recomendación: Fisher-KPP como aporte oficial** (rúbrica §8: ciencias de la vida,
    Fisher 1937 = dispersión de alelos; referencia verificada 3 vías; semilineal);
    OU como segunda tabla/apéndice.
- [ ] Fase 5b: tabla de replicación 1D (reportado vs obtenido) + informe (`latex/main.tex`)
  + README final
