# Observaciones (12-dic-2026)

Notas de análisis sobre los resultados de la réplica y el aporte. Cifras verificadas
contra los `*_metrics.json` y los `comparison*.csv` de `outputs/` y `outputs_aporte/`.

> El **proceso** detrás de estas notas (auditoría del paper, búsqueda del mejor λ,
> forense del QNN estancado, ablations del embedding) está documentado en
> [`metodologia.md`](metodologia.md).

---

## 1. Sospecha de errata en los conteos de parámetros del paper

El paper reporta (Secc. resultados, caso **2D**): classical PINN **271**, FNN-TE-QPINN
**8 114**, QNN-TE-QPINN **96**.

**La cifra de la PINN clásica no puede ser correcta:**

- La baseline descrita es *"4 hidden layers of 50 neurons each"* → con esa arquitectura
  el conteo es forzado por aritmética:
  - 1D (entrada x,t): (2·50+50) + 3·(50·50+50) + (50+1) = **7 851**
  - 2D (entrada x,y,t): (3·50+50) + 3·(50·50+50) + (50+1) = **7 901**
  - Es decir: **miles de parámetros, no cientos**. Con "capas × neuronas × capa" no
    existe forma de llegar a 271; ni siquiera una MLP razonable de 2 capas ocultas de
    ancho ~14 da 271.
- Los **8 114** de la FNN-TE tampoco se reconstruyen desde su descripción
  (embedding 2×10 + VQC ≈ 284 parámetros a 6 qubits).
- Curiosamente, los **96** de la QNN-TE **sí** se reconstruyen exactos con nuestra
  parametrización: `n·(4 + 6L)` con n=6, L=2 → 96. Es decir, parece que contaron
  parámetros de configuraciones reales distintas a las que describen.

**Por qué la hipótesis cuántica refuerza la sospecha de errata:** en el espacio de
Hilbert, un parámetro cuántico es no local — un ángulo de rotación actúa sobre toda la
superposición (2ⁿ amplitudes) a la vez, entonces **con menos parámetros se representa
más información** que en una red clásica donde cada peso es local. Que la QNN tenga
decenas de parámetros es, por tanto, *esperado* y coherente; lo anómalo es que la
**clásica** aparezca con solo 271, cuando su arquitectura descrita obliga a miles.
La errata (o la config no documentada) está del lado clásico/FNN, no del cuántico.

---

## 2. El paper no publica parámetros en 1D; comparamos con sus números de 2D

- Búsqueda en el texto del paper: **la única** mención de conteos de parámetros está en
  la sección del caso 2D (junto a los 125 000 puntos de colocación y la Fig. 8).
  **Para el 1D no reportan ningún conteo.**
- Los comparamos igualmente con sus cifras de 2D porque **la arquitectura es la misma en
  ambos casos** (4×50 para la baseline, embedding 2×10 para la FNN-TE, embedding cuántico
  con mismos qubits/capas que U_var para la QNN-TE) y el conteo depende solo de la
  arquitectura + la config cuántica — es razonable que sean similares.

| Modelo | Paper (2D) | Nuestros (1D) |
|---|---|---|
| Classical PINN | 271 | 7 851 |
| FNN-TE-QPINN | 8 114 | 236 |
| QNN-TE-QPINN | 96 | 88 |

Notas:
- Los nuestros salen de contar los parámetros del código (`n_params` en los JSON), no
  de elegirlos: la parte clásica (7 851) es exactamente la arquitectura del paper.
- La config cuántica nuestra es **4 qubits × 3 capas** (escala documentada en
  `AGENTS.md` §7 para este equipo) vs **6 qubits** del paper en 1D; los parámetros
  cuánticos dependen de n y L, por eso 236/88 no coincidirían con una cifra 1D del paper
  ni si la publicaran. El propio paper valida "at least 2 qubits and 3 layers".
- Ambos órdenes coinciden en que **la QNN es la de menos parámetros**; lo único que se
  da vuelta es classical vs fnn (y el lado clásico es el que no cuadra con el paper, ver §1).

---

## 3. Aporte (OU y Fisher-KPP): la pérdida de la FNN-TE resultó mayor que la de la clásica

### Los datos

| Problema | Modelo | loss final | L2_rel | L∞ |
|---|---|---|---|---|
| OU | classical | **8.617e-06** | 6.342e-04 | 9.928e-04 |
| OU | fnn_te | 2.267e-05 | **5.419e-04** | **8.270e-04** |
| Fisher | classical | **7.193e-07** | **3.304e-04** | **3.661e-04** |
| Fisher | fnn_te | 8.233e-07 | 3.518e-04 | 4.660e-04 |

En el calor (réplica) la FNN ganaba **solo en la columna de loss** (3.02e-5 vs 3.88e-5);
en L2 ya ganaba la clásica (1.55e-3 vs 1.82e-3). En el aporte, la FNN perdió también en
loss. ¿Por qué? Desglose (`loss = PDE + 100·(BC + IC)`):

| Corrida | PDE | 100·(BC+IC) | loss total | L2_rel |
|---|---|---|---|---|
| calor · classical | **1.33e-5** | 2.55e-5 | 3.88e-5 | **1.55e-3** |
| calor · fnn_te | 2.11e-5 | **9.18e-6** | **3.02e-5** | 1.82e-3 |
| OU · classical | **7.38e-6** | **1.24e-6** | **8.62e-6** | 6.34e-4 |
| OU · fnn_te | 1.84e-5 | 4.29e-6 | 2.27e-5 | **5.42e-4** |
| Fisher · classical | 5.64e-7 | **1.55e-7** | **7.19e-7** | **3.30e-4** |
| Fisher · fnn_te | **5.45e-7** | 2.78e-7 | 8.23e-7 | 3.52e-4 |

### Lectura

1. **La loss total mezcla dos términos y el ganador de cada uno se da vuelta entre
   problemas.** En Fisher, la FNN tiene residuo PDE *mejor* que la clásica
   (5.45e-7 vs 5.64e-7) y su loss total solo es mayor por el BC (×100). En el calor,
   la FNN ganaba el total solo por BC/IC, con peor residuo PDE.
2. **Loss ≠ exactitud.** La loss se evalúa en 2400 puntos aleatorios de entrenamiento;
   el L2 mide el error contra la solución exacta en rejilla densa (40 501 puntos). En
   **OU la FNN-TE es la más precisa** (L2 5.42e-4 vs 6.34e-4, gana 15%) pese a tener la
   loss mayor.
3. **Las diferencias restantes son ruido de semilla única.** Fisher: 14% en loss y 6% en
   L2 con una sola semilla; ya medimos que solo cambiar el nº de hilos movió el L2 del
   calor un 16% (1.31e-3 vs 1.55e-3). Trayectoria de L-BFGS con presupuesto fijo
   (150 iters, ~3300–3700 evaluaciones en ambos — ninguno se estancó).

### ¿Qué ventajas le quedan a la FNN-TE en el aporte?

- **Exactitud comparable con 33× menos parámetros** (236 vs 7 851): en OU gana en L2 y
   en Fisher queda empatada (6%, intra-ruido).
- En OU reproduce **el orden del paper en la métrica principal** (L2): FNN < classical.
- **Resultado robusto y consistente en los 3 problemas** (calor, OU, Fisher):
  `classical ≈ fnn_te << qnn_te` — la QNN falla por órdenes de magnitud
  (L2 0.54–1.17 vs ~1e-3/1e-4). Eso es lo que la tabla del informe debe contar.
- El margen del propio paper entre PINN y FNN-TE era pequeño (L2 1.04e-3 vs 9.72e-4,
  7%): "FNN mejor que clásica" nunca fue un resultado de órdenes de magnitud.

### Pendiente

- **Probar con más qubits** (6 qubits = config 1D del paper; ver curva de escalado en
  `tiempos-hardware.md` §5: 44.8 s/iter en CPU local) para ver cómo se comporta la
  relación FNN vs clásica al aumentar la capacidad cuántica.
- Opcional: 2 semillas más (53, 7) por problema para confirmar que las diferencias
  6–14% no se mezclan.

---

## 4. Barrido de qubits — calor (PARCIAL, 12-dic-2026 ~20:45)

**Setup:** `barrido_aporte.py` (reanudable) en omarchy, RTX 3070, `n ∈ {2,3,5,6}`
encadenado con `n=4` (GPU) y `n ∈ {7,8}` pendientes; heat, L=3, 150 iters L-BFGS,
seed 42, 2400 pts, λ=100. Fuentes: `outputs_barrido/barrido_resumen.csv` y
`barrido_tmux.log`. **Cifras parciales** — faltan n=4 (qnn), 7 y 8.

| n | device | fnn_te L2 | qnn_te L2 | fnn s/iter | qnn s/iter |
|---|---|---|---|---|---|
| ref classical | cpu | 1.555e-3 | — | 0.748 | — |
| 2 | cuda | 4.122e-3 | 1.197 | 3.635 | 0.670 |
| 3 | cuda | 2.847e-3 | 1.177 | 5.126 | 2.475 |
| 4 (oficial) | cpu | 1.821e-3 | 1.173 | 9.140 | 9.688 |
| 4 (barrido) | cuda | 3.321e-3 | *en curso* | 6.312 | — |
| 5 | cuda | **1.680e-3** | 1.174 | 7.738 | 6.874 |
| 6 | cuda | 2.575e-3 | 1.170 | 9.516 | 16.299 |

### Observaciones

1. **La QNN-TE es plano sin importar n:** L2 ≈ 1.17–1.20 de 2 a 6 qubits, no se mueve.
   Más qubits **no** la rescatan → su fallo es de **mínimo local, no de capacidad**
   (mismo diagnóstico que la fase 4: cumple IC pero decae lineal en t). Resultado
   reportable: el barrido descarta la hipótesis "le faltan qubits".
2. **La FNN-TE mejora de n=2 a n=5** (4.12e-3 → 1.68e-3, 2.5×) y en n=6 sube a
   2.58e-3 — no es monótona. **Caveat honesto y grande:** al n=4, con la misma
   semilla y el mismo código, CPU da L2 1.82e-3 y GPU 3.32e-3 (1.8×): el ruido de
   entorno entre dispositivos es del **mismo orden** que las diferencias entre n
   vecinos. Conclusiones fuertes: *n=2 es claramente el peor*, *n=5 el mejor de los
   probados*, *QNN plano*; la monotonía fina entre n intermedios no es concluyente
   con 1 semilla. (Véase también §3: hasta el nº de hilos movía el L2 un 16%.)
3. **Crossover medido CPU↔GPU** (dato para metodología): la GPU es más **lenta** en
   n=2 (3.64 vs 1.76 s/iter) y n=3 (5.13 vs 3.53), y más **rápida** desde n=4
   (6.31 vs 9.14 = 1.45×) hasta n=6 (9.52 vs 44.8 = **4.7×**). Para circuitos
   diminutos manda el overhead de kernel launch; el statevector creciente le da
   ventaja a partir de 4 qubits.

### Tiempos y GPU (en curso)

- La GPU aparece con **baja utilización (17-21%) y es normal**: el estado es chico
  (2⁶ = 64 amplitudes), cada kernel dura microsegundos y el cuello de botella es el
  feed de Python/PennyLane + L-BFGS en CPU (proceso al ~115% de CPU a la vez).
  VRAM pico hasta ahora: **925 MiB de 8 GB**.
- Límites teóricos de la 3070 con nuestro setup: statevector puro **n ≈ 28**;
  + backprop ≈ 20-23; + batch 2400 y segundas derivadas **n ≈ 12-15** (estimado).
  El muro real antes que la memoria es el tiempo (~1.25-1.3× por qubit).
- ETA de la cadena (barrido → n=4 → n=7,8): todo cerrado ≈ 23:30–00:15.
- **Pendiente:** cifras finales de n=4 (qnn), 7 y 8; al cerrar, tabla completa
  error-vs-n + speedup GPU/CPU por n para el informe.

### Barrido con `berger` (λ=10, L=3, GPU, 13-dic) — la QNN sale del foso

El barrido de arriba se hizo con la convención `base` (L2≈1.17, plano). Tras el
hallazgo de §8 (el encoding de Berger mejora el fit 20×) se repitió el mismo
barrido con `encoding="berger"` (default actual), λ=10:

| n | qnn L2 | qnn L∞ | params | t (s) |
|---|---|---|---|---|
| 2 | 1.904e-2 | 3.150e-2 | 44 | 880 |
| 3 | 3.837e-2 | 1.304e-1 | 66 | 633 |
| 4 | **5.508e-2** | 1.621e-1 | 88 | 1571 |
| 5 | **1.727e-2** | 2.963e-2 | 110 | 1873 |
| 6 | 1.821e-2 | 4.004e-2 | 132 | 2254 |
| 7 | — | — | 154 | OOM (8 GB) |
| ref clásica | 5.248e-4 | 1.059e-3 | 7851 | 71 |

Lectura:

1. **Todas las n escapan del foso 1.17** (mejora de 21× a 64×): el cuello de
   botella era el **encoding**, no el número de qubits. Confirma §8 en el
   entrenamiento PDE completo, no solo en el fit.
2. **No hay tendencia con n**: 1.90e-2 (n2), 3.84e-2 (n3), 5.51e-2 (n4),
   1.73e-2 (n5), 1.82e-2 (n6). El mejor de la rejilla es n=5 y el peor n=4 —
   ambos con la misma seed y el mismo protocolo. Añadir qubits **no** mejora
   sistemáticamente la QNN; lo que manda es la estructura del circuito.
3. Aun así queda **5.1×–16× del paper** (3.384e-3) y **33×–105×** de nuestra
   FNN-TE (6.84e-4): `berger` cierra ~20× de la brecha pero **no** la cierra.
4. **n=7 agota los 8 GB de la 3070** (OOM en `torch` durante el backward, 3
   intentos). El statevector de 7 qubits son 128 amplitudes (≈2 KB): lo que no
   cabe es el **grafo de autograd** de 2.400 puntos con segundas derivadas.
   Es un límite del *batch × autograd*, no de la simulación cuántica — de ahí
   el reintento con `--pde-chunks 8`.

**Pendiente:** n=7 con `--pde-chunks 8` y el barrido de la FNN (n=2..7,
λ=10) en `barrido2` (omarchy).

---

## 5. Auditoría de configuración: qué reporta el paper y qué no (13-dic-2026)

Lectura directa del PDF (arXiv:2602.14596) incluyendo las figuras en alta
resolución (Figs. 2-3 leídas gate a gate con `pdftoppm -r 600`). Esta sección
documenta los **"no reportados"** que impiden una comparación 1:1 y qué
decisiones quedaron nuestras.

### Lo que el paper NO reporta (huecos de réplica)

| Elemento | Paper | Nosotros |
|---|---|---|
| Puntos de colocación **1D** | **no los da** (solo 2D: 2 500 IC + 9 604 BC + 112 896 int = 125 000) | 2 400 (2 000/200/200) |
| λ_BC, λ_IC | **no los da**; además las Eqs. (1)-(3) son **sumas** Σ R², no medias | medias, λ=100 (de `references/te-qpinns`) |
| Convención de métrica | **se contradice**: pies de figura dicen *"L2 relative error"* (Figs. 5-6), el texto dice *"L2 absolute error"* | reportamos ambas |
| Profundidad L del experimento reportado (1D) | solo *"at least 2 qubits and 3 layers"* y *"up to 8 qubits, 20 layers"*; la Fig. 2 dibuja 2 bloques | L=3 |
| Circuito auxiliar (QNN) | solo *"shallow auxiliary quantum circuit"*: **no** especifica encoding de (x,t), **no** la transformación ⟨Z_k⟩→φ_k, **no** la profundidad | RY(πx)→RZ(πt) + L capas RX-RY-RZ; φ=π⟨Z_k⟩ (AGENTS §3.3) |
| Inicialización de parámetros | no reportada | U(0, 2π) (criterio de `references/te-qpinns`) |

### Lo que SÍ coincide (verificado en el PDF)

- **U_var (Figs. 2-3, leídas gate a gate):** bloque inicial `RY RX RY RZ` por
  qubit → escalera de CNOT `0→1→…→n−1` → bloques `RX RY RZ` con escalera →
  medición ⊗Z. **Es exactamente la estructura de nuestro `make_qnode`** ✓
  (la figura es esquemática: dibuja 4 cables y 2 bloques; el texto da 6 qubits
  para 1D).
- Observable O = ⊗ᵢ σz, salida ∈ [−1,1] ✓; embedding FNN con tanh ✓;
  L-BFGS con `strong_wolfe` ✓; 150 epochs ✓; PyTorch + PennyLane ✓.
- Diferenciación: el paper usa **parameter-shift** para θ_var y autograd para
  las derivadas espaciotemporales; nosotros `diff_method="backprop"` (necesario
  para que u_xx sea re-diferenciable respecto de los parámetros). El óptimo
  teórico es el mismo; la trayectoria de optimización puede diferir.

### Conversión de métricas (nuestros ckpts vs paper, n=6)

RMS de u_ref ≈ 0.695 en la rejilla 401×101 (relevante para pasar de relativa
a absoluta: abs ≈ rel × 0.695):

| Modelo | Nuestro L2_rel | Nuestro RMSE-abs | Nuestro L∞ | Paper L2 | Paper L∞ |
|---|---|---|---|---|---|
| classical | 1.555e-3 | **1.081e-3** | 3.021e-3 | 1.044e-3 | 1.899e-3 |
| fnn_te | 1.821e-3 | 1.266e-3 | 3.060e-3 | 9.723e-4 | 2.165e-3 |
| qnn_te | 1.173 | 8.155e-1 | 1.927 | 3.384e-3 | 6.456e-3 |

Lectura: **en convención absoluta la PINN clásica replica al paper a 3.7%**
(y el L∞ a 1.6×); la FNN-TE queda a 1.3×; el desastre es solo el QNN (≈240×).
La norma sin normalizar (‖diff‖₂ = 0.22 para el clásico) descarta que el paper
use esa convención (no daría órdenes 1e-3).

---

## 6. Forense del QNN-TE: no es u≡0 ni falta de capacidad — es un mínimo local (13-dic-2026)

Diagnóstico sobre el ckpt oficial (`outputs_previos/outputs/qnn_te_seed42_*`,
n=4, L=3, 150 iters). Scripts: `/tmp/opencode/forense_qnn.py` (B1) y
`b23_diagnostico.py` (B0/B2/B3).

### B1 — Qué predice realmente el modelo fallido

Desglose de la loss oficial (mismos puntos de entrenamiento, recomputeado):

| Modelo | loss | PDE | BC | IC | 100·(BC+IC) |
|---|---|---|---|---|---|
| classical | 3.88e-5 | 1.33e-5 | 7.2e-8 | 1.8e-7 | 2.6e-5 |
| fnn_te | 3.02e-5 | 2.11e-5 | 8.4e-9 | 8.3e-8 | 9.2e-6 |
| **qnn_te** | **1.917** | **1.830** | 2.1e-7 | 8.7e-4 | 8.7e-2 |

- **La hipótesis "colapsa a u≡0" es falsa:** cumple BC (2e-7) e IC (8.7e-4).
  El **95% de la pérdida es el residuo PDE**.
- La predicción está **descorrelacionada de la solución** (corr = −0.008;
  L2_rel = 1.173; L∞ = 1.927). Cómo se ve eso: en t=0 el modelo replica
  sin(πx) (IC ✓); a t=0.10 la amplitud ya cayó a 0.78 (la real ≈ 0.997); a
  t=0.50 queda en ≈0 con ondulaciones, y **el lobo izquierdo hasta cambia de
  signo** (por eso L∞ ≈ 1.93 = |0.95 − (−0.98)|).
- Diagnóstico por diferencias finitas en la rejilla: RMS(u_t) = **1.42** vs
  0.022 de los modelos correctos; RMS(α·u_xx) = 4.4e-3 (chico). **Todo el
  residuo es de u_t: el modelo se decae en el tiempo ~87× más rápido de lo
  que la PDE permite** (tasa efectiva ≈ 2.7 vs απ² = 0.0314). La solución
  real casi no decae (1.0 → 0.969 en todo t ∈ [0,1]).

### B0/B2 — Dónde está la trampa

- **B0 (init):** el QNN ya **nace** con RMS(u_t) = 0.88 en la predicción sin
  entrenar (FNN: 0.16; solución real: 0.022). La representación
  φ_k = π⟨Z_k⟩(x,t) con encoding RZ(πt) genera dependencia temporal
  oscilante desde el inicio; la FNN (red suave sobre t crudo) no.
- **B2a (init):** gradientes sanos en ambos grupos (θ_emb 5.2e1, θ_var 3.9e1)
  — no hay gradiente muerto al arrancar.
- **B2b (punto estancado):** gradientes **~1e-6 en θ_emb Y en θ_var** → el
  L-BFGS converge a un **mínimo local real** de la pérdida (para de moverse
  porque el gradiente es nulo, no porque la búsqueda de línea falle). Para
  contraste, el FNN entrenado queda en 2.5e-3/5.4e-4 y su curva sigue bajando.
- **Trayectoria:** el QNN se desploma a ~1.98 en los primeros ~200 evals y
  aplana (1.92 al final, mínimo en el eval 2033 de 2093); clásico y FNN siguen
  bajando 3 órdenes de magnitud hasta el final.
- **§4 (barrido):** L2 ≈ 1.17 planchado en todos los n ∈ [2,8] → descarta
  "le faltan qubits".
- **Referencia:** `references/te-qpinns/ParameterInit/` dedica un estudio
  entero a métodos de inicialización (Random/IdentityBlocks/Xavier…) — el
  init importa en QPINNs; candidato a ablation (B5).

### B3 — Prueba decisiva: es de REPRESENTACIÓN, no de optimización

**B3a (capacidad, MSE puro sin PDE, 150 iters L-BFGS, entrena θ_emb + θ_var):**

| Modelo | L2 del ajuste de u_exact | RMS(u_t) del ajuste | trayectoria |
|---|---|---|---|
| fnn_te (control) | **1.277e-3** ✓ | 2.17e-2 (= solución real) | 5.4e-1 → 7.3e-7 → 7.3e-7 |
| qnn_te | **2.520e-1** ✗ | **3.27** (150× la real) | 5.3e-1 → 2.51e-2 → 2.51e-2 (meseta ~eval 50) |

Aunque se le entrega la solución exacta como dato, el QNN **no puede
representarla**: su mejor esfuerzo queda a L2 = 0.25 y su salida oscila en el
tiempo ~150× más rápido que la solución real. La causa raíz del estancamiento
es la **clase de funciones del circuito auxiliar** (encoding + φ = π⟨Z_k⟩),
no el optimizador: L-BFGS simplemente no puede llegar donde la función no va.

**B3c (warm-start: PDE desde ese ajuste bueno, 100 iters):**

- iters 25/50/75/100 → L2 = 1.1736 / 1.1743 / 1.1719 / **1.1718**, loss → 1.9355.
- Es decir: **arrancando desde L2 = 0.25, la pérdida PDE lo devuelve al mismo
  foso de siempre (≈1.17) en menos de 25 iteraciones.** El atractor de la
  loss PDE en este modelo es dominante; ni siquiera el mejor punto en-clase
  sobrevive al entrenamiento PDE.

**Conclusión B3:** el origen es de **representación del embedding** (circuito
auxiliar / transformación φ), con un agravante de paisaje (el foso 1.17 es un
atractor de la loss). Por eso el barrido n=2..8 salió plano y por eso λ u otras
palancas del optimizador no lo van a arreglar. La solución, si la hay, está en
el encoding (B5).

---

## 7. Ruido de semilla: la dispersión depende de λ (13-dic-2026, revisado)

> **Corrección (13-dic 05:55, ver §9.6).** Este apartado concluía "empatadas
> estadísticamente" mezclando la dispersión de la FNN medida a **λ=100** con la
> brecha medida a **λ=10**. El experimento de semillas pareado a λ=10 (4
> semillas × 2 modelos) muestra que **ahí la clásica gana 4/4 en L2** con
> márgenes 1.09×–1.33× y distribuciones que no se solapan. La dispersión de la
> FNN **depende de λ** (±6% a λ=10, ~2× a λ=100), así que el "empate" no se
> puede sostener a λ=10; sí era correcto a λ=30 con seed42 (§9.3), que es lo
> que el grid de `lab` está midiendo con 44 semillas y n=6.

Dato para el informe: **la varianza de semilla de la FNN-TE es ~2× a λ=100**,
del orden de toda la brecha que separa a los dos mejores modelos.

| FNN-TE @ λ=100 (n=4, L=3) | L2 rel |
|---|---|
| seed42 (corrida oficial) | 1.821e-3 |
| seed42 (corrida separada del barrido) | 3.321e-3 |
| **seed53 (control B4)** | **3.628e-3** |

| FNN-TE @ λ=10 (n=4, L=3) | L2 rel |
|---|---|
| seed7 / seed99 / seed123 | 6.911e-4 / 6.182e-4 / 6.158e-4 (±6%) |
| clásica, mismas semillas | 5.207e-4 / 5.673e-4 / 5.327e-4 (±4–9%) |

Implicaciones:

- **Brecha clásica vs FNN-TE con λ=10:** 5.25e-4 vs 6.84e-4 = **1.30×**, y
  con 4 semillas pareadas se mantiene (1.09×–1.33×, 4/4 a favor de la
  clásica) → **a λ=10 sí hay ganador**; el ruido no la explica (§9.6).
- El propio paper tiene el problema simétrico: su margen a favor de la FNN-TE
  es **7%** en L2 pero es **14% peor en L∞**, con una sola semilla.
- El orden robusto para el informe sigue siendo el de **eficiencia de
  parámetros**: la FNN-TE con **236 parámetros vs 7 851 de la clásica
  (33× menos)** y error del mismo orden (1.1×–1.3×) — consistente con la
  narrativa de *compact parameterization* del paper.
- El barrido de qubits de la FNN-TE es no-monotónico (λ=100: n=2..6 → 4.1,
  2.8, 3.3, **1.7**, 2.6 e-3; el mejor es n=5, no n=6) → añadir qubits no
  mejora sistemáticamente.
- **Contraste con el QNN:** sus 5 semillas caen todas en [1.139, 1.171]
  (varianza ~1.5%) → su estancamiento es **sistemático**, no ruido.
- Pendiente (CERRADO): `fnn_te` con λ ∈ {30, 300} → **7.75e-4 (λ=30)**,
  **4.86e-3 (λ=300)** → **λ=10 confirmado óptimo** para la FNN-TE
  (6.84e-4); la clásica sigue mejor (5.25e-4).

### Pendiente

- **B4 (multi-seed): CERRADO** — 5 semillas de QNN-TE (0, 1, 2, 7, 53) todas
  estancadas en L2 ∈ [1.139, 1.171] (oficial seed42: 1.173): **sistemático,
  ninguna semilla escapa de la meseta** (control fnn seed53 cerrado: 3.628e-3).
- **B5: fit CERRADO (ver §8); etapa PDE en curso** — `berger` PDE n=4 local,
  `tran` PDE n=6 (config del paper) en omarchy.

---

## 8. B5 (fit): Berger casi toca el umbral — el encoding importa 20× (13-dic-2026)

Resultado del test de capacidad (fit de `u_exact` sin PDE, 150 iters L-BFGS,
semilla 42, umbral preestablecido L2 < 1e-2; script `diagnosticos/b5_ablations.py`):

| Variante (solo cambia el circuito auxiliar) | fit L2 | vs umbral | vs base |
|---|---|---|---|
| `base` (nuestro encoding: RY(πx)→RZ(πt) una vez) | 2.52e-1 | 25× sobre | 1× |
| `init0` (θ_emb = 0) | 2.35e-1 | 24× sobre | 1.07× |
| `tran` (Fig. 3 de arXiv:2602.09291, diseño de los autores) | 7.09e-2 | 7× sobre | **3.6× mejor** |
| **`berger`** (convención `references/te-qpinns`: datos solo en RY, arccos, rescale 0.95, reparto por paridad) | **1.23e-2** | **1.2× sobre** | **20× mejor** |
| FNN-TE (referencia sana, misma prueba) | 1.28e-3 | ✓ pasa | 197× mejor |

Detalles de la corrida de `berger`: 6606 s, 3432 evaluaciones, loss final
6.39e-05 (vs 2.51e-02 de `base`) — la curva converge a un orden de magnitud
menor que cualquier otra variante.

**Lectura:**

- **El encoding es la palanca**: de 0.252 a 0.0123 solo cambiando la
  convención de codificación (20×). La inicialización no importa (0.235).
- **Ni siquiera el diseño de los autores (`tran`) pasa el umbral** — pero
  mejora 3.6×, confirmando la misma palanca desde otra convención.
- `berger` queda a **1.2× del umbral** y a **9.6× de la FNN** en la misma
  prueba: ya no es "el circuito no puede representar la solución", es
  "casi puede".
- El paper no tiene esta columna: nunca reportan fit, solo PDE
  (QNN = 3.384e-3). Por eso las dos mejores variantes pasan a la **etapa
  PDE** (la métrica real): `berger` n=4 (local) y `tran` n=6 = config del
  paper (omarchy), ambos en curso.
- Variantes `init_small`, `t_ry`, `reupload`, `shallow`, `deep`:
  **abortadas** para liberar la máquina (prioridad a los veredictos);
  quedan documentadas como no completadas.

Tabla comparativa de los tres diseños (L2, solo):

| Diseño | PDE (métrica del paper) | fit (prueba nuestra) |
|---|---|---|
| **Berger** (n=4, λ=10) | **5.46e-2** (rompe el piso 1.17; 20× mejor que `base`) | **1.23e-2** |
| Base | 1.17 (n=4) · 1.17 (n=6) | 2.52e-1 |
| Paper (n=6) | **3.384e-3** | *no aplica: ese experimento no existe en el paper* |

**Actualización (13-dic 03:40) — etapa PDE de `berger` cerrada:**
`l2 = 5.4635e-02`, loss 2.48e-2, 2303 s, 3501 evals (mismo protocolo que el
QNN oficial: n=4, λ=10, 150 iters, semilla 42). La mejora del fit (20×)
**se reprodujo en la métrica real**: 1.0988 → 0.0546 = **20.1×**. Es la
primera configuración de QNN-TE que escapa del foso ≈1.17 en entrenamiento
PDE. Queda 16× del paper (3.384e-3) y 79× de nuestra FNN-TE (6.84e-4) →
la convención de Berger **no cierra la brecha, pero la reduce 20×** y
valida que el encoding era la palanca.

**Parche aplicado (13-dic 03:45, con evidencia según el criterio acordado):**
`QNN_TE_QPINN.py` ahora acepta `encoding ∈ {"berger", "base", "tran"}` con
**default `"berger"`** — las corridas futuras (noche, n=6) usan la
convención con evidencia; `"base"` conserva la réplica inicial y `"tran"`
el diseño de arXiv:2602.09291. Verificado con prueba de humo: el forward
del modelo parcheado es **idéntico bit a bit** (diff = 0.0) a la variante
`berger` del protocolo B5, gradientes de 2.º orden (u_xx) fluyen, y los
`state_dict` no cambian de claves (los ckpts viejos cargan igual). Los
resultados oficiales ya registrados (1.17) no se tocan.

---

## 9. Forense: ¿por qué el paper obtiene FNN < clásica y nosotros no? (13-dic-2026)

Pregunta: el paper reporta FNN-TE **mejor** que la PINN clásica; en nuestra
réplica la clásica queda **mejor** que la FNN. ¿Es un bug de implementación o
un efecto estadístico? Investigado contra el PDF (`QPINNS-PAPER-AGUIAR.pdf`),
Fig. 2 y §II-C/D.

### 9.1 Los números del paper, juntos (1D, 150 épocas)

| Modelo | L2 (paper) | L∞ (paper) | L2 (nuestro) | L∞ (nuestro) |
|---|---|---|---|---|
| PINN clásica | 1.0438e-3 | 1.8992e-3 | **5.25e-4** | **1.06e-3** |
| FNN-TE | **9.7227e-4** | 2.1647e-3 | 6.84e-4 | 1.70e-3 |
| QNN-TE | 3.3843e-3 | 6.4558e-3 | 1.10 (base) · 5.46e-2 (berger) | — |

Hechos que se desprenden de la propia tabla del paper:

- El margen de la FNN sobre la clásica en L2 es **7.3%** (0.93×), no un
  cambio de régimen. En **L∞ la FNN es 14% PEOR** (2.16e-3 vs 1.90e-3).
  Es decir, el paper *tampoco* tiene una ventaja sólida de la FNN: gana una
  métrica por 7% y pierde la otra por 14%, con una sola semilla.
- Nuestra réplica es ~2× más precisa que el paper en ambos modelos
  (clásica 1.99×, FNN 1.42×). La mejora sobre el paper es **mayor en la
  clásica que en la FNN** → el listón subió más para la FNN que para la
  clásica. Ese es el mecanismo del cambio de orden.
- Corolario cuantitativo: si comparamos nuestra FNN (6.84e-4) contra la
  clásica **del paper** (1.0438e-3), la FNN también gana (1.53×). El
  resultado es relativo al punto de operación, no a la arquitectura.

### 9.2 Fidelidad de la FNN: verificada compuerta por compuerta

Leída Fig. 2 del PDF (6 cables) y §II-C/D. Nuestro `FNN_TE_QPINN.py` coincide
en todo lo que el paper especifica:

| Elemento | Paper | Nuestro código |
|---|---|---|
| Embedding | FNN 2 capas ocultas × 10, Tanh | `Linear(2,10)·Tanh·Linear(10,10)·Tanh·Linear(10,n)` ✓ |
| Rango de ángulos | tanh → [−π, π] | `π·tanh(·)`, verificado: φ ∈ (−π, π) ✓ |
| Encodificación | U_enc = ∏_k RY(φ_k) | `qml.RY(phi[:, w])` ✓ |
| Bloque inicial VQC | RY·RX·RY·RZ por qubit | `th_init` RY,RX,RY,RZ ✓ |
| Entrelazado | escalera CNOT 0→1→…→5 | `CNOT([w, w+1])` ✓ |
| Capas variacionales | L=3 bloques RX·RY·RZ + CNOT | `n_layers=3`, RX,RY,RZ + escalera ✓ |
| Observable | ⊗Z (producto tensorial) | `PauliZ(0)@…@PauliZ(n−1)` ✓ |
| Optimizador | L-BFGS + strong_wolfe, 150 | `torch.optim.LBFGS(line_search_fn="strong_wolfe")`, 150 ✓ |

**No hay discrepancia de arquitectura.** Lo que el paper no reporta y nosotros
fijamos por barrido: λ, puntos de colocación e inicialización.

### 9.3 El orden clásica↔FNN depende de λ (el paper no publica λ)

| λ | clásica L2 | FNN L2 | FNN/clásica (L2) | L∞ FNN/clásica |
|---|---|---|---|---|
| 10 | 5.25e-4 | 6.84e-4 | 1.30× peor | 1.60× peor |
| **30** | 7.49e-4 | 7.75e-4 | **1.04× (empate)** | **0.95× (FNN mejor 5.5%)** |
| 100 | 1.55e-3 | 1.82e-3 | 1.17× peor | 1.01× |
| 300 | 2.20e-3 | 4.86e-3 | 2.21× peor | 2.34× peor |

En λ=30 se reproduce **exactamente el patrón del paper**: la FNN gana una
métrica por ~5% y pierde la otra por ~4% — dentro del ruido. O sea, el signo
del efecto depende de un hiperparámetro no reportado y del tamaño de la
ventaja (4–30%) es del orden de la varianza de semilla de la FNN (§7: ~2×).

### 9.4 El barrido de qubits de la FNN: n=5 es el mejor, y n=6 no gana siempre

La dimensión de salida del embedding = número de qubits (una rotación por
qubit). El paper usa **n=6 en 1D** (Fig. 2 tiene 6 cables). Nuestra corrida
"oficial" es n=4.

**Barrido completo de la FNN a λ=10 (GPU, L=3, seed 42, 13-dic):**

| n | L2 | L∞ | params | t (s) |
|---|---|---|---|---|
| 2 | 6.161e-4 | 1.250e-3 | 188 | 547 |
| 3 | 7.698e-4 | 1.303e-3 | 212 | 763 |
| 4 (oficial) | 6.836e-4 | 1.700e-3 | 236 | 939 |
| **5** | **4.355e-4** | **1.119e-3** | 260 | 1 174 |
| 6 (paper) | 6.151e-4 | 1.242e-3 | 284 | 1 381 |
| 7 | en curso | — | 308 | — |
| clásica | 5.248e-4 | 1.059e-3 | 7 851 | 71 |

Dos hechos que cambian la lectura del apartado anterior:

1. **El mejor n no es 6 sino 5** (4.355e-4, 17% mejor que la clásica). No es
   nuevo: a λ=100 el barrido viejo también daba su mínimo en n=5 (1.68e-3
   frente a 2.58e-3 en n=6, aunque ahí la clásica está en 1.55e-3 y no la
   alcanza). El barrido **no es monótono en n** y el óptimo cae en 5, no en 6.
2. **El "n=6 le gana a la clásica" NO se replicó.** La misma configuración
   (n=6, λ=10, L=3, seed 42) da resultados distintos según semilla y device:

| n=6, λ=10, seed 42 | L2 | ¿gana a la clásica (5.248e-4)? |
|---|---|---|
| CPU local (5 hilos) | 4.888e-4 | sí, 6.9% |
| GPU 3070 | **6.151e-4** | **no, 17% peor** |
| n=6, seed 7 (CPU) | 6.859e-4 | no, 31% peor |
| n=6, seed 99 (CPU) | 8.215e-4 | no, 57% peor |
| n=6, seed 123 (CPU) | en curso | — |

Es decir: la ventaja de n=6 fue **una corrida afortunada**. La dispersión
propia de la FNN (1.68× entre semillas CPU, 26% entre CPU y GPU con la misma
semilla) **es mayor que el margen del 7–17%** que se quiere medir. Lo mismo
aplica al n=5: 4.355e-4 es una sola corrida, y por eso se está barriendo con
las semillas 7/99/123 (encolado).

**Lo que sí es robusto, y es el resultado del informe:**

- La FNN llega al **mismo orden de precisión que la clásica** (4.4e-4 a 8.2e-4
  frente a 5.25e-4) con **27–30× menos parámetros** en todas las
  configuraciones probadas. Esa conclusión no depende de semilla ni de device.
- **Ninguna diferencia del 7–30% entre clásica y FNN se puede defender con
  una corrida** — ni la del paper ni la nuestra, en ninguna dirección. El
  cociente 0.9314 que coincide con el 0.9315 del paper es, con estos datos,
  **coincidencia de una semilla** (§9.6 lo mide con pares).

### 9.5 Conclusión

No hay bug: la FNN es fiel al paper **compuerta por compuerta** (§9.2). Lo que
no se sostiene es la comparación de una sola corrida, ni la del paper ni la
nuestra:

1. **Margen no resoluble.** Las diferencias clásica↔FNN son del 7–30% y la
   dispersión propia de la FNN es 1.68× entre semillas y 26% entre CPU y GPU
   **con la misma semilla**. Cualquier "ganador" a una corrida es ruido de
   inicialización/optimizador, no una propiedad de la arquitectura.
2. **El n óptimo de la FNN no es el del paper.** El barrido a λ=10 da n=5
   (4.36e-4) < n=6 (6.15e-4) ≈ n=2 (6.16e-4) < n=3 (7.70e-4), sin monotonía.
   Elegir n=6 porque es el del paper no es óptimo ni garantiza su resultado.
3. **El QNN sí tiene un problema estructural** (no de ruido): con el encoding
   `berger` queda en 1.7e-2–5.5e-2 (21–64× mejor que la meseta 1.17, pero
   33–105× peor que la FNN) y no mejora con n (§4).

Lectura para el informe: **la arquitectura se replica; la ventaja del paper no
es reproducible de forma robusta a esta escala** — ni a favor ni en contra. El
resultado que sí sostiene el trabajo es el de **eficiencia de parámetros**
(FNN con ~30× menos parámetros al mismo error) y el **diagnóstico del QNN**
(encoding, no capacidad).

### 9.6 Experimento de semillas: λ=10 tiene ganador, λ=30 no

Para medir si el margen clásica↔FNN-TE es señal o ruido se corren las mismas
semillas nuevas para ambos modelos, **pareadas** (mismo λ, misma semilla, mismo
n=4/L=3):

| Bloque | λ | Semillas | n | Estado |
|---|---|---|---|---|
| A | 10 (óptimo global) | 7, 99, 123 (+42 oficial) | 4 | **terminado** |
| B | 30 (donde seed42 daba empate 1.04×) | 0,1,2,7,42,99,123 | 4 | **terminado: FNN 1/7** |
| C | 30 (grid grande) | 22 semillas | **6** (paper) | corriendo en `lab` (8 h) |

Criterio preestablecido: **si el signo de la diferencia cambia entre semillas
dentro de un mismo λ** (o si los intervalos se solapan), la ventaja del paper
(7% en L2) no es estadísticamente significativa y el resultado a reportar es el
empate con eficiencia de parámetros.

#### Bloque B (λ=30, n=4) — 7 semillas: el "empate" no se sostiene

| seed | clásica L2 | FNN-TE L2 | FNN/clásica |
|---|---|---|---|
| 0 | 5.692e-4 | 1.364e-3 | 2.40× |
| 1 | 4.802e-4 | 9.686e-4 | 2.02× |
| 2 | 6.317e-4 | 6.757e-4 | 1.07× |
| 7 | 7.724e-4 | 7.333e-4 | **0.95× (única en que gana la FNN)** |
| 42 (oficial) | 7.485e-4 | 7.750e-4 | 1.04× (empate) |
| 99 | 5.396e-4 | 7.927e-4 | 1.47× |
| 123 | 4.378e-4 | 1.139e-3 | 2.60× |

| λ=30, 7 semillas | min | mediana | media | max | dispersión |
|---|---|---|---|---|---|
| clásica | 4.378e-4 | 5.692e-4 | 5.971e-4 | 7.724e-4 | **1.76×** |
| FNN-TE | 6.757e-4 | 7.750e-4 | 9.212e-4 | 1.364e-3 | 2.02× |

**Corrección (13-dic 08:35, con 3 semillas más).** Con 3 semillas el panorama
parecía "el signo cambia"; con 7 pares el resultado es más simple y más útil:

- **La FNN gana 1 de 7 semillas** (la 7) y pierde las otras 6; en media la
  clásica gana **1.54×**. El "empate 1.04×" de seed42 **no era un régimen**:
  fue simplemente la semilla en que la **clásica cayó en su peor extremo**
  (7.485e-4, cuando su mediana es 5.69e-4) mientras la FNN estuvo en su
  mediana (7.75e-4).
- Lo que **sí** se sostiene es la asimetría de dispersión: a λ=30 la clásica
  se mueve **1.76×** entre semillas, frente a **1.09× a λ=10**. Es decir, λ=30
  no es "el λ donde empatan": es el λ donde **la clásica se vuelve frágil**, y
  una comparación de una sola corrida ahí puede dar cualquier signo.
- Lectura honesta para el informe: **el margen de una sola corrida a λ=30 es
  ruido**, pero no porque la FNN empate, sino porque la clásica es inestable
  en ese punto. Combinado con el bloque A (clásica 4/4 a λ=10) el resumen es:
  **la clásica es mejor o muy superior en n=4 a cualquier λ**, y el resultado
  favorable a la FNN aparece al cambiar a **n=6** (§9.4), no al cambiar λ.

#### Bloque A (λ=10, n=4) — la clásica gana sin ambigüedad

| seed | clásica L2 | FNN-TE L2 | FNN/clásica | clásica L∞ | FNN L∞ |
|---|---|---|---|---|---|
| 7 | 5.207e-4 | 6.911e-4 | 1.33× | 1.102e-3 | 1.269e-3 |
| 42 (oficial) | 5.248e-4 | 6.836e-4 | 1.30× | 1.059e-3 | 1.700e-3 |
| 99 | 5.673e-4 | 6.182e-4 | 1.09× | 1.509e-3 | 1.370e-3 |
| 123 | 5.327e-4 | 6.158e-4 | 1.16× | 1.168e-3 | 1.263e-3 |

- **L2: la FNN pierde 4/4 semillas** (margen 1.09×–1.33×). Las dos
  distribuciones **no se solapan** (clásica 5.21–5.67e-4, FNN 6.16–6.91e-4).
- **L∞: la FNN gana 1/4** (seed99, 0.91×) y pierde 3/4 (hasta 1.61×).
- Dispersión entre semillas: clásica **±4–9%**, FNN **±6%** → del mismo orden.
  Es decir, **el ruido de semilla NO explica la brecha en λ=10**: a nuestro λ
  óptimo la clásica es mejor de forma consistente.

Esto **corrige** la lectura preliminar de §7 (que decía "brecha dentro del
ruido" usando solo 2 semillas de la clásica y la dispersión de la FNN medida a
λ=100, otro punto de operación). La dispersión de la FNN **depende de λ**:
±6% a λ=10 pero ~2× a λ=100.

#### Qué queda entonces como explicación (y qué prueba lo decide)

El ruido no explica λ=10 (bloque A: 4/4 a favor de la clásica). La explicación
que sí aguanta es **n** (§9.4), y el bloque B muestra por qué λ no sirve como
explicación:

- **λ=30 (bloque B, cerrado con 7 pares):** la FNN gana **1 de 7** y en media
  pierde 1.54×; el "empate" de seed42 fue **la peor semilla de la clásica**
  (7.485e-4 frente a su mediana de 5.69e-4). En L2 la FNN no gana a ningún λ
  con n=4 (λ=10: 0/4 · λ=30: 1/7 · λ=100: 3/3 pérdidas · λ=300: 2.2× peor).
  Lo reportable de λ=30 es la **fragilidad de la clásica ahí** (dispersión
  1.76× frente a 1.09× a λ=10), no un empate.
- **n=6 (bloque C + §9.4):** con n=6 y λ=10 la FNN pasa a **4.888e-4**, gana
  la clásica en L2 por 6.9% y en L∞ por 1.9%, con 284 vs 7 851 parámetros. El
  grid de `lab` mide ahora **n=6 con 22 semillas a λ=30 y 8 a λ=10** para
  cuantificar la estabilidad de ese 6.9% con muchos pares.

Motivo de priorizar λ=30 en el grid (observación del usuario, 13-dic): es el
único λ donde la FNN no pierde claramente; ahí el experimento de semillas
tiene poder para detectar un cambio de signo.

---

## 10. Inferencia: ¿es ruido, y qué significa "el mejor de todos"? (13-dic-2026)

Pregunta del informe: si la FNN pierde en casi todas las semillas, ¿es ruido
estadístico?, ¿es una diferencia significativa?, y si el **mejor absoluto** de
todo lo corrido es una FNN, ¿basta eso para decir que la FNN "puede ganar"?

### 10.1 Test pareado (mismo λ, misma semilla, n=4)

| bloque | pares | gana FNN | Wilcoxon 1 cola | mediana ratio FNN/clásica |
|---|---|---|---|---|
| λ=10 | 4 | 0 | p = 0.0625 | 1.30× |
| λ=30 | 7 | 1 | **p = 0.0078** | 1.47× |
| **conjunto** | **11** | **1** | **p = 0.0005** | **1.30×** (IC 95 % bootstrap [1.07, 2.02]) |

Lectura: **no es ruido puro**. Con 11 pares la clásica gana de forma
estadísticamente significativa (p ≈ 5e-4) y por ~30 % en mediana. Con 4 pares
(λ=10 solo) el test no alcanza el 5 % (p = 0.0625 es el mínimo posible para
n=4): no se puede afirmar significancia dentro de un λ aislado, sí en conjunto.

### 10.2 El "mejor absoluto" de todo lo corrido

| modelo | n | λ | seed | L2 | final_loss |
|---|---|---|---|---|---|
| **FNN-TE** | 5 | 10 | 42 | **4.355e-4** | 4.71e-6 |
| clásica | — | 30 | 123 | 4.378e-4 | 2.00e-6 |
| clásica | — | 30 | 1 | 4.802e-4 | 1.50e-6 |
| FNN-TE (CPU) | 6 | 10 | 42 | 4.888e-4 | 6.75e-6 |
| clásica | — | 10 | 7 | 5.207e-4 | 1.22e-6 |

- El mejor run absoluto **es una FNN**, pero por **0.5 %** sobre la mejor
  clásica y ese "mejor clásico" es a su vez una semilla atípica (λ=30).
- En el caso típico (medianas de todos los runs): clásica **5.70e-4** vs FNN
  **6.91e-4** → la clásica gana 21 %.
- **Solo 2 de 20 corridas de FNN** bajan de la mediana de la clásica. La
  ventaja de la FNN existe, pero vive en la **cola**, no en la mediana.

### 10.3 ¿Hace falta un oráculo para encontrarla? (la objeción práctica)

No: **la pérdida de entrenamiento predice bien el L2** en este problema.

| relación loss ↔ L2 (20 corridas de FNN) | valor |
|---|---|
| Pearson (lineal) | **r = 0.986** |
| Spearman (rangos) | r = 0.804 |

Seleccionando **solo por `final_loss`** (que se tiene gratis al entrenar, sin
referencia RK45): la FNN elegida es la de 4.355e-4 y la clásica elegida es la
de 5.207e-4 → **la FNN gana 17 %** bajo el mismo protocolo de selección.

Matices que el informe debe declarar:

- Es un **máximo sobre ~20 corridas** con coberturas distintas de (n, λ,
  device) y elegido *después* de ver los resultados (sesgo de selección).
- La correlación loss↔L2 es alta porque el calor 1D es un problema **bien
  condicionado**; en problemas rígidos la loss puede bajar con la solución
  equivocada y la selección por pérdida deja de ser fiable.
- La clásica también mejora al seleccionar semillas, pero su varianza es
  menor, así que el margen de "mejor de k" favorece a la FNN precisamente
  porque es más dispersa.

### 10.4 Respuesta corta

1. **No es ruido**: 1 de 11 pares a favor de la FNN, p = 5e-4, ~30 % en
   mediana a favor de la clásica (con n=4).
2. **Sí existe una FNN que gana a todo** (n=5, λ=10: 4.355e-4), pero es la
   cola de la distribución: 2/20 corridas superan la mediana de la clásica.
3. **No es una lotería ciega**: la pérdida de entrenamiento ordena los runs
   (r = 0.99), así que sin oráculo se puede seleccionar el buen run; con el
   mismo presupuesto de selección la FNN gana 17 %.
