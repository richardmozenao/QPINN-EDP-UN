# Metodología: búsqueda de configuración y depuración del QNN

> Documenta el **proceso** (cómo se halló el mejor λ, cómo se diagnosticó y
> se intentó arreglar la QNN-TE), separado de los *resultados* (§4–§6 de
> `observaciones.md`) y del *plan* (`plan.md`). Fecha: 12–13 de dic-2026.
> Scripts citados en `diagnosticos/` (reproducibles desde el repo).

## 0. Principios que gobernaron todo el proceso

1. **Barato primero:** todo diagnóstico se hizo con el modelo más barato
   (classical) o con tests cortos antes de tocar el cuántico o la GPU.
2. **Un cambio a la vez:** cada fase aisló UNA hipótesis (λ, nº de puntos,
   capacidad, init, encoding) con todo lo demás fijo.
3. **Criterio de decisión explícito antes de correr:** cada fase define
   "¿qué resultado implica qué acción?" antes de gastar cómputo.
4. **Reproducibilidad:** semillas fijas (42/43/44), `float64`, L-BFGS
   `strong_wolfe` 150 iters, evaluación en rejilla 401×101 **independiente**
   del entrenamiento. Resultados crudos en `outputs_sens/`, `outputs_diag/`
   (omarchy) y `outputs_previos/` (backups ×2).

## 1. Fase A — Auditoría del paper (detalle: `observaciones.md` §5)

Lectura del PDF incluyendo figuras a 600 dpi. Determinó **qué se puede
comparar y qué no**:

- **U_var verificado gate a gate** en Figs. 2-3 = nuestro `make_qnode` ✓.
- **No reportados:** puntos de colocación 1D, λ_BC/λ_IC, transformación
  ⟨Z⟩→φ, init de parámetros, L exacto, encoding del circuito auxiliar QNN.
- **Contradicción de métrica** del propio paper (texto "absolute" vs pies de
  figura "relative") → se reportan ambas convenciones.
- **Decisión:** λ=100 inicial (heredado de `references/te-qpinns`), 2400
  puntos, n=4/L=3 (escala realista del equipo, AGENTS §7).

## 2. Fase C — Cómo se halló el mejor λ (sensibilidad λ × N)

**Hipótesis:** el error residual podía deberse a λ o a la cantidad de puntos
de colocación (parámetros no reportados por el paper).

**Diseño:** modelo **classical** (barato: ~0.5 s/iter en GPU) como
sondeo, semilla 42, 150 iters, todo lo demás fijo en la config oficial.
Rejilla geométrica alrededor del valor heredado (λ=100):

| λ \ N | 2 400 | 10 000 | 50 000 |
|---|---|---|---|
| 10 | **5.25e-4** | 5.70e-4 | — |
| 30 | 7.48e-4 | 7.43e-4 | — |
| 100 | 1.56e-3 (oficial) | 1.16e-3 | 8.88e-4 |
| 1000 | 3.07e-3 | — | — |

(L2 relativo en la rejilla de evaluación.)

**Lectura:**
- **λ es la palanca fuerte** (5.25e-4 vs 3.07e-3 = 6× entre λ=10 y λ=1000);
  **N casi no importa** (2.4k → 50k mejora solo 1.8×, a 20× de costo).
- Curva en U: λ=10 es el mejor de la rejilla; λ=30 ya empeora.
- **Decisión (criterio previo: "mejor L2 a costo fijo"):** λ=10, N=2400
  congelados para la corrida nocturna.

**Validación cruzada en los cuánticos** (mismo protocolo):

| Modelo | λ=100 (oficial) | λ=10 | Paper |
|---|---|---|---|
| fnn_te | 1.82e-3 | **6.84e-4** | 9.72e-4 → **mejor que el paper** |
| qnn_te | 1.173 | 1.10 | 3.38e-3 → **no se arregla con λ** |

→ λ=10 mejora al híbrido por encima del paper, pero **no toca el problema
del QNN** (fase B).

**¿Por qué gana la clásica en λ=10 (con n=4)?** Cinco datos que el informe
debe reportar juntos (detalle completo en `observaciones.md` §9): (i) el propio
paper gana por solo **7%** a favor de la FNN-TE **y pierde L∞ por 14%**;
(ii) el ruido de semilla **no** explica nuestra brecha a λ=10: con 4 semillas
pareadas la clásica gana **4/4 en L2** (márgenes 1.09×–1.33×) y las
distribuciones no se solapan (clásica 5.21–5.67e-4, FNN 6.16–6.91e-4),
aunque **la dispersión depende de λ** (±6% a λ=10 frente a ~2× a λ=100, que es
de donde salía la lectura previa de "empate"); (iii) el "empate" a λ=30 **no
existe como régimen**: con 7 semillas la FNN gana **1/7** y en media pierde
1.54×; seed42 era simplemente **la peor semilla de la clásica** (7.49e-4
frente a su mediana de 5.69e-4). Lo reportable de λ=30 es que la clásica se
vuelve frágil ahí (dispersión 1.76× en L2 frente a 1.09× a λ=10), no que
empaten; (iv) el barrido a λ=100 es
no-monotónico en n (mejor n=5); (v) **con n=6 —el n del paper— la FNN le gana
a la clásica**: 4.888e-4 vs 5.248e-4 (6.9% mejor en L2, 1.9% mejor en L∞,
284 vs 7 851 parámetros), con un cociente FNN/clásica de **0.9314 frente al
0.9315 del paper**. El nº de qubits = nº de ángulos del embedding es la
palanca estructural; con n=4 el híbrido pierde.

Conclusión operativa: **la arquitectura del paper se reproduce en dirección y
magnitud, pero solo con su n=6**; el margen del 7% no es robusto frente a λ
ni frente a la semilla, y con n=4 el híbrido pierde 30%. Para medir la
estabilidad de todo esto hay **dos bloques de semillas pareadas** (§9.6):
λ=10 local (cerrado: clásica 4/4 con n=4) y **el grid de `lab` con n=6**
(22 semillas a λ=30 + 8 a λ=10, en curso).

## 3. Fase B — Forense: por qué la QNN-TE está estancada

Secuencia de tests, cada uno diseñado para descartar/confirmar UNA causa:

| Test | Pregunta | Resultado | Conclusión |
|---|---|---|---|
| **B1** desglose de la loss | ¿dónde se va la pérdida? | 95% es residuo PDE; BC 2e-7 e IC 8.7e-4 cumplidos; corr(pred,ref)=−0.008 | **falsa** la hipótesis u≡0; el modelo cumple BC/IC y no la PDE |
| **B0** RMS(u_t) en el init | ¿la representación ya nace oscilando? | qnn 0.88 vs fnn 0.16 (solución real 0.022) | la codificación temporal del aux ya genera oscilación sin entrenar |
| **B2a** gradientes en el init | ¿gradiente muerto? | θ_emb 5.2e1, θ_var 3.9e1 | sanos |
| **B2b** gradientes en la meseta | ¿falla el line search? | ambos grupos **~1e-6** (fnn entrenado: 2.5e-3) | **mínimo local real**, no fallo de optimización |
| **B3a** fit de u_exact **sin PDE** | ¿capacidad de representación? | **qnn L2=0.252 vs fnn 1.28e-3**; el fit qnn tiene RMS(u_t)=3.27 (150× la real) | **de representación**: ni con la solución como dato puede representarla |
| **B3c** warm-start: PDE desde el fit bueno | ¿el optimizador lo salva? | vuelve a L2=1.172 en <25 iters | el foso 1.17 es atractor dominante de la loss |
| **B4** 5 semillas (0,1,2,7,53) | ¿mala suerte? | L2 ∈ [1.139, 1.171], todas iguales | **sistemático** |

**Dictamen:** el origen es la **representación del circuito auxiliar**
(encoding + transformación φ), no el optimizador, ni los qubits (barrido
§4 plano en n=2..8), ni hardware. Por tanto λ, semillas o más iteraciones
no lo arreglan → toca cambiar el **encoding** (fase B5).

**Control paralelo (mismo B4) — varianza de la FNN-TE:** el control
`fnn_te` con semillas distintas (42, 53) y corridas distintas dio
L2 = 1.82e-3, 3.32e-3, 3.63e-3 (λ=100) → **varianza ~2×** entre corridas
de la FNN-TE, contra **~1.5%** entre las 5 semillas del QNN. Lectura: la
brecha clásica (5.25e-4) vs FNN-TE (6.84e-4) en λ=10 es de 1.30× —
**dentro del ruido de semilla**, así que con 1 semilla cada uno están
empatadas; el QNN en cambio está estancado de forma sistemática (B1–B4
son una sola población). Este dato va al informe (Discusión).

## 4. Fase B5 — Búsqueda de mejores modelos de embedding QNN

**Hipótesis:** el paper no especifica el encoding del circuito auxiliar
(§5), así que la estructura que elegimos (`RY(πx)→RZ(πt)` una vez, todos los
qubits iguales) puede ser la causa. Si otro encoding publicado lo arregla,
el problema era nuestro y no del modelo.

**Fuentes consultadas** (en este orden):

1. `references/te-qpinns` (Berger et al. 2025) — código: datos **siempre en
   RY**, rescale [-0.95,0.95], reparto de coordenadas por qubit, init
   `torch.rand ∈ [0,1)`. Su repo **no** tiene embedding QNN-fully.
2. **arXiv:2602.09291** (Tran et al., trabajo previo de los mismos autores
   del paper que replicamos, ref. [3] del paper): **Fig. 3 = el circuito
   auxiliar QNN** — reparto por paridad (pares ← x̃ vía RX, impares ← t̃ vía
   RY), **re-uploading** (datos recodificados antes de cada capa), entradas
   normalizadas a [-1,1]² (t̃=2t−1), capas ajustadas al nº de parámetros de
   U_var. La transformación ⟨Z⟩→α **tampoco** la reportan.

**Diseño del test (métrica = el fit B3a, más rápido e inequívoco):**
ajuste de u_exact con MSE puro, 150 iters L-BFGS, mismos puntos semilla 7
y init semilla 42 en todas las variantes. **Umbral de éxito: L2 < 1e-2**
(el modelo casi-estático trivial ya daría ~1e-2, así que <1e-2 = "sí puede
representar la solución"). Las variantes que pasen, pasan a entrenamiento
PDE completo (150 iters, λ=10) para confirmar en la métrica final.

**Variantes** (solo cambia el circuito auxiliar; U_var idéntico):

| Variante | Qué prueba |
|---|---|
| `base` | control (= B3a: 0.252) |
| `init0` | θ_emb=0 (arranca casi-estático en t) |
| `init_small` | θ_emb ∈ U(0, 0.1π) (init chico tipo Berger) |
| `t_ry` | RZ(πt) → RY(πt) (el eje RZ nunca se usa para datos en las fuentes) |
| `reupload` | re-uploading del encoding base |
| `shallow` / `deep` | aux de 1 / 6 capas (¿capacidad?) |
| `berger` | convención completa Berger (RY + arccos + rescale 0.95 + paridad) |
| `tran` | **diseño exacto Fig. 3 de arXiv:2602.09291** |

Script: `diagnosticos/b5_ablations.py` (reanudable por CSV).

**Resultados del fit (13-dic, cierre):**

| Variante | fit L2 | vs umbral 1e-2 | Estado |
|---|---|---|---|
| `base` (control = B3a) | 2.52e-1 | 25× sobre | ✓ |
| `init0` (θ_emb=0) | 2.35e-1 | 24× sobre | ✓ (la init no importa) |
| `tran` (Fig. 3 arXiv:2602.09291) | **7.09e-2** | 7× sobre | ✓ (3.6× mejor que base, no pasa) |
| **`berger`** (convención references/te-qpinns) | **1.23e-2** | **1.2× sobre — el mejor** | ✓ (20× mejor que base) |
| FNN-TE (referencia sana) | 1.28e-3 | ✓ pasa | — |
| `init_small`, `t_ry`, `reupload`, `shallow`, `deep` | — | — | **abortadas** (E matado para liberar la máquina; prioridad a berger/tran) |

**Lectura:** ni siquiera el diseño de los autores (Tran) ni la convención de
Berger alcanzan el umbral de "representación sana", pero la convención de
Berger queda a 1.2× — el encoding importa 20×, la init no importa. Como el
fit es un proxy, las dos mejores variantes pasan a **etapa PDE** (la métrica
real): `berger` n=4 corriendo local, `tran` n=6 (config del paper) en omarchy.

## 5. Artefactos

| Qué | Dónde |
|---|---|
| Sensibilidad λ×N (Fase C) | `outputs_sens/` (omarchy), traídos con `pull_resultados.sh` |
| Multi-seed QNN (B4) | `outputs_diag/` (omarchy) |
| Forense B1 / diagnóstico B2-B3 | `diagnosticos/forense_qnn.py`, `diagnosticos/b23_diagnostico.py` |
| Ablations B5 | `diagnosticos/b5_ablations.py` + CSVs en `/tmp/opencode/b5_*.csv` |
| Backups de resultados oficiales | `outputs_previos/` (local + omarchy, verificados byte a byte) |
| Lanzador resiliente de corridas largas | `supervisar.sh` (reintentos, timeout, `notify-send`, `estado.txt`) |
