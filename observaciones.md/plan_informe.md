# Plan de temas — informe (`latex/main.tex`)

Lista maestra de **todo** lo que hay que tratar en el informe, incluidos los subtemas que
**no llevan subtítulo propio** (se tratan en el párrafo indicado). El orden sigue la
estructura de la rúbrica (`rubrica.md` → *Estructura del informe final*), y el objetivo es
un paper de **6–8 páginas**, cómodo de hojear: énfasis en figuras y resultados, todo lo
demás puntual.

Convención:
- ✅ = tiene `\subsection` propio en el `.tex`
- ¶ = se habla en un párrafo (sin subtítulo)

---

## 0. Título y resumen (≤ 150 palabras) — rúbrica 1

- ¶ Resumen: problema, las tres arquitecturas, resultado principal (orden
  `classical ≈ fnn_te << qnn_te`), aporte (barrido de qubits; extra: Fisher–KPP).

## 1. Introducción — rúbrica 2 (sin subtítulos)

- ¶ Problema: resolver EDPs con PINNs; la ecuación del calor como benchmark canónico.
- ¶ Paper elegido: Tran et al. (2026) y por qué (embedding entrenable, dificultad media).
- ¶ Qué es una QPINN y qué aporta explicarla a los compañeros (motivación).
- ¶ Objetivos: evaluar la metodología del paper + aporte propio (barrido de qubits;
  extra: Fisher–KPP y OU en ciencias de la vida).
- ¶ *Estructura del informe* — **descartado** (ahorra página; se hojea por el índice).

## 2. Modelo y métodos — rúbrica 3 y 4 (teoría del paper + aplicación)

**Parte teórica (sin subtítulos; un párrafo por tema):**

- ¶ **Referencias de implementación**: la PINN clásica se basó en el repositorio de
  Dagrada, la variante cuántica en el enfoque de Berger et al. + su repo
  (`dagrada_basic_pinn`, `berger2025_te_qpinns`, `berger2025_te_qpinns_repo`).
- ¶ Ecuación del calor 1D: dominio, $\alpha = 0.01/\pi$, Dirichlet homogéneo, IC.
  *(antes: «Ecuación del calor: dominio, parámetros y condiciones de frontera»)*
- ¶ Solución de referencia: método de líneas + RK45, validada contra la analítica.
- ¶ Representación paramétrica cuántica: rotaciones, ángulos $\phi_k \in [-\pi,\pi]$.
  *(antes: subtítulo propio)*
- ¶ Mecanismos de embedding: **FNN-TE** (2×10, Tanh → ×π) vs **QNN-TE** (circuito
  auxiliar con la misma profundidad que $U_{var}$).
- ¶ Diseño del circuito variacional: ansatz eficiente en hardware, codificación $R_y$,
  capas de rotaciones + entrelazamiento. *(antes: subtítulo propio)*
- ¶ Observable y mapeo de salida: $\bigotimes_k Z_k$, salida acotada en $[-1,1]$.
  *(antes: subtítulo propio)*
- ¶ Optimización informada por la física: $\mathcal{L} = \mathcal{L}_{PDE} + 100(\mathcal{L}_{BC}+\mathcal{L}_{IC})$,
  L-BFGS `strong_wolfe`, 150 épocas, `float64`. *(antes: subtítulo propio)*

**Parte de aplicación (subtítulos de la sección):**

### ✅ Comparación de ambas implementaciones

- ¶ Tabla *paper vs implementación* (`tab:config`, ya escrita): qué se reproduce tal
  cuál, qué se redujo y qué está asumido.
- ¶ **Métricas y protocolo**: `L2_rel`, $L_\infty$, loss final; 2 400 puntos de
  colocación; semilla 42; reproducibilidad byte a byte. *(antes: subtítulo propio)*
- ¶ **Hardware, software y tiempos** de entrenamiento (tabla desde
  `Obsidian/tiempos-hardware.md` §2–4). *(antes: subtítulo propio)*
- ¶ Recorte 4 qubits / 3 capas vs 6 qubits del paper, y qué queda pendiente.

### ✅ Valores reportados frente a valores obtenidos

- ¶ **Tabla principal de réplica**: PINN / FNN-TE / QNN-TE × (paper vs nosotros) ×
  ($L_2$, $L_\infty$, loss). *(antes: «Tabla de replicación…»)*
- ¶ Análisis del orden: FNN < PINN < QNN reproducido en loss; en $L_2$ empate técnico
  FNN vs clásica.

#### ✅ (sub-subtítulo) Figuras: curvas de pérdida y perfiles de error

- ¶ Figuras 4–6 (réplica 1D): curvas de loss, perfiles $u(x,t)$, error.
- ¶ Figuras del aporte y tabla de tiempos (si el espacio lo permite; si no, recortar
  aquí primero).

## 3. Aporte propio — rúbrica 5

> **Lo que pide la rúbrica (`rubrica.md`, guía QPINNs):** *«Aporte: cambiar el número
> de qubits y medir el efecto en el error.»* → **esto va primero y con subtítulo propio.**
> Fisher–KPP y OU son un **extra** propio (idea mía, no propuesto por el profesor);
> van después y más compactos.

### ✅ Efecto del número de qubits en el error (lo propuesto por el profesor)

- ¶ Barrido $n \in \{2,3,4,6\}$ sobre la ecuación del calor 1D, para las tres
  arquitecturas (PINN clásica, FNN-TE, QNN-TE); error $L_2$ y $L_\infty$ vs $n$.
- ¶ ¿Mejora la QNN-TE al ganar capacidad cuántica? Comparación de errores entre
  modelos a cada $n$ (aquí está el hallazgo principal del aporte).
- ¶ Costo del barrido: escalado medido 1,76 → 44,8 s/iter (n=2…6, CPU local; ver
  `Obsidian/tiempos-hardware.md` §5); presupuesto de tiempo y recortes.
- ¶ Estado de la corrida: parcial ($n \in \{2,3,4\}$); 6 qubits pendiente.
- ¶ (Opcional, si sobra página) 3 semillas para separar ruido de efecto real.

### ✅ Extra: segundo benchmark Fisher–KPP (idea propia, secundario)

- ¶ Por qué: rúbrica §8 sugiere ciencias de la vida; Fisher 1937 = dispersión de
  alelos. *(antes: «Segundo benchmark: EDPs de ciencias de la vida»)*
- ¶ Ecuación semilineal, dominio, IC/BC, solución exacta $a=\sqrt{r/6D}$, $v=5\sqrt{Dr/6}$.
- ¶ **Verificación del residuo antes de entrenar** (`max|R| ≈ 0`) y hallazgo del typo
  en Wikipedia ($c=5/6$ no cumple la EDP).
- ¶ Tabla de resultados OU + Fisher: loss, $L_2$, $L_\infty$ por modelo
  (desde `outputs_aporte/`); comparación con el calor: mismo patrón
  `classical ≈ fnn_te << qnn_te`.
- ¶ Diagnóstico QNN: 92–98 % de la loss = BC+IC; el embedding cuántico no fitea
  fronteras (misma historia que en el calor).

## 4. Discusión — rúbrica 6

### ✅ Discrepancias frente a los valores reportados

- ¶ Diferencias en 1D (config 4 vs 6 qubits, definición de métricas, magnitudes).
- ¶ El margen del propio paper entre PINN y FNN-TE era de solo 7 %.

### ✅ Límites del simulador, del optimizador y del circuito

- ¶ **La pérdida no mide la exactitud**: desglose PDE vs 100·(BC+IC); el ganador de
  cada término se da vuelta entre problemas. *(antes: subtítulo propio)*
- ¶ Mínimo local de la QNN: cumple la IC pero decae lineal en t (cruza cero en t=0.5).
- ¶ **Sensibilidad** a la semilla, al número de hilos y al hardware (nota GPU);
  6–16 % de variación con una sola semilla. *(antes: subtítulo propio)*
- ¶ **Conteos de parámetros**: errata sospechada (271 vs 7 851) o configuración no
  documentada; los 96 de la QNN sí se reconstruyen. *(antes: subtítulo propio)*
- ¶ Costo del simulador cuántico en CPU y qué cambiaría con más qubits.

## 5. Conclusiones — rúbrica 7 (sin subtítulos)

- ¶ Qué aprendí (el orden se reprodujo; la FNN-TE es eficiente en parámetros; la QNN
  falla por órdenes de magnitud). *(antes: subtítulo propio «Qué aprendí»)*
- ¶ Qué cambiaría (más semillas, 6 qubits/2D, $\lambda$ explícito). *(antes: «Qué cambiaría»)*

## Apéndice: Ornstein–Uhlenbeck (antes con subtítulos propios)

- ¶ Fokker–Planck con deriva lineal: ecuación, dominio truncado, solución de referencia
  analítica. *(antes: «Ecuación, dominio y solución de referencia»)*
- ¶ Resultados OU (tabla): en $L_2$ la FNN-TE gana (5,42e-4 vs 6,34e-4) y se reproduce
  el orden del paper. *(antes: «Resultados»)*

## 6. Referencias — rúbrica 8

- ✅ Paper original: `tran2026_te_qpinns` (Tran et al., arXiv:2602.14596, 2026).
- ¶ Herramientas: Dagrada `basic-pinn`, Berger et al. + repo `te-qpinns`, PyTorch,
  PennyLane, SciPy; y las del aporte (Fisher 1937, fórmulas de OU/Fisher verificadas).

---

## Recuento de subtítulos en el `.tex` (meta: ≤ 8)

1. Comparación de ambas implementaciones
2. Valores reportados frente a valores obtenidos
3. *(sub-subtítulo de 2)* Figuras: curvas de pérdida y perfiles de error
4. Efecto del número de qubits en el error *(lo propuesto por el profesor — va primero)*
5. Extra: segundo benchmark Fisher–KPP *(idea propia, secundario)*
6. Discrepancias frente a los valores reportados
7. Límites del simulador, del optimizador y del circuito

Secciones: Introducción · Modelo y métodos (teoría + comparación + valores obtenidos) ·
Aporte propio · Discusión · Conclusiones · Apéndice OU · Referencias.
