> **Instrucción para generación de figuras:** **NO** generes por tu cuenta las figuras de arquitectura ni los diagramas de circuitos cuánticos (Figuras 1, 2 y 3). Únicamente vamos a generar las figuras relacionadas con las soluciones de referencia y los resultados experimentales/métricas de nuestros modelos de redes neuronales (**Figuras 4 a 9, incluyendo explícitamente la Figura 4**).

El documento contiene **9 figuras** que ilustran la arquitectura del sistema híbrido, los circuitos cuánticos utilizados y los resultados numéricos para la ecuación del calor en 1D y 2D.

### Arquitectura y Circuitos Cuánticos *(No generar)*

* **Figura 1 (Página 2): Diagrama general de la arquitectura híbrida (TE-QPINN).**
  * Muestra el flujo de entrenamiento de abajo hacia arriba: comienza con los **puntos de colocación** (*Collocation Points*, graficados en una malla espacio-temporal $x \in [-1, 1], t \in [0, 1]$ diferenciando condición inicial, frontera e interior).
  * Estos puntos entran al bloque de **Circuitos Cuánticos**, dividido en tres etapas: *Embedding* (codificación), *Variational Layers* (capas variacionales) y *Measurements* (mediciones).
  * Con los valores esperados medidos se calcula la función de pérdida compuesta $\mathcal{L}(\theta, \Xi)$ (suma del residuo de la EDP, condición inicial y condición de frontera) y un optimizador clásico actualiza los parámetros mediante retropropagación ($\partial \mathcal{L} / \partial \theta$).

* **Figura 2 (Página 4): Circuito cuántico variacional para la ecuación del calor 1D.**
  * Diagrama de circuito cuántico de **6 qubits** ($q_0$ a $q_5$) que ilustra la etapa de codificación mediante compuertas de rotación $R_Y(\phi_i)$ seguidas de bloques variacionales repetidos compuestos por rotaciones parametrizadas ($R_X, R_Y, R_Z$) y compuertas de entrelazamiento CNOT en cascada.

* **Figura 3 (Página 4): Circuito cuántico de *embedding* para la ecuación del calor 2D.**
  * Diagrama de circuito cuántico de **4 qubits** ($q_0$ a $q_3$) que muestra la estructura del circuito auxiliar cuántico (usado en el enfoque *QNN-TE-QPINN*), compuesto por rotaciones iniciales $R_Y$ seguidas de capas con rotaciones parametrizadas y entrelazamiento CNOT.

---

### Resultados para la Ecuación del Calor en 1D *(Generar todas: Figuras 4, 5 y 6)*

* **Figura 4 (Página 4): Solución exacta de referencia en 1D (método RK45). *(Generar)***
  * Mapa de calor (*heatmap*) que muestra la evolución exacta de la temperatura $u(t,x)$ en el espacio $x \in [-1, 1]$ (eje vertical) a lo largo del tiempo $t \in [0, 1]$ (eje horizontal). Se observa una banda caliente (amarilla, valores cercanos a $1.0$) centrada en $x = 0.50$ y una banda fría (morada oscura, valores cercanos a $-1.0$) centrada en $x = -0.50$.

* **Figura 5 (Página 4, paneles `a` hasta `f`): Comparación de entrenamiento y error absoluto en 1D tras 150 épocas. *(Generar)***
  * Compara el desempeño durante el entrenamiento de los tres modelos: **PINN clásico** (`a`, `b`), **FNN-TE-QPINN** (`c`, `d`) y **QNN-TE-QPINN** (`e`, `f`).
  * **Columna izquierda (`a`, `c`, `e`):** Curvas de pérdida total (*Total Loss* en escala logarítmica vs. *Epoch*). FNN-TE-QPINN alcanza la pérdida más baja ($\sim 4.87 \times 10^{-6}$) convergiendo alrededor de la época 40, seguido por PINN ($\sim 8.95 \times 10^{-6}$), mientras que QNN-TE-QPINN desciende más suavemente hasta $\sim 1.34 \times 10^{-4}$.
  * **Columna derecha (`b`, `d`, `f`):** Mapas de calor del error absoluto $|u_{ref} - u_{pred}|$ en el dominio $(t, x)$. FNN-TE-QPINN mantiene errores mínimos en casi todo el dominio (pico máximo de $\sim 0.0020$), mientras que QNN-TE-QPINN presenta franjas horizontales de error más elevadas (hasta $\sim 0.00648$).

* **Figura 6 (Página 5, paneles `a` hasta `i`): Resultados de inferencia y métricas de error relativo en 1D. *(Generar)***
  * Matriz de $3 \times 3$ que evalúa las predicciones finales de **PINN** (`a`, `b`, `c`), **FNN-TE-QPINN** (`d`, `e`, `f`) y **QNN-TE-QPINN** (`g`, `h`, `i`).
  * **Primera columna (`a`, `d`, `g`):** Solución predicha $u(t,x)$, donde los tres modelos logran reproducir fielmente el patrón de bandas de la solución exacta de la Figura 4.
  * **Segunda columna (`b`, `e`, `h`):** Error relativo $L_2$. FNN-TE-QPINN obtiene el menor error ($9.7227 \times 10^{-4}$), superando al PINN ($1.0438 \times 10^{-3}$) y al QNN-TE-QPINN ($3.3843 \times 10^{-3}$).
  * **Tercera columna (`c`, `f`, `i`):** Error relativo $L_\infty$ (error máximo), mostrando la distribución espacial del peor error para cada arquitectura.

---

### Resultados para la Ecuación del Calor en 2D *(Generar todas: Figuras 7, 8 y 9)*

* **Figura 7 (Página 5, paneles `a` hasta `d`): Solución exacta de referencia en 2D (método RK45). *(Generar)***
  * Muestra cuatro instantáneas espaciales en el plano $(x, y) \in [-1, 1]^2$ de la difusión de un pulso gaussiano de calor en los tiempos: `a)` $t = 0.000$, `b)` $t = 0.039$, `c)` $t = 0.058$ y `d)` $t = 0.097$. Se aprecia cómo el pico central de temperatura (amarillo) se disipa radialmente y disminuye su amplitud máxima desde $1.0$ hasta menos de $0.30$.

* **Figura 8 (Página 6, paneles `a` hasta `f`): Comparación de entrenamiento y error absoluto en 2D tras 150 épocas. *(Generar)***
  * Evalúa la convergencia y el error espacial de **PINN** (`a`, `b`), **FNN-TE-QPINN** (`c`, `d`) y **QNN-TE-QPINN** (`e`, `f`).
  * **Columna izquierda (`a`, `c`, `e`):** Evolución de la pérdida total (*Total Loss*). FNN-TE-QPINN logra la mejor convergencia ($1.2013 \times 10^{-4}$), muy por encima del PINN clásico ($3.9738 \times 10^{-3}$) y del QNN-TE-QPINN (que se estanca alrededor de $1.63$).
  * **Columna derecha (`b`, `d`, `f`):** Mapas de calor del error absoluto en el plano $(x, y)$. Mientras que PINN y QNN-TE-QPINN concentran un error elevado en el centro (máximos de $0.0576$ y $0.054$), FNN-TE-QPINN reduce el error máximo en más de un orden de magnitud (hasta $0.00135$).

* **Figura 9 (Página 7, paneles `a` hasta `i`): Resultados de inferencia y distribución espacial del error en 2D. *(Generar)***
  * Matriz de $3 \times 3$ que compara la inferencia final de **PINN** (`a`, `b`, `c`), **FNN-TE-QPINN** (`d`, `e`, `f`) y **QNN-TE-QPINN** (`g`, `h`, `i`).
  * **Primera columna (`a`, `d`, `g`):** Predicción espacial $u(t,x,y)$. El modelo híbrido **FNN-TE-QPINN** (`d`) es el único que logra capturar claramente la simetría radial del foco de calor central, mientras que PINN (`a`) y QNN-TE-QPINN (`g`) presentan distorsiones diagonales o laterales y subestiman la amplitud.
  * **Segunda y tercera columna (`b`/`c`, `e`/`f`, `h`/`i`):** Mapas de error relativo $L_2$ y $L_\infty$. En todos los casos el error se concentra en un anillo/círculo central donde ocurre el mayor gradiente térmico, siendo FNN-TE-QPINN el de menor error global ($L_2 = 7.0962 \times 10^{-1}$, $L_\infty = 5.34 \times 10^{-1}$).

---

### Estado de generación (scripts en `scripts_figuras/`, PNGs en `outputs/figuras/`)

Los scripts son `fig04_referencia_1d.py`, `fig05_loss_error_1d.py` y
`fig06_inferencia_1d.py` (más el módulo compartido `common.py`). Cada uno
acepta `--problem all|heat|ou|fisher` y `--seed`, y genera por defecto los
**tres problemas** (calor 1D, Ornstein-Uhlenbeck/Fokker-Planck, Fisher-KPP),
aplicando el layout descrito arriba también a los dos problemas del aporte:

| Figura en el doc | Problema | Archivo generado | Estado |
|---|---|---|---|
| **Figura 1** (referencia exacta / RK45) | heat | `fig04_heat_seed42_reference_exact_solution_heatmap.png` | ✅ en `latex/main.tex` |
| **Figura 2** (4×3: pérdida / solución / error rel. / error absoluto por modelo) | heat | `fig02_heat_seed42_3models_loss_solution_errors.png` | ✅ en `latex/main.tex` |
| — (componentes de la Fig. 2, ahora fusionados) | heat | `fig05_heat_...`, `fig06_heat_...` | ⚠️ generadas, no usadas en el doc |
| Referencia + loss/error + inferencia | ou / fisher | `fig04/05/06_<ou|fisher>_...` | ⏸ generadas, fuera del doc (decisión pendiente; regenerar con el estilo actual si se incluyen) |
| Fig. 7 (instantáneas 2D) | heat 2D | — | ⏸ pendiente: no hay modelos 2D y `solve_heat_2d_rk45` no está implementado |
| Fig. 8 (loss + error 2D) | heat 2D | — | ⏸ pendiente: requiere entrenamiento 2D |
| Fig. 9 (inferencia 2D) | heat 2D | — | ⏸ pendiente: requiere entrenamiento 2D |

Notas de implementación:

* **Estilo (v2):** los títulos *dentro* de los PNG ya no incluyen números de
  figura (la numeración la asigna LaTeX en el documento). Esquema de color
  propio y distinto al del artículo: solución con `PuOr_r` (divergente
  naranja–azul centrado en blanco: naranja en $u = +1$ = calor, azul/morado en
  $u = -1$ = frío), errores con `YlOrRd` (secuencial cálido sobre fondo
  claro) y curvas de pérdida en terracota `#C44E25`.
* **Figura 2 = fusionada (v3):** `fig02_modelos_1d.py` genera la 4×3 —
  columnas = modelos ((a) PINN clásico, (b) FNN-TE-QPINN, (c) QNN-TE-QPINN);
  filas = pérdida total (log), solución predicha, error relativo $L_2$ y error
  absoluto. Reemplaza a las antiguas fig05 + fig06 en el documento (ahora son
  solo 2 figuras: referencia + esta).
* **Estado en `latex/main.tex`:** solo están incluidas las figuras del calor
  (numeradas 1–2 en el documento, §2.2), 6 páginas en total. Las de Fisher y
  OU se generaron (los PNG siguen en `outputs/figuras/`) pero están fuera del
  LaTeX por la longitud del informe (máximo recomendado: 8 páginas); decisión
  pendiente.
* Las curvas de pérdida de la columna izquierda de la Fig. 5 usan el eje
  **evaluaciones de L-BFGS** (columna `eval` de `<tag>_loss.csv`), no épocas:
  el CSV registra cada evaluación del closure, incluidos los intentos de la
  búsqueda de línea `strong_wolfe`.
* Columna 2 de la Fig. 6: error relativo $L_2$ punto a punto
  $|u_{ref}-u_{pred}|/\|u_{ref}\|_2$; el escalar $L_2$ global (el del paper)
  va en el título del panel. Columna 3: error absoluto, con $L_\infty$ global
  en el título (misma definición que `train.evaluate`).
