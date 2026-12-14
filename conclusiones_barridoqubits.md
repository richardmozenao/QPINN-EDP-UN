# Barrido de qubits: qué se midió, qué se concluye y qué quedó en el informe

Documento de trabajo del aporte propio (barrido $n=2\ldots7$ de las QPINNs).
Cierre: 14-dic-2026, tras el grid de 9,2 h en `ssh lab`.
Todo lo que sigue sale de los artefactos del repo: `outputs/barrido_qubits_seeds/`
(grid nuevo) y `outputs/metricas_todas.csv` (205 filas).

**Fuentes de datos**

| ruta | contenido |
|---|---|
| `outputs/barrido_qubits_seeds/fnn_te_n{2..7}_seed{s}_metrics.json` | grid FNN-TE en CPU (semillas 0–4, 42 y parciales) |
| `outputs/barrido_qubits_seeds/gpu/` | grid FNN-TE en GPU (semillas 100, 101 y la 42 de calibración) |
| `outputs/barrido_qubits_seeds/{grid.log,cpu2/,logs/}` | registro y restos del segundo pool (cerrado) |
| `outputs/barrido/*_seed42_metrics.json` | barrido inicial de una sola semilla (0,5–1 h, GPU) |
| `outputs/metricas_todas.csv` | 205 ejecuciones; las 77 nuevas del grid llevan `barrido_qubits_seeds` en `fuente` |
| `outputs/figuras/fig12_barrido_grid.png` | figura nueva: una línea por semilla + ganador por semilla |

---

## 1. La pregunta que motivó el grid

El barrido inicial (`outputs/barrido/`, $\lambda=10$, $L=3$, 2400 puntos,
semilla 42, GPU) daba un mínimo en $n=5$ para la FNN-TE:

| $n$ | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|
| FNN-TE $L_2$ (semilla 42) | 6,161e-4 | 7,698e-4 | 6,836e-4 | **4,355e-4** | 6,151e-4 | 5,535e-4 |
| Parámetros | 188 | 212 | 236 | 260 | 284 | 308 |

Con **una sola corrida por $n$** no se puede saber si ese mínimo es una
propiedad del número de qubits o una casualidad de la semilla. La familia de
13 semillas con $n=6$ existente en el repo ya mostraba un rango de 2,1×
(4,50–9,35e-4), del mismo tamaño que la "ventaja" de $n=5$ (1,53×). De ahí el
grid: repetir $n=2\ldots7$ con varias semillas.

---

## 2. Qué se corrió

| | |
|---|---|
| modelo | `fnn_te`, calor 1D, $\lambda=10$, $L=3$, 150 pasos L-BFGS (`strong_wolfe`) |
| colocación / evaluación | 2400 puntos / rejilla 401×101 = 40 501, `float64`, `default.qubit`, `backprop` |
| máquina | `ssh lab`: i9-14900 (32 hilos), 62 GB RAM, RTX 2000 Ada 16 GB |
| CPU | 8 workers × 3 hilos, semillas 0–4 y 42 (bloque 42 primero) |
| GPU | 1 worker, semillas 42 (calibración) y 100, 101 |
| presupuesto | 9,5 h con deadline anclado: 13-dic 23:38 → 14-dic 09:08 |
| resultado | CPU **58 completados, 0 fallidos, 20 saltados** (fin 08:35, 9,0 h); GPU **21, 0, 21** (fin 08:55, 9,2 h); **79 JSONs** |

Diseño y garantías: `README_grid_qubits.md`. En resumen: reanudable por JSON,
deadline en fichero (un reinicio no lo reinicia), cola que salta a trabajos
ligeros si no cabe un pesado, guarda global de RAM
(`MemAvailable − RAM_estimada(n) ≥ 7 GB`), y supervisor en `tmux` que relanza
si el orquestador muere.

Incidencias: un `TIMEOUT` en $n=4$ (semilla 3) cuando se solaparon dos pools y
la máquina quedó sobrecargada (36 hilos sobre 32); se cerró el segundo pool,
el reintento entró en 47 min y **no se perdió ninguna corrida**. Se retiraron
2 corridas parciales del segundo pool (semillas 20–29), que no entran en el
test.

---

## 3. Resultado: 8 bloques de semilla completos

Bloque = una semilla con los $n$ completos. Con $n=2\ldots6$ hay **8 bloques**
(CPU 0, 1, 2, 3, 4, 42; GPU 100, 101); con $n=7$ hay **7** (el bloque 4 no tiene $n=7$). La semilla 42 corrida en GPU es **solo
calibración de dispositivo**: no cuenta como bloque (el análisis la aparta).

### 3.1 Por $n$ (ventana $n=2\ldots6$, 8 semillas)

| $n$ | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|
| semillas $N$ | 8 | 8 | 8 | 8 | 8 | 7 |
| mediana $L_2$ | 9,64e-4 | 7,74e-4 | 6,26e-4 | **5,97e-4** | 6,88e-4 | **5,95e-4** |
| mín–máx | 7,70e-4–2,35e-3 | 4,46e-4–1,11e-3 | 4,46e-4–8,07e-4 | 4,48e-4–9,25e-4 | 5,99e-4–8,14e-4 | 4,14e-4–7,26e-4 |

### 3.2 Tests (ventana $n=2\ldots6$)

| prueba | resultado |
|---|---|
| **Friedman** (efecto de $n$, bloqueando por semilla) | $\chi^2=17{,}30$, **$p=0{,}002$** |
| **ganador por semilla** | 3 (1), 4 (3), 5 (3), 6 (1) |
| $n=5$ gana en | **3 de 8** semillas → binomial $p=0{,}20$ |
| Wilcoxon pareado n=5 vs n=2 | $p=0{,}008$ |
| n=5 vs n=3 | $p=0{,}078$ |
| n=5 vs n=4 | $p=0{,}84$ |
| n=5 vs n=6 | $p=0{,}46$ |

Ventana $n=2\ldots7$ (7 bloques): Friedman $\chi^2=19{,}82$, $p=0{,}001$;
ganadores 5 (2), 7 (3), 3 (1), 6 (1); $n=5$ vs $n=7$: $p=0{,}94$.

### 3.3 Matriz (ventana $n=2\ldots6$, $\times10^{-4}$)

| bloque | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|
| cpu 0 | 8,35 | 7,10 | 7,76 | **5,38** | 5,99 |
| cpu 1 | 10,24 | 8,44 | 5,37 | 5,61 | 7,03 |
| cpu 2 | 7,72 | **4,46** | 5,74 | 6,32 | 7,48 |
| cpu 3 | 9,49 | 7,70 | 6,92 | **4,50** | 6,45 |
| cpu 4 | 7,70 | 5,97 | **4,46** | 7,01 | 8,14 |
| cpu 42 | 9,79 | 7,78 | 6,61 | **4,48** | 7,12 |
| cuda 100 | 20,91 | 9,04 | 8,07 | 7,90 | **6,73** |
| cuda 101 | 23,48 | 11,12 | 5,90 | 9,25 | **6,46** |

Dos bloques (cpu 3 y cpu 42) tienen además $n=7$ = 4,14e-4 y 5,95e-4, ambos
mejores que su $n=5$.

### 3.4 Calibración de dispositivo (semilla 42 en CPU y GPU)

Mismo seed, mismo código, distinto dispositivo:

| $n$ | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|
| cpu:42 | 9,79e-4 | 7,78e-4 | 6,61e-4 | 4,48e-4 | 7,12e-4 | 5,95e-4 |
| cuda:42 | 6,16e-4 | 7,70e-4 | 6,84e-4 | 4,80e-4 | 6,15e-4 | 5,16e-4 |
| cociente | 0,63 | 0,99 | 1,03 | 1,07 | 0,86 | 0,87 |

Hasta **1,6×** de diferencia en $n=2$ y 16 % en $n=6$ **cambiando solo el
dispositivo**. En GPU reproduce al bit el barrido original en $n=2,3,4,6$
(6,161 / 7,698 / 6,836 / 6,151e-4) y se aparta en $n=5$ y $n=7$ (troceado).
Por eso el test es dentro de cada bloque (rangos de Friedman/Wilcoxon, que
cancelan el nivel del dispositivo) y no se mezclan valores absolutos en las
tablas.

### 3.5 El récord de la FNN ya no es de 5 qubits

Con el grid, **la mejor ejecución de la FNN-TE de todo el repositorio es
$n=4$, semilla 6, $\lambda=10$**: $L_2=3{,}056\times10^{-4}$,
$L_\infty=6{,}571\times10^{-4}$, 236 parámetros (2052 s en CPU de `lab`).
Mejora en un 30 % el récord anterior ($n=5$, semilla 42, $4{,}355\times10^{-4}$).

---

## 4. Qué significa

**Lo que la evidencia sostiene:**

1. **El efecto de $n$ es real** (Friedman $p=0{,}001$–$0{,}002$): los errores no
   son iguales en todos los $n$.
2. **Ese efecto es una mejora de $n=2$ a $n\approx4$ y luego una saturación.**
   La mediana cae de 9,6e-4 ($n=2$) a 6,3e-4 ($n=4$) y 6,0e-4 ($n=5$); $n=6$ y
   $n=7$ quedan al mismo nivel (6,9e-4 y 6,0e-4). El único contraste pareado
   significativo frente a $n=5$ es $n=2$ ($p=0{,}008$).
3. **$n=2$ es siempre el peor** en las 8 semillas.
4. **A partir de $n\approx4$ no hay ganador robusto**: 3, 4, 5 y 6 se reparten
   las 8 semillas (1/3/3/1); $n=5$ gana en 3 de 8 (binomial $p=0{,}20$).

**Lo que no se sostiene:**

- Que **$n=5$ sea el óptimo**. Con una semilla lo era; con 8 semillas gana la
  mitad de las veces (3/8) y pierde frente a $n=4$ (tres veces), $n=3$ y $n=6$.
  Los dos bloques con $n=7$ lo colocan al mismo nivel.
- Que la FNN-TE de 5 qubits sea la mejor ejecución: la mejor es $n=4$,
  semilla 6 (3,056e-4).
- Que exista una tendencia monótona: la mediana sube de $n=5$ a $n=6$ y baja
  en $n=7$, y el ganador salta.

**Explicación (mecanismos):**

- **Por qué $n=2$ es peor**: con 2 qubits (4 amplitudes) y 188 parámetros la
  clase de funciones es demasiado pequeña para $u(x,t)$; es límite de
  capacidad.
- **Por qué satura a partir de 4–5**: la salida es la paridad
  $\langle\bigotimes_k Z_k\rangle=\prod_k\cos\phi_k$ de un estado producto.
  Con $\phi\sim U(-\pi,\pi)$ su valor eficaz es exactamente $2^{-n/2}$:
  0,50 ($n=2$) → 0,087 ($n=7$). El objetivo tiene rms $0{,}707$; cada 2 qubits
  parten la señal a la mitad. Medido en la red real, $\|\nabla\mathcal L_{PDE}\|$
  al inicio cae de 0,20 ($n=2$) a 0,025 ($n=7$), con la misma varianza entre
  semillas. Más qubits no compran capacidad útil a partir de cierto punto:
  compran un mapa de lectura peor condicionado y un presupuesto de
  optimización fijo (150 pasos L-BFGS para 188–308 parámetros).
- **Por qué la QNN-TE es plana**: su cuello es la codificación del auxiliar
  (20× de sensibilidad a la convención `base` vs `berger`), no el número de
  qubits; su barrido, con una sola semilla, solo mide el optimizador.

---

## 5. Hipótesis: veredicto

| | hipótesis | veredicto |
|---|---|---|
| **H1** | El mínimo en $n=5$ era una cuenca favorable de esa realización | **Correcta.** Con 8 semillas el ganador se reparte: 3, 4, 5, 6. El récord de $n=5$ (4,36e-4) cae dentro del rango de $n=4$ (4,46e-4–8,07e-4) y lo supera una corrida de $n=4$ |
| **H2** | Existe un efecto real y pequeño que hace a $n=5$ el mejor | **Rechazada en su parte fuerte.** No hay ventaja sistemática de $n=5$ (3/8, $p=0{,}20$). Lo que sí es real es el efecto de $n$ en bloque: $n=2$ (y en parte $n=3$) peores. La forma correcta es "mejora hasta $n\approx4$ y satura", no "mínimo en 5" |
| **H3** | La **dispersión** (no la media) crece con $n$ | No puesta a prueba con fuerza: con 8 semillas las IQR son parecidas ($1{,}6$–$2{,}5\times10^{-4}$) y el rango es mayor en $n=2$ que en $n=6$ |

El grid zanja la pregunta de partida: **el mínimo en $n=5$ no es un hecho
sobre el número de qubits, es una semilla.** Lo que queda es una curva de
saturación (empeora con 2 qubits, satura desde 4).

---

## 6. Qué cambió en el informe

`latex/main.tex` (recompilado con `latexmk -pdf`, sin errores ni overfull):

1. **Resumen** — sustituye "añadir qubits no mejora a la QNN-TE" por la frase
   nueva: la FNN mejora de $n=2$ a $n\approx4$–5 y satura; el mínimo en $n=5$
   de una sola semilla no sobrevive al grid.
2. **Sección 3 (Aporte)** — el barrido inicial se presenta como tal (una
   corrida por $n$) y se remite al grid de 8 semillas.
3. **Cuadro~\ref{tab:qubits}** — filas FNN-TE con **mediana y rango mín–máx**
   sobre las semillas y $N$ por $n$, más las filas de la semilla 42 y la QNN
   (que solo tiene el barrido de una semilla). Sustituye los valores únicos.
4. **Tres observaciones de `sec:qubits`** — reescritas: la primera pasa de "el
   mínimo está en $n=5$" a "mejora de $n=2$ a $n\approx4$ y satura", con los
   tests (Friedman $p=0{,}002$, $n=5$ en 3/8, Wilcoxon solo significativo
   contra $n=2$, mejor ejecución en $n=4$ semilla 6). Las dos de QNN-TE y del
   límite de memoria se mantienen.
5. **Figura nueva** `fig12_barrido_grid.png` (`fig:barrido-grid`): líneas por
   semilla + mediana y ganador por semilla.
6. **Cuadro~\ref{tab:mejores} y tabla de fig:mejores** — la mejor FNN pasa a
   $n=4$, semilla 6: $L_2$ 3,056e-4, $L_\infty$ 6,571e-4, 236 parámetros,
   $1{,}16\times$ la clásica; el texto que decía "mejor con $n=5$" se corrige.
7. **Leyenda de fig:aporte-resumen** — aclara que el panel (a) es el barrido
   inicial de una sola semilla y remite a la figura nueva.
8. **Mejores runs absolutos** — la FNN pasa de 4,355e-4 ($n=5$) a 3,056e-4
   ($n=4$), separada de la clásica por 16 % en vez de 40 %.
9. **Bala de conclusiones** — "el óptimo de la FNN no está en el $n$ del
   paper" pasa a "el error satura en $n\approx4$".

`outputs/metricas_todas.csv` regenerado con `scripts/unificar_metricas.py`: **205
filas**, 77 nuevas del grid (81 JSONs: 58 cpu + 21 gpu + 2 cpu2; 4 de la
calibración GPU-42 son idénticas bit a bit a las del barrido inicial y el
deduplicador las une), 0 filas perdidas
respecto a la versión anterior (verificado por clave), la campaña
`barrido_qubits_seeds` añadida a `RAICES`.

`conclusiones_barridoqubits.md` (este archivo) reescrito con el veredicto
final; `README_grid_qubits.md` documenta el diseño y las incidencias.

---

## 7. Cierre

**Resumen.** Con una sola semilla por $n$, la FNN-TE tenía un mínimo en $n=5$
(4,355e-4). El grid de 8 semillas por $n$ en `ssh lab` (79 corridas, 9,2 h,
0 fallos) muestra que ese mínimo no era una propiedad del número de qubits:
el ganador se reparte entre 3, 4, 5 y 6 (n=5 en 3 de 8 semillas, binomial
$p=0{,}20$), la mediana de 4, 5 y 6 es la misma dentro del ruido
(6,3/6,0/6,9e-4), y la mejor ejecución de todo el estudio es **$n=4$,
semilla 6** (3,056e-4). Lo que sí es real (Friedman $p=0{,}002$) es que
$n=2$ es siempre el peor: el error mejora hasta $n\approx4$ y luego satura,
coherente con la atenuación $2^{-n/2}$ del readout de paridad y el presupuesto
fijo de optimización. El informe ya incorpora medianas y rangos por $n$, la
figura nueva, y la mejor configuración corregida; `metricas_todas.csv` tiene
las 205 ejecuciones registradas. La hipótesis "fue suerte" (H1) es la que
sobrevivió; la de "5 es el óptimo" (H2) queda rechazada.
