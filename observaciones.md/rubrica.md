Proyectos de replicación en computación cuántica (arXiv 2026) 

# Proyectos de replicación en computación cuántica (arXiv 2026) 

Nov 18, 2026 · @Alcides Montoya Cañola 

Diez proyectos de replicación, cada uno basado en un paper reciente de arXiv y ejecutable en un simulador cuántico, en cuatro categorías. 

## Los 10 proyectos 

Diez papers de arXiv de 2025 y 2026, repartidos en cuatro categorías. Cada estudiante elige uno y trata de replicar sus resultados principales en un simulador. La dificultad es una estimación a partir de los abstracts: confirmen en el paper antes de elegir. 

|#|Categoría|Paper (autores, arXiv)|Qué replicar|Dificultad|
|---|---|---|---|---|
|1|QPINN|Tran et al.,<br>arXiv:2602.14596|PINN cuántico con<br>embedding entrenable<br>para una EDP parabólica<br>(ecuación del calor)|Media|

## Ruta de cuatro semanas 

1. **Semana 1: lectura y elección.** Leer el paper completo y reproducir la figura o tabla más simple. Entregable: nota de una página con el modelo, los parámetros y las dudas. Criterio de paso: explicar el circuito o el Hamiltoniano del paper sin mirar el texto. 

2. **Semana 2: implementación mínima.** Programar la versión más pequeña en el simulador (Qiskit con Aer, PennyLane o Stim, según el tema). Entregable: notebook que corre de principio a fin con semilla fija. 

3. **Semana 3: replicación.** Obtener los resultados principales y compararlos con el paper. Entregable: tabla de replicación (valor reportado frente a valor obtenido) y un análisis de las discrepancias. 

4. **Semana 4: aporte propio.** Hacer una extensión: otra variante, sensibilidad a parámetros o un ruido adicional. Entregable: notebook final, presentación de 10 minutos e informe corto. 

Page 2 of 5 

Proyectos de replicación en computación cuántica (arXiv 2026) 

Los estudiantes deben entregar el código en un repositorio de GitHub Classroom, con un README que indique cómo correrlo. 

## Guía por proyecto 

Cada guía resume el paper y dice qué replicar y qué aporte proponer. Las guías se basan en los abstracts: el estudiante debe confirmar los detalles en el paper completo. 

### QPINNs 

1. **Tran et al. (arXiv:2602.14596).** Comparan dos PINNs cuánticos con embedding entrenable: uno usa una red clásica para generar el mapa de características y otro usa un circuito paramétrico. _Replicar:_ resolver la ecuación del calor 1D con ambas arquitecturas y comparar el error con una PINN clásica. _Aporte:_ cambiar el número de qubits y medir el efecto en el error. 

2. **Chen et al. (arXiv:2506.23246).** QPINN para las ecuaciones de Maxwell 2D, con diseño del circuito y mitigación de barren plateaus. _Replicar:_ un caso reducido (1D o pocos qubits) y el gradiente de la pérdida para detectar barren plateaus. _Aporte:_ comparar dos inicializaciones de parámetros. 

3. **Wang et al. (arXiv:2604.03346).** QPINN para una EDP de optimización de portafolio. _Replicar:_ la red cuántica sobre la EDP y su error frente a la solución de referencia. _Aporte:_ cambiar la condición de frontera y medir el efecto. 

### Control cuántico 

4. **Dall'Ara et al. (arXiv:2603.08948).** Pulsos aleatorios agrupados en capas, con RALLY_T (optimiza duraciones) y RALLY_A (optimiza un factor de escala). _Replicar:_ la síntesis de una compuerta en un qubit con ambos métodos, comparada con un GRAPE sencillo. _Aporte:_ graficar el número de parámetros frente a la fidelidad. 

5. **Song (arXiv:2603.13020).** Diseño de pulsos con restricciones de ancho de banda y suavidad mediante ADMM proximal. _Replicar:_ pulsos optimizados para un qubit con y sin restricciones, y la fidelidad resultante. _Aporte:_ barrer el ancho de banda y graficar el compromiso entre fidelidad y suavidad. 

### Corrección de errores 

6. **Baity et al. (arXiv:2602.06202).** Mapean errores inducidos por radiación a un canal de error y simulan un surface code sencillo. _Replicar:_ el surface code de distancia 3 con ese ruido y su tasa de error lógico. _Aporte:_ variar la tasa de error y estimar un umbral aproximado. Stim sirve para la simulación. 

Page 3 of 5 

Proyectos de replicación en computación cuántica (arXiv 2026) 

7. **Garner et al. (arXiv:2512.09189).** Modelo exacto y estabilizador de relajación térmica (amplitud y defasaje) para T2 menor o igual que T1. _Replicar:_ el canal combinado en un código de repetición, comparado con la aproximación de Pauli twirling. _Aporte:_ mostrar en qué rango de T2/T1 falla esa aproximación. 

### Nuevos algoritmos 

8. **Sambasivam et al. (arXiv:2603.02305).** TIMES-ADAPT: evolución temporal en subespacios de baja energía con circuitos de profundidad fija. _Replicar:_ la dinámica de un Hamiltoniano pequeño, con estado inicial en la base de energía y en la base computacional. _Aporte:_ medir la fidelidad frente a la profundidad. 

9. **Shoji et al. (arXiv:2603.06013).** VQOS: operador de evolución en circuitos de hasta cinco veces menos profundidad que Trotter. _Replicar:_ el operador de un sistema cerrado pequeño, comparando la profundidad con Trotter. _Aporte:_ variar el tiempo de evolución y medir el error del operador. 

10. **Park et al. (arXiv:2509.06360).** Simulación variacional en subespacio con cota inferior de fidelidad. _Replicar:_ el entrenamiento sobre varios estados iniciales y la verificación de la cota. _Aporte:_ comprobar si la cota sigue siendo válida al cambiar el Hamiltoniano. 

## Evaluación 

La nota combina tres entregables. Los pesos son una propuesta: ajústenólos antes de comenzar. 

| Entregable | Peso | Qué se evalúa |
| :--- | :--- | :--- |
| Presentación a los compañeros (10 minutos y 5 minutos de preguntas) | 25 % | Claridad del problema, replicación y aporte propio |
| Informe final (paper corto, 6 a 8 páginas) | 50 % | Rigor de la replicación, aporte, discusión y redacción |
| Repositorio de código (GitHub Classroom) | 25 % | Que corra desde cero, semilla fija, README claro |
```[cite: 1]

### Estructura del informe final 

El informe es un paper corto, escrito por el estudiante, que cuenta la experiencia: 

1. **Título y resumen** (150 palabras como máximo). 

2. **Introducción:** problema, paper elegido y por qué. 

3. **Modelo y métodos:** lo que el paper propone, con sus ecuaciones o circuitos. 

4. **Replicación:** tabla con el valor reportado y el valor obtenido. 

5. **Aporte propio:** la extensión de la semana 4 y su resultado. 

6. **Discusión:** discrepancias, limitaciones del simulador y del método. 

7. **Conclusiones:** qué aprendió el estudiante y qué cambiaría. 

8. **Referencias:** el paper original y las herramientas usadas. 

## Fuentes 

Enlaces tomados de resultados de búsqueda y de sus resúmenes en arXiv. Antes de asignarlos, abra cada enlace y confirme título, autores y fecha. 

- Tran et al., arXiv:2602.14596: https://arxiv.org/abs/2602.14596 

- Chen et al., arXiv:2506.23246 (versión 2, marzo de 2026): 

- https://arxiv.org/abs/2506.23246 

- Wang et al., arXiv:2604.03346: https://arxiv.org/abs/2604.03346 

- Dall'Ara et al., arXiv:2603.08948 (versión aceptada en PRX Quantum): https://arxiv.org/abs/2603.08948 

- Song, arXiv:2603.13020: https://arxiv.org/abs/2603.13020 

- Baity et al., arXiv:2602.06202: https://arxiv.org/abs/2602.06202 

- Garner et al., arXiv:2512.09189: https://arxiv.org/abs/2512.09189 

- Sambasivam et al., arXiv:2603.02305: https://arxiv.org/abs/2603.02305 

- Shoji et al., arXiv:2603.06013: https://arxiv.org/abs/2603.06013 

- Park et al., arXiv:2509.06360 (versión 4): https://arxiv.org/abs/2509.06360 

Page 5 of 5 

