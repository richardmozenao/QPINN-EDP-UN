# Investigación — Aporte propio (Fase 5): dos EDPs de ciencias de la vida

> **Alcance:** este es el reporte de **investigación y verificación** de las dos EDPs elegidas
> como aporte propio (`Obsidian/plan.md`, sección "aporte propio").
> Los resultados de entrenamiento **no** están aquí: van en `outputs_aporte/*.csv`,
> `outputs_aporte/*_metrics.json` y en `plan.md`.
>
> **Código asociado:** `physics_aporte.py` (residuos, muestreo, solución exacta en torch),
> `reference_aporte.py` (rejilla de evaluación, truncamiento, cruce RK45),
> `test_aporte_residuo.py` (test del residuo previo al entrenamiento),
> `train.py --problem {heat,ou,fisher}`.

---

# Problema 1 — Ornstein–Uhlenbeck / Fokker–Planck con deriva lineal (`ou`)

## 1.1 Ecuación

**Forma general (Fokker–Planck para un proceso de Itô $dX_t = A(X_t)\,dt + \sigma\,dW_t$):**

$$
\frac{\partial p}{\partial t}
  = -\frac{\partial}{\partial x}\!\big[A(x)\,p\big]
    + \frac{\sigma^2}{2}\,\frac{\partial^2 p}{\partial x^2}
$$

**Aplicado al proceso de Ornstein–Uhlenbeck** $dX_t = -\theta\,(X_t - \mu)\,dt + \sigma\,dW_t$
(deriva lineal hacia la media $\mu$), con $D \equiv \sigma^2/2$:

$$
\boxed{\;
\frac{\partial p}{\partial t}
  = \theta\,\frac{\partial}{\partial x}\!\big[(x-\mu)\,p\big]
    + D\,\frac{\partial^{2} p}{\partial x^{2}} \;}
\qquad D = \frac{\sigma^{2}}{2}
$$

**Forma expandida usada en el residuo numérico** (con $\mu = 0$, que es el caso implementado):

$$
\frac{\partial p}{\partial t}
  = \underbrace{\theta\,p}_{\text{ganancia local}}
  + \underbrace{\theta\,x\,\frac{\partial p}{\partial x}}_{\text{advención por deriva}}
  + \underbrace{D\,\frac{\partial^{2} p}{\partial x^{2}}}_{\text{difusión}}
$$

**Lectura física de cada término:**

| Término | Significado |
|---|---|
| $\partial p/\partial t$ | tasa de variación temporal de la **densidad de probabilidad** $p(x,t)$ de encontrar al sistema en el estado $x$. |
| $\theta\,\partial_x[(x-\mu)p]$ | **término de deriva** (drift). Es $-\partial_x[J_{\text{drift}}]$ con flujo $J_{\text{drift}} = -\theta(x-\mu)p$: la deriva $-\theta(x-\mu)$ empuja la población hacia la media $\mu$ (*mean reversion*). Al expandir el producto aparecen $\theta p$ (término local de ganancia/pérdida) y $\theta x\,p_x$ (advección). $\theta>0$ es la tasa de reverción. |
| $D\,\partial_x^2 p$ | **término de difusión** (ruido blanco, $D=\sigma^2/2>0$): ensancha la distribución, luchando contra la deriva. |
| **Balance** | el flujo total es $J = -\theta(x-\mu)p - D\,\partial_x p$ y $\partial_t p = -\partial_x J$ (conservación). |

Signo: la ecuación se escribe como $\partial_t p = +\theta\partial_x[(x-\mu)p] + D p_{xx}$; el signo
negativo de la deriva está **dentro** de $-\partial_x[A p]$ con $A(x) = -\theta(x-\mu)$.

**Correspondencia estocástica:** la ecuación anterior es la EDP de Fokker–Planck asociada a la
ecuación diferencial estocástica de Itô $dX_t = -\theta(X_t-\mu)\,dt + \sigma\,dW_t$.

## 1.2 Dominio, parámetros exactos, IC y BC

| Ítem | Valor exacto |
|---|---|
| Dominio espacial | $x \in [-2,\,2]$ |
| Dominio temporal | $t \in [0,\,1]$ |
| Tasa de reverción | $\theta = 1.0$ |
| Difusividad | $D = 1/\pi = 0.3183098861837907$  (es decir $\sigma^2 = 2/\pi$, $\sigma = \sqrt{2/\pi} = 0.7978845608028654$) |
| Media larga plazo | $\mu = 0$ |
| Media inicial | $m_0 = 0.5$ |
| Varianza inicial | $v_0 = 1/(2\pi) = 0.15915494309189535$ |

**Condición inicial (IC):** $p(x,0) = p_0(x)$, la gaussiana $\mathcal N\!\big(m_0,\,v_0\big)$.

**Condiciones de contorno (BC):** Dirichlet **inhomogéneas**, tomando la **traza exacta** de la
solución en ambos extremos:

$$
p(-2,\,t) = g(-2,\,t), \qquad p(+2,\,t) = g(+2,\,t), \qquad g \equiv \text{solución exacta (§1.3)} .
$$

**Por qué BC inhomogéneas y no $p(\pm2,t)=0$:** porque la solución de $\mathbb R$ **no** se anula en
$\pm2$ (su valor es $\le 3.115\times10^{-3}$, ver §1.5). Imponer $p=0$ introduciría un dato de
borde **falso** y la solución del problema acotado dejaría de ser la gaussiana. Con la traza exacta,
la restricción de la solución de $\mathbb R$ satisface **simultáneamente** PDE + IC + BC en la caja,
y por **unicidad** de la solución del problema de Cauchy/Dirichlet para una EDP parabólica, *esa*
es la solución del problema acotado ⇒ el **error de truncamiento sobre la referencia es 0**
(la discusión de qué se pierde físicamente está en §1.5).

**Amplitud (requisito de la salida cuántica acotada a $[-1,1]$):** el pico de la densidad es
$1/\sqrt{2\pi v(t)}$, que con estos parámetros va de $1/\sqrt{2\pi v_0} = 1.000$ (en $t=0$) a
$0.732$ (en $t=1$), es decir $\subseteq [0,1] \subset [-1,1]$ ✓. Además $p>0$ en todo el dominio.

## 1.3 Solución de referencia (fórmula cerrada)

$$
\boxed{\;
p(x,t) = \frac{1}{\sqrt{2\pi\,v(t)}}\;
         \exp\!\left[-\frac{\big(x - m(t)\big)^{2}}{2\,v(t)}\right] \;}
$$

$$
m(t) = m_0\,e^{-\theta t}
\qquad\qquad
v(t) = v_0\,e^{-2\theta t} + \frac{D}{\theta}\left(1 - e^{-2\theta t}\right)
$$

(en general, con $\mu \ne 0$: $m(t) = m_0 e^{-\theta t} + \mu\,(1-e^{-\theta t})$; aquí $\mu=0$).

**Justificación / derivación breve.** La familia gaussiana es invariante bajo el semigrupo del
proceso de OU, así que basta imponer $p(x,t) = \mathcal N\big(m(t), v(t)\big)$ en la EDP y
igualar momentos:

- *Media:* al sustituir, el término de deriva da $\dot m = -\theta\,(m-\mu)$, lineal ⇒
  $m(t) = m_0 e^{-\theta t}$ (con $\mu=0$).
- *Varianza:* el balance deriva–difusión da $\dot v = -2\theta\,v + 2D$, lineal de 1.º orden ⇒
  $v(t) = v_0 e^{-2\theta t} + \dfrac{D}{\theta}\,(1-e^{-2\theta t})$.

**Verificación independiente por la vía estocástica:** resolviendo la SDE por variación de
parámetros, $X_t = x_0 e^{-\theta t} + \mu(1-e^{-\theta t}) + \sigma\int_0^t e^{-\theta(t-s)}dW_s$,
se obtiene $\mathbb E[X_t] = x_0e^{-\theta t}+\mu(1-e^{-\theta t})$ y
$\operatorname{Var}[X_t] = \dfrac{\sigma^2}{2\theta}\big(1-e^{-2\theta t}\big)$ para $v_0=0$
(kernel de transición). Coincide exactamente con la fórmula anterior, ya que
$D/\theta = \sigma^2/(2\theta)$.

**Constantes exactas de este trabajo** ($\theta=1$, $D=1/\pi$, $m_0=1/2$, $v_0=1/(2\pi)$):

$$
m(t) = \tfrac{1}{2}e^{-t},
\qquad
v(t) = \frac{1}{2\pi}e^{-2t} + \frac{1}{\pi}\big(1-e^{-2t}\big),
\qquad
v(1) = 0.296770609\ldots
$$

Pico en $t=0$: $1/\sqrt{2\pi \cdot \tfrac{1}{2\pi}} = 1$ (exacto).
Pico en $t=1$: $1/\sqrt{2\pi \cdot 0.2967706} = 0.7322$.

## 1.4 Fuentes citadas (completas)

1. **Ecuación de Fokker–Planck y solución gaussiana (media/varianza):**
   *Ornstein–Uhlenbeck process*, Wikipedia, sección **"Fokker–Planck equation representation"**
   — <https://en.wikipedia.org/wiki/Ornstein%E2%80%93Uhlenbeck_process>
   (la propia Wikipedia remite a Risken y Gardiner para la EDP y a Karatzas & Shreve para la SDE).

2. **Risken, H. (1989).** *The Fokker–Planck Equation: Methods of Solution and Applications*.
   New York: Springer-Verlag. ISBN 978-0-387-50498-8.
   *(Cita asociada a la EDP de Fokker–Planck y a la densidad de transición.)*

3. **Gardiner, C. W. (1985).** *Handbook of Stochastic Methods* (2nd ed.).
   Springer-Verlag. ISBN 978-0-387-15607-1.

4. **Karatzas, I.; Shreve, S. E. (1991).** *Brownian Motion and Stochastic Calculus*
   (2nd ed.). Springer-Verlag. ISBN 978-0-387-97655-6. **p. 358**
   *(la SDE $dX_t = -\theta X_t\,dt + \sigma\,dW_t$.)*

5. **Doob, J. L. (1942).** "The Brownian Movement and Stochastic Equations".
   *Annals of Mathematics* **43**(2): 351–369. doi:10.2307/1968873.

6. **Martins, E. P. (1994).** "Estimating the Rate of Phenotypic Evolution from Comparative
   Data". *The American Naturalist* **144**(2): **193–209**.
   doi:[10.1086/285670](https://doi.org/10.1086/285670). Bibcode:1994ANat..144..193M.
   *(OU como modelo de evolución de fenotipos con selección estabilizante — §1.6.)*

7. **Hunt, G. (2007-11-14).** "The relative importance of directional change, random walks, and
   stasis in the evolution of fossil lineages". *Proceedings of the National Academy of
   Sciences* **104**(47): **18404–18408**.
   doi:[10.1073/pnas.0704088104](https://doi.org/10.1073%2Fpnas.0704088104).
   PMC 2141789, PMID 18003931.
   *(Meta-análisis: en 250 series de fenotipos fósiles, OU fue el mejor modelo en 115 (46%).)*

> **Nota de verificación de citas:** los datos de Martins (pp. 193–209) y del DOI de Hunt
> (…070408810**4**) se leyeron de la lista de referencias de la página de Wikipedia, no de
> memoria; corrigen dos erratas de un reporte previo (que daba pp. 106–125 y …070408810**9**).

## 1.5 Verificación numérica

### (a) Test del residuo **antes** de entrenar
Evaluando los residuos de la EDP, la BC y la IC **sobre la solución exacta** (torch, `float64`,
1000 pts interior / 500 BC / 500 IC, semilla 0), `test_aporte_residuo.py`:

| Magnitud | Valor |
|---|---|
| `max\|R_PDE\|` | **5.551e-16** |
| `max\|R_BC\|` | **0.000e+00** |
| `max\|R_IC\|` | **0.000e+00** |
| $\mathcal L$ (sobre la exacta) | 9.34e-33 |
| Umbral de aceptación | 1e-12 → **OK** |

Esto prueba que el grafo de `autograd` (`create_graph=True`, $p_t$, $p_x$, $p_{xx}$) está bien
cableado y que la solución de referencia satisface la formulación exactamente.

### (b) Cruce independiente RK45 vs analítica
Método de líneas + `scipy.integrate.solve_ivp(method="RK45")` con Dirichlet = traza exacta
(`nx=801`, `nt=101`, `rtol=1e-10`, `atol=1e-12`):

$$
\max |u_{\text{RK45}} - u_{\text{analítica}}| = \mathbf{1.088\times10^{-5}}
$$

Es el error de truncamiento $O(h^2)$ del esquema de diferencias finitas de la verificación
(h = 2/800 = 2.5e-3), **no** un error de la referencia: la referencia que usa el entrenamiento es
la fórmula cerrada, que es exacta.

### (c) Justificación del truncamiento a dominio finito
| Cantidad | Valor |
|---|---|
| Masa de probabilidad fuera de $[-2,2]$, máximo sobre $t$ | **4.685e-04** |
| — misma cantidad en $t=0$ | 8.50e-05 |
| Valor de borde $\max_t |p(\pm 2,t)|$ | **3.115e-03** |

Interpretación honesta: la referencia **no** pierde exactitud (argumento de unicidad de §1.2), pero
el problema deja de ser "cerrado": se pierde hasta un $4.7\times10^{-4}$ de masa por los bordes.
Ese es el precio de truncar, y está **cuantificado**, no asumido.

### (d) Retropropagación
La pérdida completa retropropaga hasta los parámetros de los 3 modelos (`classical`, `fnn_te`,
`qnn_te`) con gradiente finito y no nulo: **OK**.

## 1.6 Por qué importa en ciencias de la vida

- **Evolución de fenotipos con selección estabilizante.** En biología evolutiva, un rasgo
  sometido a selección que penaliza los extremos no hace una caminata aleatoria libre (Browniano),
  sino que revertea a un valor óptimo: ese es exactamente el proceso de OU
  ($-\theta(x-\mu)$ = fuerza hacia el óptimo, $\sigma$ = deriva/genética + ruido ambiental).
  **Martins (1994)** propuso OU frente a Browniano para estimar tasas de evolución fenotípica a
  partir de datos comparativos; **Hunt (2007)** encontró que OU es el mejor modelo en 115 de 250
  series de fenotipos fósiles (46 %), evidencia de *estasis* evolutiva.
  (Fuente: Wikipedia, *Ornstein–Uhlenbeck process*, §"Applications in evolutionary biology".)
- **Otros vínculos de ciencias de la vida:** farmacocinética de un compartimento (clearedance
  lineal hacia una concentración de equilibrio) y modelado de la velocidad de una partícula
  browniana con fricción.
- **Por qué sirve como benchmark:** es una EDP parabólica **lineal** con derivadas de 2.º orden,
  no homogénea (aparece el término $p$ y la advención $x p_x$), con referencia analítica exacta y
  amplitud naturalmente acotada. Ejercita el mismo motor de física que el calor, pero con una
  estructura de residuo distinta.

---

# Problema 2 — Fisher–KPP (reacción–difusión logística) (`fisher`)

## 2.1 Ecuación

$$
\boxed{\;
\frac{\partial u}{\partial t}
  = D\,\frac{\partial^{2} u}{\partial x^{2}}
  + r\,u\,(1-u) \;}
\qquad\Longleftrightarrow\qquad
\frac{\partial u}{\partial t} - D\,\frac{\partial^{2} u}{\partial x^{2}} = r\,u(1-u)
$$

(con capacidad de soporte $K=1$, es decir $u$ es la densidad de población *normalizada*).
En forma adimensional con $D=r=1$: $u_t = u_{xx} + u(1-u)$.

**Lectura física de cada término:**

| Término | Significado |
|---|---|
| $\partial u/\partial t$ | tasa de crecimiento local de la densidad de población $u(x,t)\in[0,1]$. |
| $D\,\partial_x^2 u$ | **difusión / dispersión espacial** ($D>0$): los individuos se desplazan aleatoriamente, lo que suaviza el frente. |
| $r\,u(1-u)$ | **crecimiento logístico**: $r>0$ es la tasa intrínseca de crecimiento; el factor $(1-u)$ impone la capacidad de soporte $K=1$. |
| — raíces del término de reacción | $f(u)=ru(1-u)$ se anula en $u=0$ (extinción) y $u=1$ (saturación); para $u\in(0,1)$, $f(u)>0$ ⇒ la población invade el espacio ocupado. |

Signo: el frente se propaga hacia la región $u\approx0$ (avanza), y el equilibrio $u=1$ es el que
"come" terreno al $u=0$.

## 2.2 Dominio, parámetros exactos, IC y BC

| Ítem | Valor exacto |
|---|---|
| Dominio espacial | $x \in [-4,\,4]$ |
| Dominio temporal | $t \in [0,\,1]$ |
| Difusividad | $D = 1.0$ |
| Tasa de crecimiento | $r = 1.0$ |
| Constante del perfil | $a = \sqrt{\dfrac{r}{6D}} = \dfrac{1}{\sqrt{6}} = 0.4082482904638631$ |
| Velocidad de onda | $v = 5\sqrt{\dfrac{D r}{6}} = \dfrac{5}{\sqrt{6}} = 2.041241452319315$ |

**Condición inicial (IC):** $u(x,0) = \big[1 + e^{a x}\big]^{-2}$ (la onda ya formada, centrada en
$x=0$ en $t=0$).

**Condiciones de contorno (BC):** Dirichlet **inhomogéneas** con la **traza exacta**:

$$
u(-4,\,t) = g(-4,\,t), \qquad u(+4,\,t) = g(+4,\,t), \qquad g \equiv \text{solución exacta (§2.3)} .
$$

**Por qué BC inhomogéneas:** por el mismo argumento de unicidad que en §1.2 — la restricción de la
onda viajera a $[-4,4]$ satisface PDE + IC + BC, luego *es* la solución del problema acotado
(error de truncamiento sobre la referencia = 0). Ver §2.5 para el costo real de esta decisión.

**Amplitud:** $u\in[0,1]$ en $\mathbb R$; dentro de la caja usada, $u \in [0.027,\,0.850]$.
Todo $\subseteq [0,1] \subset [-1,1]$ ✓ (salida del circuito cuántico acotada a $[-1,1]$).

## 2.3 Solución de referencia (fórmula cerrada)

$$
\boxed{\;
u(x,t) = \Big[1 + \exp\!\big(a\,(x - v\,t)\big)\Big]^{-2},
\qquad a = \sqrt{\frac{r}{6D}},
\qquad v = 5\sqrt{\frac{D r}{6}} \;}
$$

Es una **onda viajera** $u(x,t)=U(z)$, $z = x - vt$, que conecta $u\to1$ detrás del frente
($z\to-\infty$) con $u\to0$ por delante ($z\to+\infty$).

**Derivación de las constantes (hecha aquí, verificada numéricamente).** Sustituir
$U(z)=(1+e^{az})^{-2}$ en la ODE de onda viajera $-v\,U' = D\,U'' + r\,U(1-U)$. Con
$w \equiv 1+e^{az}$: $U = w^{-2}$, $U' = -2a e^{az} w^{-3}$, $U'' = -2a^{2} e^{az}(1-2e^{az}) w^{-4}$.
Multiplicando la ODE por $w^{4}$ e igualando coeficientes de $e^{az}$ y $e^{2az}$:

$$
\underbrace{v a = -D a^{2} + r}_{\text{coef. } e^{az}},
\qquad
\underbrace{v a = 2 D a^{2} + \tfrac{r}{2}}_{\text{coef. } e^{2az}}
\quad\Longrightarrow\quad
3 D a^{2} = \frac{r}{2} \;\Rightarrow\; a^{2} = \frac{r}{6D},
\qquad
v a = \frac{5r}{6} \;\Rightarrow\; v = 5\sqrt{\frac{Dr}{6}} .
$$

**Coherencia con la teoría:** la velocidad mínima de Fisher–KPP es
$v^{*} = 2\sqrt{Dr}$ (= 2 en forma adimensional). Nuestra onda tiene
$v = 5/\sqrt6 \approx 2.041 \ge 2$ ✓, es decir, está por encima del mínimo, como debe ser para
la solución cerrada de una velocidad especial.

## 2.4 Fuentes citadas (completas)

1. **EDP (forma canónica):** *KPP–Fisher equation*, Wikipedia
   — <https://en.wikipedia.org/wiki/KPP%E2%80%93Fisher_equation>
   (da $\partial u/\partial t - D\,\partial^2 u/\partial x^2 = r u(1-u)$, la velocidad mínima
   $c \ge 2\sqrt{rD}$ y la existencia de ondas viajeras).

2. **Weisstein, Eric W.** "Fisher's Equation." From *MathWorld — A Wolfram Resource*
   — <https://mathworld.wolfram.com/FishersEquation.html>
   (da $u_t = D u_{xx} + u - u^2$; referencia allí citada: **Kaliappan, P.** "An Exact Solution for
   Travelling Waves of $u_t=Du_{xx}+u-u^k$", *Physica D* **11**, 368–374, 1984).

3. **Trefethen, L. N.** "Fisher–KPP equation" (notas de EDPs, cap. 37)
   — <https://people.maths.ox.ac.uk/trefethen/pdectb/fisher2.pdf>
   (forma adimensional $u_t = u_{xx} + u(1-u)$, onda viajera $U(z)$, $z=x-ct$, análisis de fase
   con puntos críticos $(1,0)$ y $(0,0)$, $c \ge 2$).

4. **Solución cerrada — EqWorld / Polyanin:** *Fisher Equation*, EqWorld: Exact Solutions of
   Nonlinear PDEs — <https://eqworld.ipmnet.ru/en/solutions/npde/npde1101.pdf>
   En: **Polyanin, A. D.; Zaitsev, V. F.** *Handbook of Nonlinear Partial Differential
   Equations*, Chapman & Hall/CRC, Boca Raton, **2004** (copyright 2004 Andrei D. Polyanin).
   Da, para $\partial_t w = \partial_x^2 w + a\,w(1-w)$, la familia
   $w(x,t) = \big[1 + C\exp\big(-\tfrac{5}{6}a t \pm \tfrac{1}{6}\sqrt{6a}\,x\big)\big]^{-2}$
   *(el exponente $-2$ es el único que mantiene $w$ acotada: con $+2$ divergiría)*.
   Con $a=r$ y $D=1$ esto es exactamente $a_{\text{perfil}}=\sqrt{r/6}$, $v=5r/6 / \sqrt{r/6}
   = 5\sqrt{r/6}$, es decir, nuestras constantes.

5. **Ablowitz, M. J.; Zeppetella, A. (1979).** "Explicit solutions of Fisher's equation for a
   special wave speed". *Bulletin of Mathematical Biology* **41**: 835–840.
   doi:[10.1007/BF02462380](https://doi.org/10.1007/BF02462380).
   *(Referencia primaria citada por Wikipedia y por EqWorld para la solución cerrada.)*

6. **Fisher, R. A. (1937).** "The Wave of Advance of Advantageous Genes".
   *Annals of Eugenics* **7**(4): **353–369**.
   doi:[10.1111/j.1469-1809.1937.tb02153.x](https://doi.org/10.1111/j.1469-1809.1937.tb02153.x).
   hdl:2440/15125. *(Origen de la ecuación, en contexto de genética de poblaciones.)*

7. **Kolmogorov, A.; Petrovskii, I.; Piskunov, N. (1937).** "A study of the diffusion equation
   with increase in the amount of substance, and its application to a biological problem."
   *Bulletin of Moscow University, Mathematics and Mechanics* **1–2**: 25–71.
   Reimpreso en: Tikhomirov, V. M. (ed.), *Selected Works of A. N. Kolmogorov I*,
   Kluwer, 1991, pp. 248–270. ISBN 90-277-2796-1.

8. **Grindrod, P. (1996).** *The Theory and Applications of Reaction-Diffusion Equations:
   Patterns and Waves* (2nd ed.). Oxford University Press. ISBN 0-19-859676-6.

> **⚠️ Caveat importante sobre Wikipedia (hallazgo propio).** El artículo *KPP–Fisher equation*
> afirma que para la velocidad especial $c = \pm 5/6$ todas las soluciones son
> $v(z) = (1 + C e^{\mp z/6})^{-2}$. **Comprobamos numéricamente que eso NO satisface la EDP**
> (ver §2.5(c)): `max|R| = 2.08e-01`. La forma correcta lleva $\sqrt{6}$ en el denominador:
> $a = 1/\sqrt6$, $c = 5/\sqrt6$. Nuestros valores dan `max|R| = 1.9e-16` y coinciden
> *exactamente* con EqWorld/Polyanin. **Se cita Wikipedia por la EDP y el contexto, no por esas
> constantes.**

## 2.5 Verificación numérica

### (a) Test del residuo **antes** de entrenar
`test_aporte_residuo.py` sobre la solución exacta (`float64`, 1000/500/500 pts, semilla 0):

| Magnitud | Valor |
|---|---|
| `max\|R_PDE\|` | **1.943e-16** |
| `max\|R_BC\|` | **0.000e+00** |
| `max\|R_IC\|` | **0.000e+00** |
| $\mathcal L$ (sobre la exacta) | 2.21e-33 |
| Umbral de aceptación | 1e-12 → **OK** |

(Nota: $R = u_t - D u_{xx} - r u(1-u)$, con $u_t$, $u_x$, $u_{xx}$ vía `autograd` y
`create_graph=True`. El residuo incluye el término **no lineal** $u(1-u)$.)

### (b) Cruce independiente RK45 vs analítica
Método de líneas + RK45 con Dirichlet = traza exacta (`nx=801`, `nt=101`):

$$
\max |u_{\text{RK45}} - u_{\text{analítica}}| = \mathbf{5.955\times10^{-8}}
$$

Esto valida **independientemente** las constantes $a=1/\sqrt6$ y $v=5/\sqrt6$: si estuvieran mal,
la RK45 (que no usa esas constantes, solo la EDP y los datos de borde) divergiría de la fórmula.

### (c) Hallazgo del typo en Wikipedia
Se evaluó la ODE de onda viajera con derivadas analíticas para distintas constantes:

| Constantes | $\max|R|$ |
|---|---|
| Wikipedia: $c = 5/6$, $a = 1/6$ | **2.083e-01** ❌ |
| Propuestas: $c = 5/\sqrt6$, $a = 1/\sqrt6$ | **1.943e-16** ✓ |
| Simétricas: $c = -5/\sqrt6$, $a = -1/\sqrt6$ | 1.943e-16 ✓ |

Además se verificó la forma general: $a=\sqrt{r/(6D)}$, $v=5\sqrt{Dr/6}$ da
`max|R| = 2.2e-16` para $(D,r) = (1,1)$, `2.7e-16` para $(0.01,1)$ y `8.3e-17` para $(1,0.5)$.
Consecuencia: **Wikipedia tiene un typo** (le falta la $\sqrt{\;}$); la fuente que sí cuadra es
EqWorld/Polyanin, que reporta $\pm\tfrac{1}{6}\sqrt{6a}\,x$ y $-\tfrac{5}{6}a t$.

### (d) Justificación del truncamiento a dominio finito
| Cantidad | Valor |
|---|---|
| $u(-4,t)$, rango sobre $t$ | $[0.6999,\ 0.8496]$ |
| $u(+4,t)$, rango sobre $t$ | $[0.0267,\ 0.0962]$ |
| Error si se impusieran las BC "naturales" $u(-4)=1$, $u(4)=0$ | **hasta 0.300** |

Es decir: en este dominio el frente **aún no se ha saturado** detrás de sí (la cola
$(1+e^{az})^{-2} \approx 1 - 2e^{az}$ converge a 1 lentamente porque $a = 0.408$ es pequeño);
para que $u(-4,t)$ estuviera a 0.01 de 1 haría falta $|z| \gtrsim 17$, es decir un dominio de
anchura ~34. Por eso **no** se puede imponer la condición "ideal" $u=1$ detrás del frente: se
impone la traza exacta, y entonces el error sobre la referencia es 0 (§2.2). Este es el número
que hay que reportar si alguien pregunta "¿cuánto cuesta truncar?": **0.300 de discrepancia
respecto a la ideal, 0 respecto a la referencia usada.**

### (e) Retropropagación
La pérdida completa retropropaga hasta los 3 modelos con gradiente finito y no nulo: **OK**.

## 2.6 Por qué importa en ciencias de la vida

- **Dispersión de alelos ventajosos (el motivo original de Fisher, 1937).** Fisher introdujo la
  ecuación para describir cómo un alelo favorable se extiende geográficamente en una población:
  $u$ = frecuencia del alelo, $r$ = ventaja selectiva, $D$ = dispersión (migración) y
  $(1-u)$ = la frecuencia no puede pasar de 1. La solución es una **frente de invasión** que viaja
  a velocidad constante — exactamente la referencia que usamos.
  (Título original: *"The Wave of Advance of Advantageous Genes"*, *Annals of Eugenics*, 1937.)
- **KPP (Kolmogorov–Petrovskii–Piskunov, 1937)** generaliza la misma idea a cualquier reacción
  $F(u)$ con $F(0)=F(1)=0$; la ecuación aparece hoy en **ecología** (expansión de poblaciones),
  **fisiología**, **combustión**, **cristalización** y **plasma** (fuente: Wikipedia).
- **Por qué sirve como benchmark:** a diferencia del calor (lineal) y de OU (lineal), Fisher–KPP
  es **semilineal**: el residuo contiene $u(1-u)$, con derivadas de 2.º orden en $x$ y 1.ª en $t$.
  Es el caso clásico de "reacción–difusión con vida" y su referencia es una fórmula cerrada
  verificada por tres vías independientes (fuente primaria, verificación numérica propia y RK45).

---

# Resumen de verificación (las dos EDPs)

| Comprobación | OU / Fokker–Planck | Fisher–KPP |
|---|---|---|
| Residuo PDE sobre la exacta | **5.551e-16** | **1.943e-16** |
| Residuo BC / IC | 0 / 0 | 0 / 0 |
| Pérdida sobre la solución exacta | 9.34e-33 | 2.21e-33 |
| Umbral del test | 1e-12 ✅ | 1e-12 ✅ |
| RK45 vs analítica | 1.088e-05 | 5.955e-08 |
| Error de truncamiento sobre la referencia | 0 (unicidad) | 0 (unicidad) |
| Costo real de truncar | masa fuera ≤ 4.685e-04 | desvío vs. BC ideal ≤ 0.300 |
| Amplitud dentro de $[0,1]$ | [0.732, 1.000] | [0.027, 0.850] |
| Retropropagación (3 modelos) | OK | OK |
| Referencia | analítica cerrada | analítica cerrada |
| Naturaleza de la EDP | lineal, no homogénea | semilineal (no lineal) |
