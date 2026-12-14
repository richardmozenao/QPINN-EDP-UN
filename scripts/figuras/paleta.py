"""Paleta única de las figuras del informe.

Toma como referencia la Figura 3: solución en ``PuOr_r`` (naranja/azul
divergente), error en ``YlOrRd`` (amarillo-rojo secuencial) y pérdida en
terracota. Los colores sólidos de los modelos son naranja, azul y morado,
saturados para que se lean bien sobre fondo blanco.
"""

CMAP_SOLUTION = "PuOr_r"
CMAP_ERROR = "YlOrRd"
LOSS_COLOR = "#C44E25"

C_CLASSICAL = "#D55E00"   # naranja cálido (familia YlOrRd / PuOr)
C_FNN = "#0072B2"         # azul intenso
C_QNN = "#7B3294"         # morado (familia PuOr fría)
C_NEUTRAL = "#8D8580"
GRID = "#E6E0D8"
