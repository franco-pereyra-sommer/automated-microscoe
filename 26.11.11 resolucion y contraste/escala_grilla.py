# %%

"""
Escala (um/px) de un sistema óptico a partir de la foto de una grilla de marcas paralelas equiespaciadas.

La foto de la grilla se saca con el mismo sistema, con el mismo enfoque y la misma configuración que las fotos
de los glóbulos; la escala de un sistema construido cambia si se mueve cualquier lente o la distancia.

Cómo se mide (todo en píxeles de la foto original, sin remuestrear ni rotar la imagen):
  1. Si las marcas son horizontales se traspone la imagen (la traspuesta conserva las distancias).
  2. Se parte la imagen en franjas horizontales finas; cada franja se promedia a un perfil 1D. Una marca
     inclinada un poco queda bien en cada franja, y el promedio de muchas filas baja el ruido.
  3. En cada franja se detectan las marcas y se calcula el centro de cada una con precisión sub-píxel
     (centroide con ventana centrada en la propia marca y fondo local restado).
  4. Cada marca se sigue de franja en franja (aguanta la inclinación) y se le asigna un número entero k
     contando marcas desde la de referencia. Las marcas largas que atraviesan toda la imagen y las cortas
     entran todas: se usan todas las que se vean.
  5. De la pendiente posición-contra-franja de todas las marcas sale la inclinación (mediana) y se la saca
     de las posiciones. La posición media de la marca k contra k es una recta: la pendiente es el paso en
     píxeles; se lo multiplica por cos(inclinación) para pasar del paso horizontal al perpendicular a las marcas.
  6. um/px = (um entre marcas) / (paso en px).

Cómo se estima el error (se informan por separado y se suman en cuadratura):
  - estadístico: bootstrap sobre las marcas (se rearma el ajuste con marcas elegidas al azar con reposición);
    incluye el ruido de los centros y que cada marca no está exactamente donde dice la grilla;
  - no linealidad del campo: cuánto varía el paso local a lo largo del campo (desvío típico, ya sin el ruido),
    por distorsión de la lente o grilla estirada; es la incertidumbre de usar UNA escala en cualquier punto del
    campo. Se evalúa con un polinomio cúbico de la posición contra el número de marca;
  - nominal: la tolerancia del paso de la propia grilla (un dato del fabricante: se lo pasa el usuario).
No incluye: que la foto de la grilla y la de los glóbulos hayan sido sacadas con configuraciones distintas.

Sin cámara ni impresora ni módulos del proyecto (categoría "imagen pura" de REGLAS_CODIGO.txt).
Las posiciones y distancias están en píxeles salvo que el nombre diga otra cosa.
"""

from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks, peak_widths

from resolucion_contraste import canal_de_trabajo


# Un perfil con menos marcas que esto no da un paso confiable.
MIN_MARCAS_PARA_AJUSTAR = 4
# Con menos marcas que esto se informa pero se avisa que el error es poco confiable.
MIN_MARCAS_RECOMENDADAS = 8
# Para evaluar si el paso cambia a lo largo del campo se ajusta un polinomio a la posición de las marcas.
MIN_MARCAS_PARA_NO_LINEALIDAD_CUADRATICA = 9
MIN_MARCAS_PARA_NO_LINEALIDAD_CUBICA = 14


@dataclass(frozen=True)
class ConfigGrilla:
    """Parámetros de la medición de escala; los valores por defecto sirven para marcas de ~10-30 px de ancho."""
    alto_franja_px: int = 40               # alto de cada franja que se promedia a un perfil
    fraccion_vertical_util: tuple = (0.08, 0.92)   # parte de la altura que se usa (deja afuera cartel y bordes)
    suavizado_perfil_px: float = 2.0       # desvío del suavizado gaussiano para detectar picos
    escala_ventana_fondo: float = 0.15     # el fondo lento (iluminación) se saca con una gaussiana de este largo
                                           # (fracción del ancho de la imagen)
    prominencia_relativa: float = 0.3      # un pico cuenta si sobresale esta fracción del rango del perfil
    distancia_min_picos_px: float = 6.0    # separación mínima entre dos marcas
    semiancho_ventana_fwhm: float = 2.0    # el centroide se calcula en +-esto x FWHM alrededor de la marca
    iteraciones_centroide: int = 4         # se recentra la ventana en el centroide hasta que no se mueva
    tolerancia_seguimiento: float = 0.25   # una marca de una franja se une a la de la anterior si dista menos
                                           # que esto x el paso
    fraccion_franjas_minima: float = 0.25  # una marca seguida en menos franjas que esto (del total) se ignora
    k_mad: float = 4.0                     # una marca se descarta si su posición se aparta del ajuste más de k MAD
    fraccion_usada_minima: float = 0.5     # si el ajuste conserva menos que esta fracción de las marcas, no hay grilla
    rms_residuo_maximo_rel: float = 0.05   # ni si el residuo rms supera esta fracción del paso
    n_bootstrap: int = 2000
    semilla: int = 12345                   # el bootstrap es reproducible
    inclinacion_maxima_grados: float = 10.0


@dataclass
class ResultadoEscala:
    """Resultado de medir la escala con una grilla. Las cantidades *_px están en píxeles de la imagen original."""
    um_entre_marcas: float
    paso_px: float                         # paso perpendicular a las marcas (ya con cos(inclinación))
    um_por_px: float
    # error y sus partes (relativos al valor, sin unidad)
    error_estadistico_rel: float
    no_linealidad_rel: float
    error_nominal_rel: float
    # con la grilla
    n_marcas: int                          # marcas usadas en el ajuste
    n_marcas_detectadas: int               # marcas seguidas antes de descartar atípicas
    n_franjas: int
    inclinacion_grados: float
    imagen_traspuesta: bool
    marcas_por_marca_larga: float          # cada cuántas marcas aparece una larga (nan si no se distingue)
    paso_izquierda_px: float = np.nan
    paso_derecha_px: float = np.nan
    paso_local_min_px: float = np.nan      # menor y mayor paso (perpendicular) dentro del campo, del ajuste polinómico
    paso_local_max_px: float = np.nan
    advertencias: list = field(default_factory=list)
    # para los gráficos
    indices_k: np.ndarray = field(default_factory=lambda: np.array([]))
    posiciones_px: np.ndarray = field(default_factory=lambda: np.array([]))
    residuos_px: np.ndarray = field(default_factory=lambda: np.array([]))
    usada: np.ndarray = field(default_factory=lambda: np.array([], dtype=bool))
    franja_referencia: int = 0
    perfil_referencia: np.ndarray = field(default_factory=lambda: np.array([]))
    centros_referencia_px: np.ndarray = field(default_factory=lambda: np.array([]))
    franjas_y_px: np.ndarray = field(default_factory=lambda: np.array([]))
    centros_por_franja: list = field(default_factory=list)
    ancho_imagen_px: int = 0
    alto_imagen_px: int = 0

    @property
    def error_rel(self):
        """Error relativo total (suma en cuadratura de las tres partes)."""
        return float(np.sqrt(self.error_estadistico_rel ** 2 + self.no_linealidad_rel ** 2 + self.error_nominal_rel ** 2))

    @property
    def error_um_por_px(self):
        return self.um_por_px * self.error_rel

    @property
    def error_paso_px(self):
        return self.paso_px * self.error_rel

    @property
    def px_por_um(self):
        return 1.0 / self.um_por_px


# ============================================================
# ORIENTACIÓN Y PERFILES
# ============================================================

def _marcas_son_horizontales(gris):
    """True si las marcas dominantes de la imagen son más horizontales que verticales (el gradiente es más vertical)."""
    reducida = gris[::4, ::4]
    gradiente_fila, gradiente_col = np.gradient(gaussian_filter1d(gaussian_filter1d(reducida, 1.5, axis=0), 1.5, axis=1))
    return float(np.sum(gradiente_fila ** 2)) > float(np.sum(gradiente_col ** 2))


def _signo_de_las_marcas(perfil):
    """Devuelve +1 si las marcas son más claras que el fondo y -1 si son más oscuras.

    Las marcas son la minoría de los píxeles, así que la asimetría (skewness) del perfil indica de qué lado están."""
    centrado = perfil - np.median(perfil)
    asimetria = float(np.mean(centrado ** 3))
    return 1.0 if asimetria > 0 else -1.0


def _perfil_franja(gris, fila_ini, fila_fin):
    """Promedio de las filas [fila_ini, fila_fin) de la imagen: perfil 1D a lo ancho."""
    return gris[fila_ini:fila_fin].mean(axis=0)


def _marcas_como_picos(perfil, signo, config):
    """Convierte un perfil en una curva donde las marcas son picos positivos (sin fondo lento) y devuelve (curva, picos, fwhm_px).

    El fondo lento (viñeteo, gradiente de iluminación) se saca con una gaussiana ancha del propio perfil."""
    sigma_fondo = max(config.escala_ventana_fondo * len(perfil), 5.0)
    curva = signo * (perfil - gaussian_filter1d(perfil, sigma_fondo, mode="nearest"))
    curva_suave = gaussian_filter1d(curva, config.suavizado_perfil_px, mode="nearest")
    rango = np.percentile(curva_suave, 99) - np.percentile(curva_suave, 1)
    if rango <= 0:
        return curva, np.array([], dtype=int), np.array([])
    picos, _ = find_peaks(curva_suave, prominence=config.prominencia_relativa * rango,
                          distance=config.distancia_min_picos_px)
    if len(picos) == 0:
        return curva, picos, np.array([])
    anchos = peak_widths(curva_suave, picos, rel_height=0.5)[0]
    return curva, picos, anchos


def _centroide_de_marca(curva, centro_inicial, semiancho_px, iteraciones):
    """Centro sub-píxel de una marca: centroide de la curva en una ventana centrada en la propia marca.

    El fondo local se resta con la recta que une los extremos de la ventana. Se recentra la ventana en el
    centroide hasta que se estabiliza: con la ventana simétrica alrededor del centro verdadero el centroide de
    una marca simétrica no tiene sesgo. Devuelve nan si la ventana se sale de la imagen o no hay señal."""
    n = len(curva)
    centro = float(centro_inicial)
    semiancho = int(np.ceil(semiancho_px))
    for _ in range(iteraciones):
        izquierda = int(np.round(centro)) - semiancho
        derecha = int(np.round(centro)) + semiancho
        if izquierda < 0 or derecha >= n:
            return np.nan
        x = np.arange(izquierda, derecha + 1, dtype=float)
        y = curva[izquierda:derecha + 1]
        fondo = np.linspace(y[:3].mean(), y[-3:].mean(), len(y))
        peso = np.clip(y - fondo, 0.0, None)
        if peso.sum() <= 0:
            return np.nan
        nuevo = float(np.sum(x * peso) / peso.sum())
        if abs(nuevo - centro) < 1e-3:
            centro = nuevo
            break
        centro = nuevo
    return centro


def _centros_de_franja(perfil, signo, config):
    """Devuelve (centros sub-píxel ordenados, fwhm mediano) de las marcas detectadas en un perfil."""
    curva, picos, anchos = _marcas_como_picos(perfil, signo, config)
    if len(picos) == 0:
        return np.array([]), np.nan
    fwhm = float(np.median(anchos))
    semiancho = max(config.semiancho_ventana_fwhm * fwhm, 3.0)
    if len(picos) >= 2:
        # la ventana no puede invadir a la marca vecina
        semiancho = min(semiancho, 0.45 * float(np.median(np.diff(picos))))
    centros = np.array([_centroide_de_marca(curva, p, semiancho, config.iteraciones_centroide) for p in picos])
    return np.sort(centros[np.isfinite(centros)]), fwhm


# ============================================================
# SEGUIMIENTO DE MARCAS ENTRE FRANJAS
# ============================================================

def _paso_tipico(centros):
    """Paso típico entre marcas vecinas de una franja: mediana de las diferencias consecutivas."""
    if len(centros) < 2:
        return np.nan
    return float(np.median(np.diff(centros)))


def _seguir_marcas(centros_por_franja, franja_ref, paso_ref_px, tolerancia):
    """Sigue cada marca de la franja de referencia hacia arriba y hacia abajo.

    Devuelve una matriz (n_franjas x n_marcas) con la posición de cada marca en cada franja (nan donde no se
    la vio) y el arreglo k (0, 1, 2, ...) de la franja de referencia. Una marca de la franja siguiente se une a
    la marca seguida si está a menos de tolerancia x paso (la inclinación mueve una marca muy poco por franja)."""
    centros_ref = centros_por_franja[franja_ref]
    n_franjas = len(centros_por_franja)
    posiciones = np.full((n_franjas, len(centros_ref)), np.nan)
    posiciones[franja_ref] = centros_ref
    for sentido in (+1, -1):
        previa = centros_ref.copy()
        franja = franja_ref + sentido
        while 0 <= franja < n_franjas:
            centros = centros_por_franja[franja]
            actual = np.full(len(centros_ref), np.nan)
            if len(centros):
                for j, x_previa in enumerate(previa):
                    if not np.isfinite(x_previa):
                        continue
                    distancia = np.abs(centros - x_previa)
                    i = int(np.argmin(distancia))
                    if distancia[i] < tolerancia * paso_ref_px:
                        actual[j] = centros[i]
            posiciones[franja] = actual
            # la referencia siguiente es la posición actual, y si no se vio queda la anterior (la marca puede reaparecer)
            previa = np.where(np.isfinite(actual), actual, previa)
            franja += sentido
    return posiciones


# ============================================================
# AJUSTES
# ============================================================

def _ajuste_recta(k, x, pesos=None):
    """Mínimos cuadrados de x = x0 + paso * k. Devuelve (paso, x0)."""
    paso, x0 = np.polyfit(k, x, 1, w=pesos)
    return float(paso), float(x0)


def _ajuste_robusto_recta(k, x, k_mad):
    """Ajuste de recta con descarte iterativo de atípicas (> k_mad MAD). Devuelve (paso, x0, máscara de usadas)."""
    usada = np.ones(len(k), dtype=bool)
    for _ in range(6):
        paso, x0 = _ajuste_recta(k[usada], x[usada])
        residuo = x - (x0 + paso * k)
        mad = 1.4826 * np.median(np.abs(residuo[usada] - np.median(residuo[usada])))
        mad = max(mad, 1e-6)
        nueva = np.abs(residuo - np.median(residuo[usada])) < k_mad * mad
        if nueva.sum() < MIN_MARCAS_PARA_AJUSTAR or np.array_equal(nueva, usada):
            break
        usada = nueva
    paso, x0 = _ajuste_recta(k[usada], x[usada])
    return paso, x0, usada


def _sortear_con_variacion(generador, k, minimo_valores_de_k):
    """Elige con reposición len(k) marcas; repite el sorteo si hay menos de minimo_valores_de_k números de marca distintos."""
    while True:
        elegidas = generador.integers(0, len(k), len(k))
        if len(np.unique(k[elegidas])) >= minimo_valores_de_k:
            return elegidas


def _paso_local(k, x, grado, k_grilla):
    """Paso local (derivada de la posición contra k) de un polinomio de ese grado ajustado a las marcas, en k_grilla."""
    return np.polyval(np.polyder(np.polyfit(k, x, grado)), k_grilla)


def _bootstrap(k, x, grado, k_grilla, n_remuestras, semilla):
    """Bootstrap sobre las marcas. Devuelve (desvío del paso, varianza de ruido del paso local promediada en el campo).

    El paso es la pendiente de la recta. El segundo valor (nan si grado < 2) es cuánta varianza le agrega el ruido
    al paso local que da el polinomio: sirve para restarla de la variación observada del paso en el campo."""
    generador = np.random.default_rng(semilla)
    pasos = np.empty(n_remuestras)
    pasos_locales = np.empty((n_remuestras, len(k_grilla))) if grado >= 2 else None
    for i in range(n_remuestras):
        elegidas = _sortear_con_variacion(generador, k, max(2, grado + 1))
        pasos[i] = np.polyfit(k[elegidas], x[elegidas], 1)[0]
        if grado >= 2:
            pasos_locales[i] = _paso_local(k[elegidas], x[elegidas], grado, k_grilla)
    var_ruido = float(np.mean(np.var(pasos_locales, axis=0, ddof=1))) if grado >= 2 else np.nan
    return float(np.std(pasos, ddof=1)), var_ruido


# ============================================================
# MEDICIÓN
# ============================================================

def medir_escala_grilla(imagen, um_entre_marcas, config=None, canal="gris", incertidumbre_nominal_um=0.0):
    """Mide la escala (um/px) de una foto de grilla y devuelve un ResultadoEscala.

    imagen: array de la foto (color BGR o un solo canal) con marcas paralelas equiespaciadas, verticales u
        horizontales, claras u oscuras. Si hay marcas largas (cada tantas cortas) se usan todas: el paso que se
        mide es el de la familia más densa, que es la que tiene todas las marcas.
    um_entre_marcas: distancia física entre dos marcas vecinas de la familia más densa [um].
    incertidumbre_nominal_um: tolerancia de ese paso (dato del fabricante de la grilla) [um]; por defecto 0.
    Levanta ValueError si no se ven al menos MIN_MARCAS_PARA_AJUSTAR marcas."""
    config = config if config is not None else ConfigGrilla()
    gris = canal_de_trabajo(imagen, canal)
    advertencias = []

    traspuesta = _marcas_son_horizontales(gris)
    if traspuesta:
        gris = np.ascontiguousarray(gris.T)
    alto, ancho = gris.shape

    # --- franjas ---
    fila_min = int(config.fraccion_vertical_util[0] * alto)
    fila_max = int(config.fraccion_vertical_util[1] * alto)
    inicios = np.arange(fila_min, fila_max - config.alto_franja_px + 1, config.alto_franja_px)
    if len(inicios) < 3:
        raise ValueError("la imagen es muy baja para repartirla en franjas; achicar alto_franja_px.")
    franjas_y = inicios + config.alto_franja_px / 2.0
    perfiles = [_perfil_franja(gris, ini, ini + config.alto_franja_px) for ini in inicios]
    signo = _signo_de_las_marcas(perfiles[len(perfiles) // 2])

    centros_por_franja = []
    for perfil in perfiles:
        centros, _ = _centros_de_franja(perfil, signo, config)
        centros_por_franja.append(centros)
    cantidades = np.array([len(c) for c in centros_por_franja])
    if cantidades.max() < MIN_MARCAS_PARA_AJUSTAR:
        raise ValueError(f"se ven como máximo {cantidades.max()} marcas en una franja; hacen falta al menos "
                         f"{MIN_MARCAS_PARA_AJUSTAR}. Revisar el enfoque, el contraste o el campo.")

    # --- franja de referencia: la que más marcas ve (y, entre empates, la más cercana al centro) ---
    candidatas = np.flatnonzero(cantidades == cantidades.max())
    franja_ref = int(candidatas[np.argmin(np.abs(franjas_y[candidatas] - alto / 2.0))])
    paso_ref_px = _paso_tipico(centros_por_franja[franja_ref])

    # --- seguimiento entre franjas y números de marca ---
    posiciones = _seguir_marcas(centros_por_franja, franja_ref, paso_ref_px, config.tolerancia_seguimiento)
    # k entero por la separación respecto de la primera marca de la franja de referencia, redondeada al paso
    centros_ref = centros_por_franja[franja_ref]
    k_ref = np.round((centros_ref - centros_ref[0]) / paso_ref_px)
    # una marca no vista en la referencia (hueco) deja un salto entero en k: está bien, no se la inventa

    n_franjas_total = len(franjas_y)
    visibles = np.isfinite(posiciones)
    cuenta_franjas = visibles.sum(axis=0)
    conservar = cuenta_franjas >= max(3, config.fraccion_franjas_minima * n_franjas_total)
    if conservar.sum() < MIN_MARCAS_PARA_AJUSTAR:
        raise ValueError("se siguen muy pocas marcas a lo largo de las franjas; revisar la imagen.")

    # --- inclinación: pendiente de cada marca contra y; se usa la mediana ---
    pendientes = []
    for j in np.flatnonzero(conservar):
        ok = visibles[:, j]
        if ok.sum() >= 3:
            pendientes.append(np.polyfit(franjas_y[ok], posiciones[ok, j], 1)[0])
    pendiente = float(np.median(pendientes)) if pendientes else 0.0
    inclinacion = float(np.degrees(np.arctan(pendiente)))
    if abs(inclinacion) > config.inclinacion_maxima_grados:
        advertencias.append(f"las marcas están inclinadas {inclinacion:.1f} grados; girar la grilla o usar una imagen más alineada.")

    # --- posición de cada marca (a la altura central, sin la inclinación) ---
    y_central = alto / 2.0
    posiciones_corregidas = posiciones[:, conservar] - pendiente * (franjas_y[:, None] - y_central)
    k_todas = k_ref
    k = k_todas[conservar]
    x = np.nanmean(posiciones_corregidas, axis=0)

    # --- ajuste robusto ---
    paso_horizontal, x0, usada = _ajuste_robusto_recta(k, x, config.k_mad)
    n_usadas = int(usada.sum())
    if n_usadas < MIN_MARCAS_PARA_AJUSTAR:
        raise ValueError("después de descartar atípicas quedan muy pocas marcas.")
    if n_usadas < MIN_MARCAS_RECOMENDADAS:
        advertencias.append(f"solo {n_usadas} marcas: el error estimado es poco confiable (se recomiendan {MIN_MARCAS_RECOMENDADAS} o más).")
    residuos = x - (x0 + paso_horizontal * k)
    # chequeo de que de verdad hay una grilla: la mayoría de las marcas detectadas cae sobre una recta
    rms_residuos = float(np.sqrt(np.mean(residuos[usada] ** 2)))
    if n_usadas < config.fraccion_usada_minima * int(conservar.sum()) or rms_residuos > config.rms_residuo_maximo_rel * paso_horizontal:
        raise ValueError(f"las marcas detectadas no son equiespaciadas (se usan {n_usadas} de {int(conservar.sum())}; "
                         f"residuo rms {rms_residuos:.1f} px sobre un paso de {paso_horizontal:.1f} px): "
                         "no parece una grilla, o está muy desenfocada.")
    coseno = float(np.cos(np.arctan(pendiente)))
    paso_perpendicular = paso_horizontal * coseno

    # --- error estadístico y no linealidad: bootstrap sobre las marcas usadas ---
    k_usadas, x_usadas = k[usada], x[usada]
    if n_usadas >= MIN_MARCAS_PARA_NO_LINEALIDAD_CUBICA:
        grado = 3        # un polinomio cúbico capta tanto un paso que crece hacia un lado como uno que crece hacia los bordes
    elif n_usadas >= MIN_MARCAS_PARA_NO_LINEALIDAD_CUADRATICA:
        grado = 2
    else:
        grado = 1
        advertencias.append("pocas marcas para evaluar si el paso cambia a lo largo del campo: no se incluye ese error.")
    k_grilla = np.linspace(k_usadas.min(), k_usadas.max(), 60)
    desvio_paso, var_ruido_local = _bootstrap(k_usadas, x_usadas, grado, k_grilla, config.n_bootstrap, config.semilla)
    error_estadistico_rel = desvio_paso / paso_horizontal

    # No linealidad: desvío típico del paso local a lo largo del campo (el campo se recorre parejo en k). Lo que
    # se observa incluye el ruido del propio ajuste, que se resta en cuadratura: solo cuenta la variación real.
    no_linealidad_rel = 0.0
    paso_local_min = paso_local_max = np.nan
    if grado >= 2:
        paso_local = _paso_local(k_usadas, x_usadas, grado, k_grilla) * coseno
        variacion_real = np.sqrt(max(float(np.var(paso_local)) - var_ruido_local * coseno ** 2, 0.0))
        no_linealidad_rel = variacion_real / float(np.mean(paso_local))
        paso_local_min, paso_local_max = float(paso_local.min()), float(paso_local.max())
    # pasos de las mitades izquierda y derecha (para mirar, no entran en el error)
    mitad = np.median(x_usadas)
    izquierda, derecha = x_usadas < mitad, x_usadas >= mitad
    paso_izq = paso_der = np.nan
    if izquierda.sum() >= 3 and derecha.sum() >= 3:
        paso_izq = _ajuste_recta(k_usadas[izquierda], x_usadas[izquierda])[0] * coseno
        paso_der = _ajuste_recta(k_usadas[derecha], x_usadas[derecha])[0] * coseno

    # --- marcas largas: cada cuántas marcas aparece una que atraviesa casi todas las franjas ---
    largas = np.flatnonzero(cuenta_franjas >= 0.9 * n_franjas_total)
    k_largas = k_todas[largas]
    marcas_por_larga = float(np.median(np.diff(k_largas))) if len(k_largas) >= 3 else np.nan
    if np.isfinite(marcas_por_larga) and marcas_por_larga <= 1.01:
        marcas_por_larga = np.nan   # todas las marcas son iguales: no hay familia de largas

    um_por_px = um_entre_marcas / paso_perpendicular
    error_nominal_rel = incertidumbre_nominal_um / um_entre_marcas

    return ResultadoEscala(
        um_entre_marcas=um_entre_marcas, paso_px=paso_perpendicular, um_por_px=um_por_px,
        error_estadistico_rel=error_estadistico_rel, no_linealidad_rel=no_linealidad_rel,
        error_nominal_rel=error_nominal_rel,
        n_marcas=n_usadas, n_marcas_detectadas=int(conservar.sum()), n_franjas=n_franjas_total,
        inclinacion_grados=inclinacion, imagen_traspuesta=traspuesta, marcas_por_marca_larga=marcas_por_larga,
        paso_izquierda_px=paso_izq, paso_derecha_px=paso_der, paso_local_min_px=paso_local_min,
        paso_local_max_px=paso_local_max, advertencias=advertencias,
        indices_k=k, posiciones_px=x, residuos_px=residuos, usada=usada,
        franja_referencia=franja_ref, perfil_referencia=perfiles[franja_ref],
        centros_referencia_px=centros_por_franja[franja_ref], franjas_y_px=franjas_y,
        centros_por_franja=centros_por_franja, ancho_imagen_px=ancho, alto_imagen_px=alto,
    )


# %%
