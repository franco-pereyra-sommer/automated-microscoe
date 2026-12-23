# %%

"""
Resolución lateral con la grilla de líneas paralelas: perfiles de intensidad a lo largo de "rayos" perpendiculares a las líneas,
una gaussiana por cada línea que cruza un rayo y un mapa de la resolución sobre la foto.

Cómo se mide:
  1. El ángulo de las líneas sale del tensor de estructura de la foto (grilla_imagen.orientacion_de_lineas_grados).
  2. Se trazan n_rayos rayos perpendiculares a las líneas, equiespaciados a lo largo de ellas, que cubren toda la foto (cada uno
     recortado al rectángulo de la foto). El perfil de un rayo es el promedio de ancho_rayo_px píxeles vecinos tomados a lo largo
     de las líneas: baja el ruido y la inclinación residual no lo ensucia.
  3. Cada mínimo del perfil es una línea. Alrededor de cada uno se ajusta  I(s) = b0 + b1 (s - s0) - A exp(-(s - s0)^2 / (2 sigma^2))
     (fondo con pendiente menos una gaussiana) en una ventana de +-FRACCION_SEMIVENTANA pasos de la grilla. Se descartan los ajustes
     dudosos (ventana cortada por el borde, polvo del sensor, sin convergencia, sigma o centro pegados a su cota, amplitud chica,
     residuo grande) y se cuenta cuántos hubo de cada tipo.
  4. d = sigma y resolución = FACTOR_RESOLUCION * d (la misma definición de la comparación). Se informa la media de todas las
     resoluciones y, como incertidumbre, su desvío estándar (ddof=1).
  5. mapa_de_resolucion_um() pinta cada píxel de las líneas con la resolución del ajuste más cercano.
  6. resolucion_por_zonas() da la media y el desvío de la resolución en franjas iguales de la foto (arriba/medio/abajo e izquierda/centro/
     derecha): con eso se ve en números qué zona sale más enfocada y si hay un gradiente (inclinación del plano de enfoque).
  7. resolucion_por_linea() da la media de cada línea de la grilla y compara cuánto varía la resolución entre líneas con cuánto varía dentro de una
     misma línea: si lo de entre líneas domina, el mapa no muestra un gradiente de enfoque sino líneas de ancho propio distinto.

Advertencia: la sigma de una línea incluye el ancho propio de la línea de la grilla (el perfil medido es la línea convolucionada
con la respuesta del microscopio), así que la resolución que sale es una cota superior de la del sistema óptico.

Imagen pura: sin cámara ni impresora. Imágenes 2D de niveles de gris; geometría en píxeles, con (columna, fila) como (x, y).
"""

from collections import Counter
from dataclasses import dataclass

import numpy as np
from scipy import ndimage as ndi
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares
from scipy.signal import find_peaks

from comparacion_multifoto import FACTOR_RESOLUCION
from grilla_imagen import orientacion_de_lineas_grados


N_RAYOS = 60                          # rayos que cubren el ancho de la foto
ANCHO_RAYO_PX = 7                     # píxeles que se promedian a lo largo de las líneas en cada rayo
FRACCION_LARGO_MINIMO = 0.5           # se usan los rayos cuyo largo dentro de la foto es al menos esta fracción del más largo
SIGMA_DETECCION_PX = 3.0              # suavizado del perfil para encontrar los mínimos
FRACCION_DISTANCIA_PICOS = 0.55       # distancia mínima entre dos líneas, en pasos de la grilla
PROMINENCIA_MIN = 15.0                # profundidad mínima (niveles de gris) para que un mínimo cuente como línea
FRACCION_SEMIVENTANA = 0.42           # mitad de la ventana de ajuste, en pasos de la grilla
FRACCION_SIGMA_INICIAL = 0.10         # sigma de partida del ajuste, en pasos de la grilla
FRACCION_SIGMA_MIN = 0.01             # cotas de sigma, en pasos de la grilla
FRACCION_SIGMA_MAX = 0.35
DESPLAZAMIENTO_MAX_CENTRO_PX = 30.0   # cuánto puede moverse el centro del ajuste respecto del mínimo encontrado
TOLERANCIA_COTA = 0.02                # sigma a menos de esta fracción de una cota cuenta como pegado a ella
AMPLITUD_MIN = 20.0                   # amplitud mínima del ajuste (niveles de gris)
MAX_RMS_SOBRE_AMPLITUD = 0.08         # residuo (rms) máximo respecto de la amplitud
RADIO_RELLENO_EN_SEPARACIONES = 1.5   # el mapa pinta hasta esta distancia (en separaciones entre rayos) del ajuste más cercano
N_ZONAS = 3                           # franjas iguales de la foto (por filas y por columnas) para comparar la resolución entre zonas
MIN_PICOS_POR_LINEA = 10                # una línea de la grilla con menos picos no entra en la comparación entre líneas

VENTANA_CORTADA = "ventana cortada por el borde de la foto"
POLVO = "polvo del sensor en la ventana"
SIN_CONVERGENCIA = "el ajuste no convergió"
SIGMA_EN_COTA = "sigma pegado a su cota"
CENTRO_EN_COTA = "centro pegado a su cota"
AMPLITUD_CHICA = "amplitud menor al mínimo"
MAL_AJUSTE = "residuo grande"


@dataclass(frozen=True)
class Geometria:
    """Ejes de los rayos en una foto: (columna, fila) del centro, dirección de las líneas, normal a ellas (la de los rayos) y forma (alto, ancho)."""
    centro_col_px: float
    centro_fila_px: float
    direccion: tuple
    normal: tuple
    forma: tuple


@dataclass(frozen=True)
class Rayo:
    """Un rayo: u_px = su posición a lo largo de las líneas (desde el centro de la foto); [t_min_px, t_max_px] = su tramo dentro de la foto."""
    indice: int
    u_px: float
    t_min_px: float
    t_max_px: float


@dataclass(frozen=True)
class Pico:
    """Una línea ajustada: posición en la foto, sigma (px), amplitud (niveles de gris) y residuo rms del ajuste."""
    rayo: int
    col_px: float
    fila_px: float
    sigma_px: float
    amplitud: float
    rms_residuo: float


@dataclass
class ResultadoLateral:
    """Todo lo medido: ángulo de las líneas, rayos, picos aceptados, motivos de descarte y las estadísticas de la resolución."""
    angulo_lineas_grados: float
    um_por_px: float
    separacion_rayos_px: float
    rayos: list
    picos: list
    descartes: dict

    @property
    def resolucion_um(self):
        return np.array([FACTOR_RESOLUCION * p.sigma_px * self.um_por_px for p in self.picos])

    @property
    def n(self):
        return len(self.picos)

    @property
    def media_um(self):
        return float(np.mean(self.resolucion_um)) if self.n else float("nan")

    @property
    def desvio_um(self):
        return float(np.std(self.resolucion_um, ddof=1)) if self.n > 1 else float("nan")


# ============================================================
# RAYOS
# ============================================================

def _intervalo_t(origen, paso, minimo, maximo):
    """Valores de t con minimo <= origen + t * paso <= maximo, como (desde, hasta); vacío si desde > hasta."""
    if abs(paso) < 1e-12:
        return (-np.inf, np.inf) if minimo <= origen <= maximo else (np.inf, -np.inf)
    t1, t2 = (minimo - origen) / paso, (maximo - origen) / paso
    return min(t1, t2), max(t1, t2)


def _tramo_de_rayo(geometria, u_px, semiancho_px):
    """Tramo (t_min, t_max) del rayo en u_px que queda dentro de la foto, contando también las dos puntas de su ancho."""
    alto, ancho = geometria.forma
    desde, hasta = -np.inf, np.inf
    for v in (-semiancho_px, semiancho_px):
        origen_col = geometria.centro_col_px + (u_px + v) * geometria.direccion[0]
        origen_fila = geometria.centro_fila_px + (u_px + v) * geometria.direccion[1]
        for origen, paso, limite in ((origen_col, geometria.normal[0], ancho - 1), (origen_fila, geometria.normal[1], alto - 1)):
            t_desde, t_hasta = _intervalo_t(origen, paso, 0.0, float(limite))
            desde, hasta = max(desde, t_desde), min(hasta, t_hasta)
    return desde, hasta


def trazar_rayos(forma, angulo_lineas_grados, n_rayos=N_RAYOS, ancho_rayo_px=ANCHO_RAYO_PX, fraccion_largo_minimo=FRACCION_LARGO_MINIMO):
    """Rayos perpendiculares a las líneas, equiespaciados a lo largo de ellas y recortados a la foto. Devuelve (geometria, rayos, separacion_px).

    forma = (alto, ancho). Se usan los rayos cuyo largo dentro de la foto es al menos fraccion_largo_minimo del más largo, y se
    reparten n_rayos de a separacion_px entre el primero y el último posible (así cubren toda la foto en el sentido de las líneas)."""
    alto, ancho = forma
    th = np.radians(angulo_lineas_grados)
    geometria = Geometria((ancho - 1) / 2.0, (alto - 1) / 2.0, (float(np.cos(th)), float(np.sin(th))),
                          (float(-np.sin(th)), float(np.cos(th))), (alto, ancho))
    semiancho = (ancho_rayo_px - 1) / 2.0
    u_max = int(np.ceil(np.hypot(alto, ancho) / 2.0))
    candidatos = np.arange(-u_max, u_max + 1, dtype=float)
    largos = np.array([max(0.0, np.diff(_tramo_de_rayo(geometria, u, semiancho))[0]) for u in candidatos])
    buenos = candidatos[largos >= fraccion_largo_minimo * largos.max()]
    u_primero, u_ultimo = float(buenos.min()), float(buenos.max())
    separacion = (u_ultimo - u_primero) / n_rayos
    rayos = []
    for k in range(n_rayos):
        u = u_primero + (k + 0.5) * separacion
        t_min, t_max = _tramo_de_rayo(geometria, u, semiancho)
        rayos.append(Rayo(k, u, t_min, t_max))
    return geometria, rayos, separacion


def perfil_de_rayo(gris, geometria, rayo, ancho_rayo_px=ANCHO_RAYO_PX, polvo=None):
    """Perfil de un rayo: devuelve (t, perfil, hay_polvo), con t en px a lo largo del rayo (de a 1 px) y el perfil promediado en su ancho.

    hay_polvo: por muestra, True si algún píxel del ancho del rayo está en la máscara de polvo (None si no se pasó polvo)."""
    t = np.arange(np.ceil(rayo.t_min_px), np.floor(rayo.t_max_px) + 1.0)
    v = np.linspace(-(ancho_rayo_px - 1) / 2.0, (ancho_rayo_px - 1) / 2.0, ancho_rayo_px)[:, None]
    cols = geometria.centro_col_px + (rayo.u_px + v) * geometria.direccion[0] + t[None, :] * geometria.normal[0]
    filas = geometria.centro_fila_px + (rayo.u_px + v) * geometria.direccion[1] + t[None, :] * geometria.normal[1]
    perfil = ndi.map_coordinates(gris, [filas, cols], order=1, mode="nearest").mean(axis=0)
    hay_polvo = None
    if polvo is not None:
        hay_polvo = ndi.map_coordinates(polvo.astype(np.uint8), [filas, cols], order=0, mode="nearest").any(axis=0)
    return t, perfil, hay_polvo


# ============================================================
# AJUSTE DE CADA LÍNEA
# ============================================================

def _linea_gaussiana(parametros, s):
    b0, b1, amplitud, s0, sigma = parametros
    return b0 + b1 * (s - s0) - amplitud * np.exp(-0.5 * ((s - s0) / sigma) ** 2)


def _ajustar_gaussiana(s, perfil, s_pico, paso_px, amplitud_min=AMPLITUD_MIN, max_rms_sobre_amplitud=MAX_RMS_SOBRE_AMPLITUD):
    """Ajusta fondo con pendiente menos una gaussiana al tramo (s, perfil). Devuelve ((b0, b1, A, s0, sigma), rms) o (None, motivo)."""
    extremo = max(3, len(s) // 10)
    b0 = float(np.mean(np.r_[perfil[:extremo], perfil[-extremo:]]))
    b1 = float((perfil[-extremo:].mean() - perfil[:extremo].mean()) / (s[-1] - s[0]))
    sigma_min, sigma_max = FRACCION_SIGMA_MIN * paso_px, FRACCION_SIGMA_MAX * paso_px
    inicio = [b0, b1, max(b0 - float(perfil.min()), 1.0), s_pico, float(np.clip(FRACCION_SIGMA_INICIAL * paso_px, 2 * sigma_min, sigma_max / 2))]
    desplazamiento = DESPLAZAMIENTO_MAX_CENTRO_PX
    cotas = ([-np.inf, -np.inf, 0.0, s_pico - desplazamiento, sigma_min], [np.inf, np.inf, np.inf, s_pico + desplazamiento, sigma_max])
    ajuste = least_squares(lambda p: _linea_gaussiana(p, s) - perfil, inicio, bounds=cotas, x_scale=[50.0, 0.1, 50.0, 5.0, 5.0])
    if not ajuste.success:
        return None, SIN_CONVERGENCIA
    b0, b1, amplitud, s0, sigma = ajuste.x
    if sigma <= sigma_min * (1 + TOLERANCIA_COTA) or sigma >= sigma_max * (1 - TOLERANCIA_COTA):
        return None, SIGMA_EN_COTA
    if abs(s0 - s_pico) >= desplazamiento - 0.5:
        return None, CENTRO_EN_COTA
    if amplitud < amplitud_min:
        return None, AMPLITUD_CHICA
    rms = float(np.sqrt(np.mean(ajuste.fun ** 2)))
    if rms > max_rms_sobre_amplitud * amplitud:
        return None, MAL_AJUSTE
    return tuple(float(x) for x in ajuste.x), rms


def _ajustar_lineas_del_perfil(t, perfil, hay_polvo, paso_px):
    """Encuentra los mínimos de un perfil y ajusta cada uno. Devuelve (lista de (parametros, rms), Counter de motivos de descarte)."""
    descartes = Counter()
    if hay_polvo is not None and hay_polvo.any() and (~hay_polvo).sum() > 2:
        para_buscar = np.interp(t, t[~hay_polvo], perfil[~hay_polvo])        # el polvo no debe crear ni tapar mínimos
    else:
        para_buscar = perfil
    suave = gaussian_filter1d(para_buscar, SIGMA_DETECCION_PX, mode="nearest")
    indices, _ = find_peaks(-suave, distance=FRACCION_DISTANCIA_PICOS * paso_px, prominence=PROMINENCIA_MIN)
    ajustes = []
    for i in indices:
        en_ventana = np.abs(t - t[i]) <= FRACCION_SEMIVENTANA * paso_px
        if t[i] - FRACCION_SEMIVENTANA * paso_px < t[0] or t[i] + FRACCION_SEMIVENTANA * paso_px > t[-1]:
            descartes[VENTANA_CORTADA] += 1
            continue
        if hay_polvo is not None and hay_polvo[en_ventana].any():
            descartes[POLVO] += 1
            continue
        parametros, resto = _ajustar_gaussiana(t[en_ventana], perfil[en_ventana], float(t[i]), paso_px)
        if parametros is None:
            descartes[resto] += 1
        else:
            ajustes.append((parametros, resto))
    return ajustes, descartes


# ============================================================
# MEDICIÓN COMPLETA Y MAPA
# ============================================================

def medir_resolucion_lateral(gris, um_por_px, paso_um, n_rayos=N_RAYOS, ancho_rayo_px=ANCHO_RAYO_PX, angulo_lineas_grados=None,
                             polvo=None, fraccion_largo_minimo=FRACCION_LARGO_MINIMO):
    """Mide la resolución lateral de una foto de la grilla (ver el encabezado del módulo). Devuelve un ResultadoLateral.

    gris: foto 2D de niveles de gris. um_por_px: escala. paso_um: separación entre líneas de la grilla (10 um).
    angulo_lineas_grados: None = medirlo en la foto. polvo: máscara del polvo del sensor (los ajustes que la tocan se descartan)."""
    paso_px = paso_um / um_por_px
    if angulo_lineas_grados is None:
        angulo_lineas_grados = orientacion_de_lineas_grados(gris, ignorar=polvo)
    geometria, rayos, separacion = trazar_rayos(gris.shape, angulo_lineas_grados, n_rayos, ancho_rayo_px, fraccion_largo_minimo)
    picos, descartes = [], Counter()
    for rayo in rayos:
        t, perfil, hay_polvo = perfil_de_rayo(gris, geometria, rayo, ancho_rayo_px, polvo)
        ajustes, descartados = _ajustar_lineas_del_perfil(t, perfil, hay_polvo, paso_px)
        descartes.update(descartados)
        for (_, _, amplitud, s0, sigma), rms in ajustes:
            col = geometria.centro_col_px + rayo.u_px * geometria.direccion[0] + s0 * geometria.normal[0]
            fila = geometria.centro_fila_px + rayo.u_px * geometria.direccion[1] + s0 * geometria.normal[1]
            picos.append(Pico(rayo.indice, float(col), float(fila), float(sigma), float(amplitud), rms))
    return ResultadoLateral(angulo_lineas_grados, um_por_px, separacion, rayos, picos, dict(descartes))


def mapa_de_resolucion_um(resultado, mascara_lineas, radio_de_relleno_en_separaciones=RADIO_RELLENO_EN_SEPARACIONES):
    """Imagen (alto, ancho) con la resolución en um pintada sobre los píxeles de las líneas (NaN en el resto).

    Cada píxel de la máscara de líneas toma el valor del ajuste más cercano, si está a menos de radio_de_relleno_en_separaciones
    separaciones entre rayos; donde no hay ajuste cerca queda NaN (no se inventa un valor)."""
    forma = mascara_lineas.shape
    mapa = np.full(forma, np.nan)
    if resultado.n == 0:
        return mapa
    filas = np.clip(np.rint([p.fila_px for p in resultado.picos]).astype(int), 0, forma[0] - 1)
    cols = np.clip(np.rint([p.col_px for p in resultado.picos]).astype(int), 0, forma[1] - 1)
    centros = np.zeros(forma, dtype=bool)
    numero_de_pico = np.zeros(forma, dtype=np.int32)
    centros[filas, cols] = True
    numero_de_pico[filas, cols] = np.arange(resultado.n)
    distancia, (fila_cercana, col_cercana) = ndi.distance_transform_edt(~centros, return_indices=True)
    cerca = mascara_lineas & (distancia <= radio_de_relleno_en_separaciones * resultado.separacion_rayos_px)
    mapa[cerca] = resultado.resolucion_um[numero_de_pico[fila_cercana, col_cercana]][cerca]
    return mapa


def resolucion_por_zonas(resultado, forma, n_zonas=N_ZONAS):
    """Media, desvío (ddof=1) y cantidad de picos de la resolución (um) en n_zonas franjas iguales de la foto, por filas y por columnas.

    forma: (alto, ancho) de la foto. Devuelve {"filas": [(media, desvio, n), ...], "columnas": [...]}: las filas van de arriba a abajo y
    las columnas de izquierda a derecha; media o desvío NaN si la franja tiene menos de 1 o de 2 picos."""
    resolucion = resultado.resolucion_um
    zonas = {}
    for eje, posiciones, largo in (("filas", [p.fila_px for p in resultado.picos], forma[0]), ("columnas", [p.col_px for p in resultado.picos], forma[1])):
        franja = np.clip((np.asarray(posiciones) / largo * n_zonas).astype(int), 0, n_zonas - 1)
        zonas[eje] = []
        for k in range(n_zonas):
            valores = resolucion[franja == k]
            zonas[eje].append((float(valores.mean()) if len(valores) else float("nan"), float(valores.std(ddof=1)) if len(valores) > 1 else float("nan"), int(len(valores))))
    return zonas


def resolucion_por_linea(resultado, paso_um, min_picos=MIN_PICOS_POR_LINEA):
    """Resolución (um) de cada línea de la grilla, de arriba a abajo, y cuánto varía entre líneas y dentro de ellas.

    Las líneas se separan con v = fila - columna * tan(ángulo), constante a lo largo de cada una. Devuelve (lineas, desvio_entre_um,
    desvio_dentro_um): lineas es una lista de (media, desvío ddof=1, n); el desvío entre líneas es el de las medias de las líneas con al menos
    min_picos picos (ddof=1) y el de dentro, la raíz de la media de sus varianzas. NaN si no hay dos líneas con picos suficientes."""
    if resultado.n == 0:
        return [], float("nan"), float("nan")
    resolucion = resultado.resolucion_um
    tangente = np.tan(np.deg2rad(resultado.angulo_lineas_grados))
    v = np.array([p.fila_px - p.col_px * tangente for p in resultado.picos])
    separacion_v_px = paso_um / resultado.um_por_px / np.cos(np.deg2rad(resultado.angulo_lineas_grados))
    numero_de_linea = np.rint((v - v.min()) / separacion_v_px).astype(int)
    lineas = []
    for k in np.unique(numero_de_linea):
        valores = resolucion[numero_de_linea == k]
        lineas.append((float(valores.mean()), float(valores.std(ddof=1)) if len(valores) > 1 else float("nan"), int(len(valores))))
    suficientes = [(media, desvio) for media, desvio, n in lineas if n >= min_picos]
    if len(suficientes) < 2:
        return lineas, float("nan"), float("nan")
    return (lineas, float(np.std([media for media, _ in suficientes], ddof=1)), float(np.sqrt(np.mean([desvio ** 2 for _, desvio in suficientes]))))


# %%
