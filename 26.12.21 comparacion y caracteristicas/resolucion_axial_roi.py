# %%

"""
Resolución axial con la grilla: cuánto contraste se pierde al desenfocar, medido en un barrido en z, por regiones (ROI) de la foto.

Cómo se mide:
  1. leer_barrido_z(): las fotos del barrido ordenadas por z (el z sale del nombre del archivo) como una pila (n, alto, ancho).
  2. grilla_imagen.rois_rectangulares(): n_rois regiones rectangulares con la proporción de la foto (n_rois = 1, 4, 9, 16, ...: 1 es la foto entera),
     con nombres "[fila,columna]" empezando en [1,1] arriba a la izquierda. grilla_imagen.rois_con_linea() se queda con las que contienen alguna
     línea de la grilla (una región sin líneas no tiene contraste que medir).
  3. contraste_vs_z(): por ROI y por foto, el contraste de Michelson (Imax - Imin) / (Imax + Imin) con el máximo y el mínimo de los
     píxeles de la ROI. Los píxeles de polvo del sensor (manchas fijas, casi negras) no cuentan: si no, el mínimo sería el polvo.
  4. ajustar_parabola(): a C(z) se le ajusta y = y_v - a (z - z_v)^2 (y_v es el máximo del ajuste) con los puntos que están por
     encima de FRACCION_VENTANA_AJUSTE * C_max alrededor del máximo y los vecinos de cada lado (el contraste que queda lejos del foco
     no es parabólico: no entra al ajuste). Ese contraste de fondo no es cero, así que se mide aparte: el piso C0 es la mediana de C(z)
     en las fotos que están a más de DISTANCIA_PISO_UM del vértice. El ancho entre los dos puntos donde la parábola vale la mitad
     entre el piso y el vértice, C0 + NIVEL_DEL_ANCHO * (y_v - C0), es la "resolución axial" de la ROI.
  5. resolucion_axial_por_roi(): hace todo y resume con la media de los anchos de las ROIs con ajuste válido y su desvío (ddof=1).

Los extremos del contraste de Michelson son siempre el máximo y el mínimo exactos de los píxeles de la ROI (sin percentiles).

Un ajuste no es válido si el máximo está en un extremo del barrido, si la parábola no tiene máximo, si el vértice cae fuera de los
puntos con que se ajustó (sería extrapolar desde un solo flanco), si hay menos de MIN_PUNTOS_AJUSTE puntos, si hay menos de
MIN_PUNTOS_PISO fotos a más de DISTANCIA_PISO_UM del vértice (no se puede medir el piso) o si el vértice no supera al piso.
DISTANCIA_PISO_UM tiene que ser mayor que el semiancho del pico, o el piso incluye parte del flanco. Aparte se avisa
(dentro_del_barrido) si los dos puntos del ancho caen fuera del rango de z medido: en ese caso el ancho depende de que la curva sea
simétrica en lo que no se midió.

Imagen pura: sin cámara ni impresora. Fotos 2D de niveles de gris; z en mm (como en el nombre de las fotos), anchos en um.
"""

import re
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from grilla_imagen import (
    FRACCION_MIN_LINEA,
    mascara_de_lineas,
    mascara_de_polvo,
    rois_con_linea,
    rois_rectangulares,
)
from resolucion_contraste import canal_de_trabajo


PATRON_COORDENADAS = re.compile(r"\(([-\d.]+), ([-\d.]+), ([-\d.]+)\)")     # "... (x, y, z).jpg": z es el tercer número
FRACCION_VENTANA_AJUSTE = 0.5     # se ajusta con los puntos contiguos al máximo que valen al menos esta fracción de él
MIN_PUNTOS_AJUSTE = 4             # si la ventana tiene menos puntos se le suman los vecinos más altos hasta llegar a esto
NIVEL_DEL_ANCHO = 0.5             # el ancho se mide donde la parábola vale el piso más esta fracción de (máximo - piso)
DISTANCIA_PISO_UM = 15.0          # el piso de C(z) es la mediana de las fotos que están a más de esta distancia (um) del vértice
MIN_PUNTOS_PISO = 3               # con menos fotos que estas lejos del vértice no hay piso que medir
UM_POR_MM = 1000.0

MOTIVO_BORDE = "el máximo está en un extremo del barrido"
MOTIVO_SIN_MAXIMO = "la parábola no tiene máximo"
MOTIVO_VERTICE_FUERA = "el vértice cae fuera de los puntos del ajuste (sería extrapolar)"
MOTIVO_POCOS_PUNTOS = "menos puntos que el mínimo"
MOTIVO_SIN_PISO = "faltan fotos lejos del vértice para medir el piso"
MOTIVO_PISO_ALTO = "el vértice no supera al piso"


@dataclass(frozen=True)
class AjusteParabola:
    """y = y_v - a (z - z_v)^2 ajustada a C(z). z_v en mm, a en 1/um^2, ancho en um (entre los puntos donde vale piso + NIVEL_DEL_ANCHO * (y_v - piso))."""
    valido: bool
    motivo: str                  # "" si el ajuste es válido
    z_vertice_mm: float = np.nan
    y_vertice: float = np.nan
    curvatura_por_um2: float = np.nan
    ancho_um: float = np.nan
    z_izquierda_mm: float = np.nan
    z_derecha_mm: float = np.nan
    primero: int = -1            # índices de las fotos del barrido que se usaron (ambos incluidos)
    ultimo: int = -1
    rms_residuo: float = np.nan
    dentro_del_barrido: bool = False
    piso: float = np.nan         # mediana de C(z) en las fotos a más de DISTANCIA_PISO_UM del vértice
    indices_piso: tuple = ()     # índices de esas fotos

    @property
    def n_puntos_piso(self):
        return len(self.indices_piso)

    def evaluar(self, z_mm):
        """Valor de la parábola ajustada en z_mm."""
        return self.y_vertice - self.curvatura_por_um2 * ((np.asarray(z_mm, dtype=float) - self.z_vertice_mm) * UM_POR_MM) ** 2


@dataclass
class ResultadoAxial:
    """Todo lo medido en un barrido: contraste y ajuste de cada ROI con línea, ROIs descartadas y el resumen de los anchos."""
    z_mm: np.ndarray
    paso_z_um: float
    rois: dict                   # nombre -> (slice de filas, slice de columnas), todas las ROIs
    fraccion_de_linea: dict      # nombre -> fracción de píxeles de línea de la ROI
    validas: list                # nombres de las ROIs con línea
    descartadas: list            # nombres de las ROIs sin línea
    contraste: dict              # nombre (de las válidas) -> C(z)
    ajustes: dict                # nombre (de las válidas) -> AjusteParabola
    indice_de_referencia: int    # foto del barrido con la que se buscaron las líneas
    mascara_lineas: np.ndarray
    polvo: np.ndarray

    @property
    def anchos_um(self):
        return np.array([a.ancho_um for a in self.ajustes.values() if a.valido])

    @property
    def n_ajustes(self):
        return int(len(self.anchos_um))

    @property
    def media_um(self):
        return float(np.mean(self.anchos_um)) if self.n_ajustes else float("nan")

    @property
    def desvio_um(self):
        return float(np.std(self.anchos_um, ddof=1)) if self.n_ajustes > 1 else float("nan")


# ============================================================
# LECTURA DEL BARRIDO
# ============================================================

def rutas_de_barrido(carpeta):
    """Las fotos .jpg de un barrido en z, con z creciente. Devuelve [(z_mm, ruta)]; el z sale del "(x, y, z)" del nombre, en mm."""
    con_z = []
    for ruta in Path(carpeta).glob("*.jpg"):
        coincidencia = PATRON_COORDENADAS.search(ruta.name)
        if coincidencia is None:
            raise ValueError(f"el nombre {ruta.name!r} no tiene las coordenadas '(x, y, z)'")
        con_z.append((float(coincidencia.group(3)), ruta))
    if not con_z:
        raise FileNotFoundError(f"no hay fotos .jpg en {carpeta}")
    con_z.sort()
    if any(b[0] <= a[0] for a, b in zip(con_z, con_z[1:])):
        raise ValueError(f"hay dos fotos con el mismo z en {carpeta}")
    return con_z


def leer_barrido_z(carpeta, canal="gris"):
    """Lee las fotos de un barrido en z (ver rutas_de_barrido). Devuelve (z_mm, pila): z creciente y pila float32 de forma (n, alto, ancho)."""
    con_z = rutas_de_barrido(carpeta)
    pila = None
    for k, (_, ruta) in enumerate(con_z):
        imagen = cv2.imread(str(ruta), cv2.IMREAD_COLOR)
        if imagen is None:
            raise FileNotFoundError(f"no se pudo leer la imagen: {ruta}")
        if pila is None:
            pila = np.empty((len(con_z),) + imagen.shape[:2], dtype=np.float32)
        pila[k] = canal_de_trabajo(imagen, canal)
    return np.array([z for z, _ in con_z]), pila


# ============================================================
# CONTRASTE Y PARÁBOLA
# ============================================================

def contraste_de_michelson(valores):
    """(Imax - Imin) / (Imax + Imin) de un conjunto de píxeles, con su máximo y su mínimo exactos."""
    minimo, maximo = float(np.min(valores)), float(np.max(valores))
    return (maximo - minimo) / (maximo + minimo)


def contraste_vs_z(pila, rois, polvo):
    """Contraste de Michelson de cada foto del barrido en cada ROI, sin los píxeles de polvo. Devuelve {nombre: array (n_fotos,)}."""
    contraste = {}
    for nombre, (filas, cols) in rois.items():
        sin_polvo = ~polvo[filas, cols]
        contraste[nombre] = np.array([contraste_de_michelson(foto[filas, cols][sin_polvo]) for foto in pila])
    return contraste


def piso_de_contraste(z_mm, contraste, z_vertice_mm, distancia_piso_um=DISTANCIA_PISO_UM):
    """Piso de C(z): la mediana de las fotos que están a más de distancia_piso_um del vértice (un punto suelto no la mueve). Devuelve (piso, índices de esas fotos); piso es nan si no hay ninguna."""
    lejos = np.flatnonzero(np.abs(np.asarray(z_mm, dtype=float) - z_vertice_mm) * UM_POR_MM > distancia_piso_um)
    piso = float(np.median(np.asarray(contraste, dtype=float)[lejos])) if len(lejos) else float("nan")
    return piso, tuple(int(i) for i in lejos)


def ajustar_parabola(z_mm, contraste, fraccion_ventana=FRACCION_VENTANA_AJUSTE, min_puntos=MIN_PUNTOS_AJUSTE, nivel_del_ancho=NIVEL_DEL_ANCHO,
                     distancia_piso_um=DISTANCIA_PISO_UM, min_puntos_piso=MIN_PUNTOS_PISO):
    """Ajusta y = y_v - a (z - z_v)^2 a C(z) cerca de su máximo y mide el ancho donde vale piso + nivel_del_ancho * (y_v - piso). Devuelve un AjusteParabola.

    La ventana es el tramo contiguo alrededor del máximo con C >= fraccion_ventana * C_max, con al menos un vecino de cada lado del
    máximo y ampliado con el vecino más alto hasta tener min_puntos puntos. El ajuste vale solo si su vértice cae dentro de la ventana,
    si hay al menos min_puntos_piso fotos a más de distancia_piso_um del vértice (con ellas se mide el piso, ver piso_de_contraste) y si el vértice supera al piso."""
    z_mm, contraste = np.asarray(z_mm, dtype=float), np.asarray(contraste, dtype=float)
    k = int(np.argmax(contraste))
    if k == 0 or k == len(z_mm) - 1:
        return AjusteParabola(False, MOTIVO_BORDE)
    primero = ultimo = k
    while primero > 0 and contraste[primero - 1] >= fraccion_ventana * contraste[k]:
        primero -= 1
    while ultimo < len(z_mm) - 1 and contraste[ultimo + 1] >= fraccion_ventana * contraste[k]:
        ultimo += 1
    primero, ultimo = min(primero, k - 1), max(ultimo, k + 1)          # un vecino de cada lado como mínimo: con un solo flanco el vértice sería una extrapolación
    while ultimo - primero + 1 < min_puntos and (primero > 0 or ultimo < len(z_mm) - 1):
        izquierda = contraste[primero - 1] if primero > 0 else -np.inf
        derecha = contraste[ultimo + 1] if ultimo < len(z_mm) - 1 else -np.inf
        if izquierda >= derecha:
            primero -= 1
        else:
            ultimo += 1
    if ultimo - primero + 1 < min_puntos:
        return AjusteParabola(False, MOTIVO_POCOS_PUNTOS)
    z_ventana, c_ventana = z_mm[primero:ultimo + 1], contraste[primero:ultimo + 1]
    z_centro = float(z_ventana.mean())
    x_um = (z_ventana - z_centro) * UM_POR_MM
    a2, a1, a0 = np.polyfit(x_um, c_ventana, 2)
    if a2 >= 0:
        return AjusteParabola(False, MOTIVO_SIN_MAXIMO, primero=primero, ultimo=ultimo)
    x_vertice = -a1 / (2.0 * a2)
    y_vertice = a0 - a1 ** 2 / (4.0 * a2)
    z_vertice = z_centro + x_vertice / UM_POR_MM
    if not (z_ventana[0] <= z_vertice <= z_ventana[-1]) or y_vertice <= 0:
        return AjusteParabola(False, MOTIVO_VERTICE_FUERA, primero=primero, ultimo=ultimo)
    piso, indices_piso = piso_de_contraste(z_mm, contraste, z_vertice, distancia_piso_um)
    if len(indices_piso) < min_puntos_piso:
        return AjusteParabola(False, MOTIVO_SIN_PISO, primero=primero, ultimo=ultimo)
    if y_vertice <= piso:
        return AjusteParabola(False, MOTIVO_PISO_ALTO, primero=primero, ultimo=ultimo, piso=piso, indices_piso=indices_piso)
    curvatura = -a2
    semiancho_um = float(np.sqrt((1.0 - nivel_del_ancho) * (y_vertice - piso) / curvatura))
    z_izquierda, z_derecha = z_vertice - semiancho_um / UM_POR_MM, z_vertice + semiancho_um / UM_POR_MM
    residuo = c_ventana - np.polyval([a2, a1, a0], x_um)
    return AjusteParabola(True, "", float(z_vertice), float(y_vertice), float(curvatura), 2.0 * semiancho_um, float(z_izquierda), float(z_derecha),
                          primero, ultimo, float(np.sqrt(np.mean(residuo ** 2))), bool(z_mm[0] <= z_izquierda and z_derecha <= z_mm[-1]),
                          piso=piso, indices_piso=indices_piso)


# ============================================================
# TODO JUNTO
# ============================================================

def resolucion_axial_por_roi(pila, z_mm, n_rois, fraccion_min_linea=FRACCION_MIN_LINEA, fraccion_ventana=FRACCION_VENTANA_AJUSTE,
                             min_puntos=MIN_PUNTOS_AJUSTE, nivel_del_ancho=NIVEL_DEL_ANCHO, distancia_piso_um=DISTANCIA_PISO_UM):
    """Resolución axial de un barrido en z (ver el encabezado del módulo). Devuelve un ResultadoAxial.

    pila: (n, alto, ancho) de niveles de gris; z_mm: z de cada foto (creciente). n_rois: 1, 4, 9, 16, ...
    El polvo se busca en el máximo de la pila y las líneas en la foto más contrastada (mayor desvío estándar espacial)."""
    z_mm = np.asarray(z_mm, dtype=float)
    polvo = mascara_de_polvo(pila.max(axis=0))
    indice_de_referencia = int(np.argmax([foto.std() for foto in pila]))
    lineas, _ = mascara_de_lineas(pila[indice_de_referencia], polvo)
    rois = rois_rectangulares(pila.shape[1:], n_rois)
    validas, fracciones = rois_con_linea(rois, lineas, fraccion_min_linea)
    contraste = contraste_vs_z(pila, {nombre: rois[nombre] for nombre in validas}, polvo)
    ajustes = {nombre: ajustar_parabola(z_mm, c, fraccion_ventana, min_puntos, nivel_del_ancho, distancia_piso_um) for nombre, c in contraste.items()}
    paso_z_um = float(np.median(np.diff(z_mm)) * UM_POR_MM)
    return ResultadoAxial(z_mm, paso_z_um, rois, fracciones, validas, [n for n in rois if n not in validas], contraste, ajustes,
                          indice_de_referencia, lineas, polvo)


# %%
