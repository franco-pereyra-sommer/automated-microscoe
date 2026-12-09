# %%

"""
Ruido temporal de la cámara a partir de pilas de cuadros idénticos (campo en blanco y campo en negro) y modelo de
cómo cambia el ruido con el nivel de gris.
Carpeta: 26.11.11 resolucion y contraste          Inicio: 2026-12-09
Objetivo: dar, por canal, el nivel medio, el ruido temporal (en niveles de gris del ARCHIVO, no lineales) y cuánto
    depende ese ruido del nivel, para después calcular el rango dinámico, el contraste mínimo detectable y la razón
    contraste a ruido de un glóbulo (contraste_con_ruido.py).
Enfoque (qué se propone para resolverlo):
    1. Ruido temporal por pares de cuadros idénticos (EMVA 1288, versión lineal): sigma^2 = (1/(2NM)) sum (y1 - y2)^2
       - (1/2) (mu1 - mu2)^2. Al restar dos cuadros se cancelan el patrón fijo y la iluminación desigual (viñeteo), que
       una sola foto mezclaría con el ruido. Se usan pares disjuntos (0,1), (2,3), ...; el desvío entre pares dice qué tan
       estable es la medida.
    2. Con la pila entera: media y varianza temporal de CADA píxel (n - 1 en el denominador). Sirven para ver cómo cambia
       el ruido con el nivel sin más fotos: el viñeteo del campo blanco da píxeles de niveles distintos, y los
       agrupamos por nivel medio (curva sigma contra nivel).
    3. Dos modelos de ruido contra nivel, para comparar:
         - de dos puntos: sigma^2 lineal entre el negro y el blanco (el modelo del EMVA: ruido de lectura más ruido de
           disparo, que crece con la señal). Supone cámara lineal y ruido de disparo dominante.
         - medido: la curva del paso 2 (no supone nada), que solo vale dentro del rango de niveles medido.
    4. La correlación espacial de la imagen diferencia (píxeles vecinos): con JPEG y demosaicado el ruido de píxeles
       vecinos NO es independiente, y promediar N píxeles no baja el ruido en raiz(N).
Módulos base que usa: ninguno. Todo es imagen pura.
Propuestas para la base (si hay): ninguna por ahora (Franco, 2026-11-11: no agregar nada a la base todavía).
Estado: EN PRUEBA        Resultado: probado con datos sintéticos (test_contraste_con_ruido.py); corrido sobre las 50 + 50
    fotos del 2026-11-25 (ver BITACORA).

Todo en niveles de gris del archivo (JPEG de la cámara, sin linealizar): el ruido en niveles de archivo es el ruido lineal
por la pendiente de la curva de tonos en ese nivel, y el negro puede estar recortado en 0.
"""

import re
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from resolucion_contraste import canal_de_trabajo


NIVEL_MAXIMO = 255.0                    # el archivo es de 8 bits
VARIANZA_CUANTIZACION = 1.0 / 12.0      # DN^2: lo que agrega redondear a enteros, aun sin ruido
# Historia del umbral: el EMVA 1288 no da por resuelta la varianza oscura menor que 0.24 DN^2 (en ese caso solo se informa
# una cota). Se usa para avisar; el piso con el que se calcula el rango dinámico es VARIANZA_CUANTIZACION (contraste_con_ruido.py).
VARIANZA_NEGRO_RESUELTA = 0.24          # DN^2
N_BINS_CURVA = 12                       # bins de igual cantidad de píxeles para la curva sigma contra nivel
MIN_PIXELES_POR_BIN = 2000              # con menos píxeles el promedio de las varianzas no es confiable


# ============================================================
# ESTADÍSTICOS DE UNA PILA DE CUADROS
# ============================================================

@dataclass
class EstadisticosDePila:
    """Lo que sale de una pila de cuadros idénticos en un canal (ver AcumuladorDePila)."""
    n_cuadros: int
    n_pares: int
    media_temporal: np.ndarray          # (alto, ancho) float32: media de cada píxel en los n cuadros
    varianza_temporal: np.ndarray       # (alto, ancho) float32: varianza de cada píxel (n - 1)
    medias_de_cuadro: np.ndarray        # (n,) media espacial de cada cuadro (sirve para ver la deriva de la luz)
    varianza_por_pares: float           # EMVA 1288: promedio sobre pares disjuntos
    varianza_por_pares_std: float       # desvío entre pares (nan con un solo par)
    correlacion_horizontal: float       # de la imagen diferencia, píxeles vecinos en una fila (lag 1)
    correlacion_vertical: float         # ídem en una columna
    fraccion_en_maximo: float           # fracción de los valores (todos los cuadros) iguales a NIVEL_MAXIMO
    fraccion_en_cero: float             # ídem en 0
    fraccion_sin_varianza: float        # fracción de píxeles idénticos en los n cuadros (varianza temporal 0)

    @property
    def nivel_medio(self):
        """Media espacial de la media temporal."""
        return float(np.mean(self.media_temporal))

    @property
    def sigma_por_pares(self):
        """Ruido temporal (desvío, en niveles de gris) por el método de pares del EMVA 1288."""
        return float(np.sqrt(self.varianza_por_pares))

    @property
    def sigma_por_pixel(self):
        """Ruido temporal medio calculado píxel a píxel con los n cuadros; debe parecerse a sigma_por_pares si la luz no deriva."""
        return float(np.sqrt(np.mean(self.varianza_temporal, dtype=np.float64)))

    @property
    def deriva_de_cuadros(self):
        """Desvío entre cuadros de la media espacial: si es comparable con sigma / sqrt(N píxeles) la luz es estable; si no, deriva."""
        return float(np.std(self.medias_de_cuadro, ddof=1))


class AcumuladorDePila:
    """Acumula cuadros de a uno (sin guardar la pila entera) y al final devuelve EstadisticosDePila con resumir().

    Cada cuadro es un array 2D (un canal). Los cuadros se emparejan en orden: (0,1), (2,3), ... para el método de pares; con
    una cantidad impar, el último cuadro cuenta para la varianza de cada píxel pero no tiene pareja.
    """

    def __init__(self, nivel_maximo=NIVEL_MAXIMO):
        self.nivel_maximo = nivel_maximo
        self._n = 0
        self._suma = None
        self._suma_cuadrados = None
        self._pendiente = None
        self._varianzas_de_pares = []
        self._correlaciones_h = []
        self._correlaciones_v = []
        self._medias_de_cuadro = []
        self._en_maximo = 0
        self._en_cero = 0

    def agregar(self, cuadro):
        """Suma un cuadro (2D). Todos los cuadros tienen que tener la misma forma."""
        cuadro = np.asarray(cuadro, dtype=np.float64)
        if cuadro.ndim != 2:
            raise ValueError(f"cada cuadro tiene que ser 2D (un canal); este tiene {cuadro.ndim} dimensiones.")
        if self._suma is None:
            self._suma = np.zeros_like(cuadro)
            self._suma_cuadrados = np.zeros_like(cuadro)
        elif cuadro.shape != self._suma.shape:
            raise ValueError(f"los cuadros no tienen la misma forma: {cuadro.shape} contra {self._suma.shape}.")
        self._suma += cuadro
        self._suma_cuadrados += cuadro ** 2
        self._n += 1
        self._medias_de_cuadro.append(float(cuadro.mean()))
        self._en_maximo += int(np.count_nonzero(cuadro >= self.nivel_maximo))
        self._en_cero += int(np.count_nonzero(cuadro <= 0.0))
        if self._pendiente is None:
            self._pendiente = cuadro
            return
        diferencia = cuadro - self._pendiente
        self._pendiente = None
        # EMVA 1288: (1/(2NM)) sum d^2 - (1/2) (media de d)^2 = (1/2) varianza espacial de d
        self._varianzas_de_pares.append(0.5 * float(np.mean(diferencia ** 2) - diferencia.mean() ** 2))
        centrada = diferencia - diferencia.mean()
        varianza = float(np.mean(centrada ** 2))
        if varianza > 0.0:
            self._correlaciones_h.append(float(np.mean(centrada[:, :-1] * centrada[:, 1:]) / varianza))
            self._correlaciones_v.append(float(np.mean(centrada[:-1, :] * centrada[1:, :]) / varianza))

    def resumir(self):
        """Devuelve los EstadisticosDePila. Falla si hay menos de 2 cuadros (no hay ruido temporal con uno solo)."""
        if self._n < 2:
            raise ValueError(f"hacen falta al menos 2 cuadros para medir ruido temporal; hay {self._n}.")
        media = self._suma / self._n
        varianza = np.maximum((self._suma_cuadrados - self._n * media ** 2) / (self._n - 1), 0.0)
        por_pares = np.array(self._varianzas_de_pares)
        promedio_de = lambda valores: float(np.mean(valores)) if len(valores) else float("nan")
        total_de_valores = self._n * media.size
        return EstadisticosDePila(
            n_cuadros=self._n, n_pares=len(por_pares),
            media_temporal=media.astype(np.float32), varianza_temporal=varianza.astype(np.float32),
            medias_de_cuadro=np.array(self._medias_de_cuadro),
            varianza_por_pares=float(np.mean(por_pares)),
            varianza_por_pares_std=float(np.std(por_pares, ddof=1)) if por_pares.size > 1 else float("nan"),
            correlacion_horizontal=promedio_de(self._correlaciones_h), correlacion_vertical=promedio_de(self._correlaciones_v),
            fraccion_en_maximo=self._en_maximo / total_de_valores, fraccion_en_cero=self._en_cero / total_de_valores,
            fraccion_sin_varianza=float(np.mean(varianza == 0.0)))


def _clave_natural(ruta):
    """Orden natural (2 antes que 10) del nombre: las fotos vienen como '0 fecha.jpg', '1 fecha.jpg', ..., '10 fecha.jpg'."""
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", Path(ruta).name)]


def estadisticos_de_carpeta(carpeta, canales, patron="*.jpg"):
    """Lee las fotos de la carpeta (color, en el orden natural del nombre) y devuelve {canal: EstadisticosDePila}.

    Las fotos de la carpeta tienen que ser cuadros idénticos de la misma escena (mismos ajustes de cámara y de luz).
    canales: opciones de resolucion_contraste.CANALES ("gris", "B", "G", "R"). Cada foto se lee una sola vez.
    """
    rutas = sorted(Path(carpeta).glob(patron), key=_clave_natural)
    if len(rutas) < 2:
        raise ValueError(f"en {carpeta} hay {len(rutas)} fotos {patron}; hacen falta al menos 2.")
    acumuladores = {canal: AcumuladorDePila() for canal in canales}
    for ruta in rutas:
        imagen = cv2.imread(str(ruta), cv2.IMREAD_COLOR)
        if imagen is None:
            raise FileNotFoundError(f"no se pudo leer la foto: {ruta}")
        for canal, acumulador in acumuladores.items():
            acumulador.agregar(canal_de_trabajo(imagen, canal))
    return {canal: acumulador.resumir() for canal, acumulador in acumuladores.items()}


# ============================================================
# MODELOS DE RUIDO CONTRA NIVEL
# ============================================================

@dataclass
class ModeloRuido:
    """sigma^2 en función del nivel de gris, dada por puntos (nivel, varianza) unidos por tramos rectos.

    extrapola: fuera del rango de niveles, True sigue la recta del último tramo (modelo de dos puntos) y False se queda en
    el valor del extremo (curva medida: no se sabe qué pasa más allá de lo medido; dentro_del_rango() avisa).
    """
    nombre: str
    niveles: np.ndarray
    varianzas: np.ndarray
    extrapola: bool
    n_pixeles: np.ndarray = field(default_factory=lambda: np.array([]))      # por punto (solo la curva medida)

    def sigma(self, nivel):
        """Ruido (desvío, en niveles de gris) al nivel dado (escalar o array)."""
        nivel = np.asarray(nivel, dtype=float)
        varianza = np.interp(nivel, self.niveles, self.varianzas)
        if self.extrapola and self.niveles.size >= 2:
            pendiente_baja = (self.varianzas[1] - self.varianzas[0]) / (self.niveles[1] - self.niveles[0])
            pendiente_alta = (self.varianzas[-1] - self.varianzas[-2]) / (self.niveles[-1] - self.niveles[-2])
            varianza = np.where(nivel < self.niveles[0], self.varianzas[0] + pendiente_baja * (nivel - self.niveles[0]), varianza)
            varianza = np.where(nivel > self.niveles[-1], self.varianzas[-1] + pendiente_alta * (nivel - self.niveles[-1]), varianza)
        return np.sqrt(np.maximum(varianza, 0.0))

    def dentro_del_rango(self, nivel):
        """True donde el nivel cae entre el menor y el mayor nivel de los puntos."""
        nivel = np.asarray(nivel, dtype=float)
        return (nivel >= self.niveles[0]) & (nivel <= self.niveles[-1])


def modelo_de_dos_puntos(nivel_negro, varianza_negro, nivel_blanco, varianza_blanco):
    """sigma^2 lineal entre el negro y el blanco (y más allá, por extrapolación): el modelo del EMVA 1288 con ruido de lectura y de disparo."""
    if nivel_blanco <= nivel_negro:
        raise ValueError(f"el blanco ({nivel_blanco}) tiene que ser más claro que el negro ({nivel_negro}).")
    return ModeloRuido("dos puntos (negro y blanco)", np.array([nivel_negro, nivel_blanco], dtype=float),
                       np.array([varianza_negro, varianza_blanco], dtype=float), extrapola=True)


def modelo_medido(estadisticos_blanco, n_bins=N_BINS_CURVA, min_pixeles_por_bin=MIN_PIXELES_POR_BIN):
    """Curva sigma^2 contra nivel medida en la pila del campo blanco: los píxeles se agrupan por su media temporal en n_bins
    grupos de igual cantidad de píxeles y de cada grupo se toma el nivel medio y el promedio de las varianzas temporales.

    El rango de niveles sale del viñeteo del campo (el centro es más claro que los bordes), así que el nivel puede
    estar mezclado con la posición en la imagen (por ejemplo, una corrección de lente de la cámara puede amplificar el
    ruido en los bordes). Los niveles fuera del rango medido no se extrapolan (ver ModeloRuido).
    """
    media = estadisticos_blanco.media_temporal.ravel().astype(np.float64)
    varianza = estadisticos_blanco.varianza_temporal.ravel().astype(np.float64)
    bordes = np.unique(np.percentile(media, np.linspace(0.0, 100.0, n_bins + 1)))
    if bordes.size < 3:
        raise ValueError("el campo blanco casi no cambia de nivel entre píxeles: no se puede armar la curva de ruido contra nivel.")
    grupo = np.clip(np.searchsorted(bordes, media, side="right") - 1, 0, bordes.size - 2)
    cantidad = np.bincount(grupo, minlength=bordes.size - 1)
    niveles = np.bincount(grupo, weights=media, minlength=bordes.size - 1) / np.maximum(cantidad, 1)
    varianzas = np.bincount(grupo, weights=varianza, minlength=bordes.size - 1) / np.maximum(cantidad, 1)
    buenos = cantidad >= min_pixeles_por_bin
    if np.count_nonzero(buenos) < 2:
        raise ValueError(f"menos de 2 grupos tienen {min_pixeles_por_bin} píxeles: no se puede armar la curva de ruido contra nivel.")
    return ModeloRuido("curva medida (campo blanco)", niveles[buenos], varianzas[buenos], extrapola=False, n_pixeles=cantidad[buenos])


# %%
