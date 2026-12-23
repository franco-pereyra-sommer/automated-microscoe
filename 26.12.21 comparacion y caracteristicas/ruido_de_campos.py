# %%

"""
Ruido temporal de la cámara medido con fotos de un campo en blanco y de un campo en negro (50 fotos de cada uno, con los mismos
parámetros que la foto de la grilla).

Qué se mide: para cada píxel, la media y la varianza de su nivel de gris ENTRE las fotos (varianza temporal, ddof=1); el nivel
del campo es el promedio espacial de la imagen media y la varianza del campo el promedio espacial (sin polvo) de las varianzas.
Como es temporal, el viñeteo y las manchas del campo no cuentan como ruido (en el campo blanco la imagen media varía mucho de
un píxel a otro, pero cada píxel casi no cambia entre fotos).

Usos (ver contraste_grilla.py): el nivel del campo negro es el piso real de la cámara (I_min del sensor) y la varianza temporal del campo
blanco es el ruido que se resta de la varianza de la imagen. Se usa la del blanco porque en el rango de niveles de la imagen
casi no depende del nivel y el negro está pegado al piso (la suma sigma_blanco^2 + sigma_negro^2 sirve para el ruido de la
DIFERENCIA de dos píxeles, no para restarla de la varianza de una imagen).

Imagen pura: sin cámara ni impresora. Fotos 2D de niveles de gris.
"""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from grilla_imagen import mascara_de_polvo
from resolucion_contraste import canal_de_trabajo


@dataclass(frozen=True)
class EstadisticosDeCampo:
    """Media y varianza temporal por píxel de una carpeta de fotos del mismo campo."""
    n_fotos: int
    imagen_media: np.ndarray
    varianza_temporal: np.ndarray

    @property
    def nivel_medio(self):
        return float(self.imagen_media.mean())

    @property
    def varianza_media(self):
        """Promedio espacial de la varianza temporal, sin los píxeles de polvo."""
        return float(self.varianza_temporal[~mascara_de_polvo(self.imagen_media)].mean())


@dataclass(frozen=True)
class RuidoDeCampos:
    """Lo que se usa de los campos: nivel y varianza temporal del campo negro y del blanco."""
    negro: EstadisticosDeCampo
    blanco: EstadisticosDeCampo

    @property
    def nivel_negro(self):
        return self.negro.nivel_medio

    @property
    def varianza_ruido(self):
        return self.blanco.varianza_media


def estadisticos_de_carpeta(carpeta, canal="gris", patron="*.jpg"):
    """Media y varianza temporal por píxel de todas las fotos de una carpeta (Welford: no guarda la pila). Devuelve EstadisticosDeCampo."""
    rutas = sorted(Path(carpeta).glob(patron))
    if len(rutas) < 2:
        raise FileNotFoundError(f"hacen falta al menos 2 fotos {patron} en {carpeta} (hay {len(rutas)})")
    media = suma_de_cuadrados = None
    for n, ruta in enumerate(rutas, start=1):
        imagen = cv2.imread(str(ruta), cv2.IMREAD_COLOR)
        if imagen is None:
            raise FileNotFoundError(f"no se pudo leer la imagen: {ruta}")
        gris = canal_de_trabajo(imagen, canal)
        if media is None:
            media, suma_de_cuadrados = np.zeros_like(gris), np.zeros_like(gris)
        elif gris.shape != media.shape:
            raise ValueError(f"{ruta.name} tiene otro tamaño que las anteriores: {gris.shape} contra {media.shape}")
        desvio = gris - media
        media += desvio / n
        suma_de_cuadrados += desvio * (gris - media)
    return EstadisticosDeCampo(len(rutas), media, suma_de_cuadrados / (len(rutas) - 1))


def medir_ruido_de_campos(carpeta_blanco, carpeta_negro, canal="gris", patron="*.jpg"):
    """Estadísticos temporales de las fotos del campo en blanco y del campo en negro. Devuelve un RuidoDeCampos."""
    return RuidoDeCampos(negro=estadisticos_de_carpeta(carpeta_negro, canal, patron), blanco=estadisticos_de_carpeta(carpeta_blanco, canal, patron))


# %%
