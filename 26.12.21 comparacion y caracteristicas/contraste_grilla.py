# %%

"""
Tres contrastes de la foto de la grilla (o de regiones ROI de ella). Cada uno se calcula sin los píxeles de polvo del sensor.

  C_DR = (I_max - I_min) / (I_max_sensor - I_min_sensor): contraste normalizado al rango dinámico del sensor. I_max e I_min son
      el máximo y el mínimo de la imagen (o de la ROI). Se da con el rango nominal de 8 bits (0 a 255; 256 no existe) y con el
      efectivo: el mínimo del sensor es el nivel medio del campo negro (ruido_de_campos.RuidoDeCampos.nivel_negro) y el máximo es la saturación, 255.
  CNR = |mu_objeto - mu_fondo| / sqrt(sigma_objeto^2 + sigma_fondo^2): objeto = píxeles de las líneas, fondo = los del vidrio entre
      líneas (grilla_imagen.mascara_de_lineas), cada clase achicada MARGEN_CLASES_PX para no contar los píxeles del borde. Las
      sigma son desvíos espaciales dentro de cada clase: incluyen el degradé de iluminación y el perfil gaussiano de las líneas, no
      solo ruido (con ROIs más chicas el degradé pesa menos).
  C_RMS,corr = sqrt(max(0, sigma_imagen^2 - sigma_ruido^2)) / mu_imagen: sigma_imagen y mu_imagen son el desvío estándar y la media
      de todos los píxeles; sigma_ruido^2 es la varianza temporal de la cámara (ruido_de_campos.py). También se da el C_RMS sin corregir.

Con más de una ROI, resumen_de_contrastes() da la media entre las ROIs con líneas y su desvío (ddof=1) como incertidumbre.

Imagen pura: sin cámara ni impresora. Imágenes 2D de niveles de gris.
"""

from dataclasses import asdict, dataclass

import cv2
import numpy as np

from grilla_imagen import (
    FRACCION_MIN_LINEA,
    PERCENTIL_EXTREMOS_PCT,
    extremos_de_intensidad,
    rois_con_linea,
    rois_rectangulares,
)


NIVEL_MAXIMO_SENSOR = 255.0       # saturación de 8 bits
NIVEL_MINIMO_NOMINAL = 0.0        # piso nominal de 8 bits
MARGEN_CLASES_PX = 4              # cuánto se achica cada clase (objeto, fondo) para quedar lejos del borde entre ellas
MAGNITUDES = ("c_dr_nominal", "c_dr_efectivo", "cnr", "c_rms", "c_rms_corregido")


@dataclass(frozen=True)
class ContrastesDeRoi:
    """Los contrastes de una ROI y los números con los que se calcularon."""
    nombre: str
    n_pixeles: int
    i_max: float
    i_min: float
    media_imagen: float
    desvio_imagen: float
    n_objeto: int
    media_objeto: float
    desvio_objeto: float
    n_fondo: int
    media_fondo: float
    desvio_fondo: float
    c_dr_nominal: float
    c_dr_efectivo: float
    cnr: float
    c_rms: float
    c_rms_corregido: float


def contrastes_de_roi(nombre, gris, roi, polvo, mascara_lineas, nivel_negro, varianza_ruido, percentil_pct=PERCENTIL_EXTREMOS_PCT,
                      margen_clases_px=MARGEN_CLASES_PX, nivel_maximo_sensor=NIVEL_MAXIMO_SENSOR, nivel_minimo_nominal=NIVEL_MINIMO_NOMINAL):
    """Los tres contrastes de la región roi = (slice de filas, slice de columnas) de la foto gris. Devuelve un ContrastesDeRoi.

    nivel_negro: I_min efectivo del sensor (campo negro). varianza_ruido: sigma_ruido^2 en niveles de gris al cuadrado."""
    region = gris[roi]
    validos = ~polvo[roi]
    valores = region[validos]
    i_min, i_max = extremos_de_intensidad(valores, percentil_pct)
    lineas = mascara_lineas[roi]
    nucleo = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * margen_clases_px + 1, 2 * margen_clases_px + 1))
    objeto = cv2.erode((lineas & validos).astype(np.uint8), nucleo) > 0
    fondo = cv2.erode((~lineas & validos).astype(np.uint8), nucleo) > 0
    if objeto.sum() > 1 and fondo.sum() > 1:
        media_o, desvio_o = float(region[objeto].mean()), float(region[objeto].std(ddof=1))
        media_f, desvio_f = float(region[fondo].mean()), float(region[fondo].std(ddof=1))
        cnr = abs(media_o - media_f) / float(np.sqrt(desvio_o ** 2 + desvio_f ** 2))
    else:
        media_o = desvio_o = media_f = desvio_f = cnr = float("nan")
    media, varianza = float(valores.mean()), float(valores.var())
    return ContrastesDeRoi(
        nombre=nombre, n_pixeles=int(valores.size), i_max=i_max, i_min=i_min, media_imagen=media, desvio_imagen=float(np.sqrt(varianza)),
        n_objeto=int(objeto.sum()), media_objeto=media_o, desvio_objeto=desvio_o, n_fondo=int(fondo.sum()), media_fondo=media_f, desvio_fondo=desvio_f,
        c_dr_nominal=(i_max - i_min) / (nivel_maximo_sensor - nivel_minimo_nominal),
        c_dr_efectivo=(i_max - i_min) / (nivel_maximo_sensor - nivel_negro),
        cnr=cnr, c_rms=float(np.sqrt(varianza)) / media, c_rms_corregido=float(np.sqrt(max(0.0, varianza - varianza_ruido))) / media)


def medir_contrastes(gris, n_rois, polvo, mascara_lineas, nivel_negro, varianza_ruido, percentil_pct=PERCENTIL_EXTREMOS_PCT,
                     fraccion_min_linea=FRACCION_MIN_LINEA, margen_clases_px=MARGEN_CLASES_PX):
    """Los contrastes de cada una de las n_rois regiones (1, 4, 9, ...) que contienen líneas. Devuelve (lista de ContrastesDeRoi, nombres descartados)."""
    rois = rois_rectangulares(gris.shape, n_rois)
    validas, _ = rois_con_linea(rois, mascara_lineas, fraccion_min_linea)
    medidos = [contrastes_de_roi(nombre, gris, rois[nombre], polvo, mascara_lineas, nivel_negro, varianza_ruido, percentil_pct, margen_clases_px)
               for nombre in validas]
    return medidos, [nombre for nombre in rois if nombre not in validas]


def resumen_de_contrastes(medidos):
    """Media, desvío (ddof=1; NaN con una sola ROI) y cantidad de ROIs de cada contraste. Devuelve {magnitud: (media, desvio, n)}."""
    resumen = {}
    for magnitud in MAGNITUDES:
        valores = np.array([asdict(m)[magnitud] for m in medidos], dtype=float)
        valores = valores[np.isfinite(valores)]
        resumen[magnitud] = (float(valores.mean()) if valores.size else float("nan"),
                             float(valores.std(ddof=1)) if valores.size > 1 else float("nan"), int(valores.size))
    return resumen


# %%
