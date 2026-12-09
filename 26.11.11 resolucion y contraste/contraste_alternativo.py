# %%

"""
Contraste de un glóbulo con métricas que NO salen del ajuste de la ERF (para contrastar lo que dan Michelson y Weber
del borde en resolucion_contraste.py).

Se mide en un disco (ROI) centrado en el glóbulo, de radio factor_roi * radio (1.5 por defecto): el glóbulo y una
franja de fondo. El fondo se estima con un plano ajustado a un anillo exterior (de anillo_interno a anillo_externo
radios) y los otros glóbulos de la foto se enmascaran. Métricas (todas adimensionales):

  rms_clasico        desvío / media de los niveles de gris del ROI. Es el contraste RMS de Peli (1990, Eq. 4): sensible al
                     gradiente de iluminación y a cuánto del ROI es glóbulo.
  rms_plano          lo mismo después de dividir por el plano de fondo (corrige el gradiente de iluminación).
  michelson_pct      (p98 - p2) / (p98 + p2) del ROI ya dividido por el fondo: un Michelson sin máximos y mínimos crudos
                     (un píxel sucio o una pizca de ruido no lo mueven).
  michelson_crudo    (max - min) / (max + min) del ROI sin corregir: solo para mostrar lo sensible que es.
  ruido_fondo        desvío de (fondo / plano - 1) en el anillo: lo que mide el RMS aunque no haya glóbulo (ruido de la
                     cámara, suciedad, textura).
  rms_neto           sqrt(rms_plano^2 - ruido_fondo^2): el RMS descontando ese piso (en cuadratura, ruido independiente).

Hay dos formas de elegir los píxeles (medir_contraste_alternativo y medir_contraste_sectores). La primera (disco con
anillo de fondo y vecinos marcados enmascarados) FALLA cuando hay glóbulos vecinos que no se marcaron en ImageJ, como en
las fotos de glóbulos de este proyecto (campos densos): los vecinos entran al ROI y al anillo y suben el RMS. La segunda
usa solo los sectores angulares cuyos rayos el ajuste de borde (perfiles_de_borde.medir_rayos) dio por válidos, es decir
con el exterior plano (sin vecinos ni suciedad), y el RMS y los percentiles se miden sobre el disco de factor_roi radios
restringido a esos sectores. Es la que se usa para comparar sistemas.

Las métricas dependen del canal, de la exposición/ganancia/gamma/JPEG y del tamaño del ROI relativo al glóbulo
(por eso el ROI va en fracciones del radio de CADA glóbulo y el mismo en los dos sistemas): comparar solo glóbulos
que son el mismo en las dos fotos.

Sin cámara ni impresora ni módulos del proyecto (categoría "imagen pura" de REGLAS_CODIGO.txt).
"""

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class ConfigContraste:
    """Geometría del ROI y del anillo de fondo, en fracciones del radio del glóbulo."""
    factor_roi: float = 1.5            # el ROI es un disco de este radio (en radios del glóbulo)
    anillo_interno: float = 1.7        # el fondo se ajusta entre estos dos radios (lejos de la cola del borde)
    anillo_externo: float = 2.5
    holgura_vecinos: float = 1.15      # los otros glóbulos se enmascaran con su radio * esto
    percentil_bajo: float = 2.0
    percentil_alto: float = 98.0
    min_pixeles_fondo: int = 300       # con menos píxeles de fondo el plano no es confiable
    fraccion_minima_roi: float = 0.7   # fracción mínima del ROI que debe quedar (sin vecinos ni salirse de la foto)
    k_mad_fondo: float = 3.5           # rechazo de atípicos (suciedad) al ajustar el plano
    iteraciones_plano: int = 4


@dataclass
class ContrasteAlternativo:
    """Métricas de contraste de un glóbulo en un canal (ver el encabezado del módulo)."""
    rms_clasico: float = np.nan
    rms_plano: float = np.nan
    michelson_pct: float = np.nan
    michelson_crudo: float = np.nan
    ruido_fondo: float = np.nan
    rms_neto: float = np.nan
    n_pixeles_roi: int = 0
    n_pixeles_fondo: int = 0
    fraccion_roi_usada: float = np.nan
    advertencias: list = field(default_factory=list)


def _ajustar_plano(x, y, valores, k_mad, iteraciones):
    """Plano a + b x + c y por mínimos cuadrados con rechazo iterativo de atípicos. Devuelve (coeficientes, máscara de inliers)."""
    diseno = np.c_[np.ones_like(x), x, y]
    ok = np.ones(valores.size, dtype=bool)
    coef = np.linalg.lstsq(diseno, valores, rcond=None)[0]
    for _ in range(iteraciones):
        residuo = valores - diseno @ coef
        mad = 1.4826 * np.median(np.abs(residuo[ok] - np.median(residuo[ok])))
        if mad == 0:
            break
        nuevo_ok = np.abs(residuo) < k_mad * mad
        if nuevo_ok.sum() < 3 or np.array_equal(nuevo_ok, ok):
            break
        ok = nuevo_ok
        coef = np.linalg.lstsq(diseno[ok], valores[ok], rcond=None)[0]
    return coef, ok


def medir_contraste_alternativo(imagen, centro_fila_px, centro_col_px, radio_px, otros_circulos=(), config=ConfigContraste()):
    """Mide el contraste de un glóbulo en una imagen 2D de un solo canal (ver resolucion_contraste.canal_de_trabajo).

    otros_circulos: iterable de (fila, columna, radio) en píxeles de los demás glóbulos de la foto (se enmascaran).
    Devuelve un ContrasteAlternativo; si no hay píxeles suficientes las métricas quedan en nan y se avisa en `advertencias`.
    """
    imagen = np.asarray(imagen, dtype=float)
    resultado = ContrasteAlternativo()
    alto, ancho = imagen.shape
    radio_maximo = config.anillo_externo * radio_px
    f0, f1 = max(0, int(np.floor(centro_fila_px - radio_maximo))), min(alto, int(np.ceil(centro_fila_px + radio_maximo)) + 1)
    c0, c1 = max(0, int(np.floor(centro_col_px - radio_maximo))), min(ancho, int(np.ceil(centro_col_px + radio_maximo)) + 1)
    filas, cols = np.mgrid[f0:f1, c0:c1]
    distancia = np.hypot(filas - centro_fila_px, cols - centro_col_px)
    libre = np.ones(distancia.shape, dtype=bool)                       # sin vecinos
    for fila_o, col_o, radio_o in otros_circulos:
        libre &= np.hypot(filas - fila_o, cols - col_o) > config.holgura_vecinos * radio_o

    en_roi = distancia <= config.factor_roi * radio_px
    en_anillo = (distancia >= config.anillo_interno * radio_px) & (distancia <= config.anillo_externo * radio_px) & libre
    roi = en_roi & libre
    area_roi_teorica = np.pi * (config.factor_roi * radio_px) ** 2
    resultado.n_pixeles_roi = int(roi.sum())
    resultado.n_pixeles_fondo = int(en_anillo.sum())
    resultado.fraccion_roi_usada = resultado.n_pixeles_roi / area_roi_teorica
    if resultado.fraccion_roi_usada < config.fraccion_minima_roi:
        resultado.advertencias.append(
            f"solo queda {100 * resultado.fraccion_roi_usada:.0f} % del ROI (vecinos o borde de la foto): no se calcularon métricas.")
        return resultado
    if resultado.n_pixeles_fondo < config.min_pixeles_fondo:
        resultado.advertencias.append(
            f"solo {resultado.n_pixeles_fondo} píxeles de fondo (mínimo {config.min_pixeles_fondo}): no se calcularon métricas.")
        return resultado

    # coordenadas en radios del glóbulo, para que el ajuste del plano esté bien condicionado
    x = (cols - centro_col_px) / radio_px
    y = (filas - centro_fila_px) / radio_px
    sub = imagen[f0:f1, c0:c1]
    coef, inliers = _ajustar_plano(x[en_anillo], y[en_anillo], sub[en_anillo], config.k_mad_fondo, config.iteraciones_plano)
    plano = coef[0] + coef[1] * x + coef[2] * y
    if coef[0] <= 0:
        resultado.advertencias.append("el fondo ajustado no es positivo: no se calcularon métricas.")
        return resultado

    valores = sub[roi]
    relativo = valores / plano[roi]
    resultado.rms_clasico = float(np.std(valores) / np.mean(valores))
    resultado.rms_plano = float(np.std(relativo) / np.mean(relativo))
    q_bajo, q_alto = np.percentile(relativo, [config.percentil_bajo, config.percentil_alto])
    resultado.michelson_pct = float((q_alto - q_bajo) / (q_alto + q_bajo))
    resultado.michelson_crudo = float((valores.max() - valores.min()) / (valores.max() + valores.min()))
    relativo_fondo = (sub[en_anillo] / plano[en_anillo] - 1.0)[inliers]
    resultado.ruido_fondo = float(np.std(relativo_fondo))
    resultado.rms_neto = float(np.sqrt(max(resultado.rms_plano ** 2 - resultado.ruido_fondo ** 2, 0.0)))
    return resultado


@dataclass
class ContrasteSectores:
    """Métricas de contraste en los sectores angulares válidos de un glóbulo (ver medir_contraste_sectores)."""
    rms: float = np.nan                 # desvío / media de los niveles del ROI
    michelson_pct: float = np.nan       # (p98 - p2) / (p98 + p2) del ROI
    michelson_crudo: float = np.nan     # (max - min) / (max + min) del ROI
    n_pixeles_roi: int = 0
    n_sectores_validos: int = 0
    n_sectores: int = 0
    advertencias: list = field(default_factory=list)


def medir_contraste_sectores(imagen, centro_fila_px, centro_col_px, radio_px, angulos_validos_rad, n_rayos, factor_roi=1.5,
                             percentil_bajo=2.0, percentil_alto=98.0, min_sectores=8):
    """RMS y Michelson por percentiles en el disco de factor_roi radios, restringido a los sectores de los rayos válidos.

    Cada rayo cubre el sector de ancho 2 pi / n_rayos centrado en su ángulo (el ángulo es el de medir_rayos: fila = sin,
    columna = cos). No usa un plano de fondo: con un ROI de 1.5 radios la iluminación casi no cambia, y un plano ajustado
    en un anillo con vecinos sería peor que no usarlo. Devuelve un ContrasteSectores."""
    imagen = np.asarray(imagen, dtype=float)
    resultado = ContrasteSectores(n_sectores_validos=len(angulos_validos_rad), n_sectores=int(n_rayos))
    if len(angulos_validos_rad) < min_sectores:
        resultado.advertencias.append(f"solo {len(angulos_validos_rad)} sectores válidos de {n_rayos} (mínimo {min_sectores}): no se calcularon métricas.")
        return resultado
    alto, ancho = imagen.shape
    radio_roi = factor_roi * radio_px
    f0, f1 = max(0, int(np.floor(centro_fila_px - radio_roi))), min(alto, int(np.ceil(centro_fila_px + radio_roi)) + 1)
    c0, c1 = max(0, int(np.floor(centro_col_px - radio_roi))), min(ancho, int(np.ceil(centro_col_px + radio_roi)) + 1)
    filas, cols = np.mgrid[f0:f1, c0:c1]
    dy, dx = filas - centro_fila_px, cols - centro_col_px
    angulo = np.arctan2(dy, dx)
    # sector del píxel: el rayo más cercano en ángulo (diferencia envuelta a [-pi, pi])
    angulos = np.asarray(angulos_validos_rad, dtype=float)
    diferencia = np.abs((angulo[..., None] - angulos + np.pi) % (2.0 * np.pi) - np.pi)
    en_sector = diferencia.min(axis=-1) <= np.pi / n_rayos
    roi = en_sector & (np.hypot(dy, dx) <= radio_roi)
    resultado.n_pixeles_roi = int(roi.sum())
    if resultado.n_pixeles_roi < 200:
        resultado.advertencias.append(f"solo {resultado.n_pixeles_roi} píxeles en el ROI: no se calcularon métricas.")
        return resultado
    valores = imagen[f0:f1, c0:c1][roi]
    resultado.rms = float(np.std(valores) / np.mean(valores))
    q_bajo, q_alto = np.percentile(valores, [percentil_bajo, percentil_alto])
    resultado.michelson_pct = float((q_alto - q_bajo) / (q_alto + q_bajo))
    resultado.michelson_crudo = float((valores.max() - valores.min()) / (valores.max() + valores.min()))
    return resultado


# %%
