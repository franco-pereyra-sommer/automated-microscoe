# %%

"""
Contraste con el ruido de la cámara: rango dinámico, contraste mínimo detectable y razón contraste a ruido (CNR) de un glóbulo.
Carpeta: 26.11.11 resolucion y contraste          Inicio: 2026-12-09
Objetivo: darle números al "contraste = rango dinámico / ruido de la cámara" del profesor, con las fotos de campo en
    blanco y en negro (ruido_de_camara.py) y los niveles de los glóbulos que ya da el ajuste de la ERF.
Enfoque (qué se propone para resolverlo), tres definiciones, todas en niveles de gris del ARCHIVO (cámara sin linealizar):
    1. Rango dinámico: DR = (mu_blanco - mu_negro) / sigma_negro. Es la definición del EMVA 1288 (DR = señal de saturación /
       umbral de sensibilidad absoluta), con la señal de blanco en lugar de la de saturación, porque el blanco de estas
       fotos no satura. Se informa en cociente, dB (20 log10) y bits (log2). Si el negro no tiene ruido resuelto (varianza
       medida < 0.24 DN^2 en el EMVA) sigma_negro se reemplaza por el piso de cuantización raiz(1/12) y el DR queda como COTA
       INFERIOR. Como el negro de estas fotos está recortado y comprimido por el JPEG, se informa además el rango sobre el
       ruido AL NIVEL DEL BLANCO (dr_en_blanco), que es el ruido que compite con una diferencia de niveles en una foto
       de glóbulos.
    2. Contraste mínimo detectable: C_min = k / DR con k entre 4 y 5 (criterio de Rose: un objeto se detecta con
       seguridad si su diferencia de señal supera k veces el ruido). Es una fracción del rango de señal. Es mi combinación de
       las dos cosas, no una definición de un paper; el modelo de Rose vale en un rango estrecho (Burgess 1999).
    3. CNR del glóbulo: CNR = |I_ext - I_int| / sigma_de_referencia = 2 |B| / sigma, con los niveles de las dos mesetas del
       ajuste de la ERF (exterior A + B, interior A - B) rayo por rayo, y sigma tomado del modelo de ruido contra nivel
       (ruido_de_camara.ModeloRuido). sigma_de_referencia: "fondo" (ruido al nivel exterior; es el que usa la literatura
       de imágenes médicas: la señal contra la fluctuación del fondo), "promedio" (media cuadrática del ruido exterior y
       del interior) o "diferencia" (ruido de la resta de dos píxeles independientes: raiz(sigma_ext^2 + sigma_int^2)).
       Relación con la definición 1: CNR = [(I_ext - I_int) / (mu_blanco - mu_negro)] * DR si el ruido fuera el mismo en
       todos los niveles.
    No se calcula la detectabilidad del glóbulo entero (CNR * raiz(N píxeles)): vale solo para ruido no correlacionado y acá la
    correlación entre píxeles vecinos es alta (ver correlacion_horizontal en EstadisticosDePila).
Módulos base que usa: ninguno. Todo es imagen pura (usa ruido_de_camara.py y resolucion_contraste.ResultadoGlobulo).
Propuestas para la base (si hay): ninguna por ahora (Franco, 2026-11-11: no agregar nada a la base todavía).
Estado: EN PRUEBA        Resultado: probado con datos sintéticos (test_contraste_con_ruido.py); corrido sobre las fotos del
    2026-11-25 (ver BITACORA).

Cuidados de lo que se mide:
  - Los niveles del glóbulo salen de la ERF por rayo: el interior es la meseta asintótica del modelo (extrapolada si el borde
    es ancho respecto del radio). contraste_con_ruido() calcula también el CNR con la mediana de los píxeles del interior.
  - El ruido que se usa es el de las fotos de campo en blanco: vale para la foto de glóbulos solo si se tomó con los mismos
    ajustes de cámara y de luz. cociente_exterior_blanco (nivel exterior del glóbulo / nivel del blanco en el mismo lugar) lo
    chequea: 1 si es lo mismo.
"""

from dataclasses import dataclass, field

import numpy as np

from ruido_de_camara import VARIANZA_CUANTIZACION, VARIANZA_NEGRO_RESUELTA


K_ROSE = (4.0, 5.0)                                  # criterio de Rose: entre 4 y 5 veces el ruido
REFERENCIAS_DE_RUIDO = ("fondo", "promedio", "diferencia")
FACTOR_ROI_NIVEL_LOCAL = 1.5                         # radio (en radios del glóbulo) donde se promedia el campo blanco


# ============================================================
# RANGO DINÁMICO Y CONTRASTE MÍNIMO DETECTABLE
# ============================================================

@dataclass(frozen=True)
class RangoDinamico:
    """Rango dinámico y contraste mínimo detectable de un canal, en niveles de gris del archivo (ver el encabezado del módulo)."""
    nivel_blanco: float
    nivel_negro: float
    rango_senal: float                  # nivel_blanco - nivel_negro
    sigma_negro_medido: float
    sigma_negro_usado: float            # el medido, o el piso de cuantización si el medido es menor
    negro_resuelto: bool                # varianza del negro >= VARIANZA_NEGRO_RESUELTA (EMVA 1288)
    dr: float                           # rango_senal / sigma_negro_usado; COTA INFERIOR si negro_resuelto es False
    dr_db: float
    dr_bits: float
    dr_con_sigma_medido: float          # sin el piso: solo para ver cuánto cambia (no usar si el negro no está resuelto)
    sigma_blanco: float
    dr_en_blanco: float                 # rango_senal / sigma_blanco: el ruido que compite con una diferencia de niveles en una foto
    dr_en_blanco_db: float
    k_rose: tuple
    c_min_dr: tuple                     # k / dr, fracción del rango de señal, un valor por cada k
    c_min_dr_en_blanco: tuple           # k / dr_en_blanco
    c_min_niveles_en_blanco: tuple      # k * sigma_blanco: diferencia mínima en niveles de gris al nivel del blanco


def rango_dinamico(estadisticos_blanco, estadisticos_negro, k_rose=K_ROSE, piso_varianza_negro=VARIANZA_CUANTIZACION):
    """Rango dinámico y contraste mínimo detectable de un canal a partir de las pilas de campo blanco y campo negro.

    El nivel de cada campo es la media espacial de su media temporal (en el blanco el viñeteo cambia el nivel entre el centro
    y los bordes, por eso conviene mirar también nivel_local). El ruido de cada uno sale del método de pares (EMVA 1288).
    """
    nivel_blanco, nivel_negro = estadisticos_blanco.nivel_medio, estadisticos_negro.nivel_medio
    rango = nivel_blanco - nivel_negro
    if rango <= 0.0:
        raise ValueError(f"el blanco ({nivel_blanco:.2f}) tiene que ser más claro que el negro ({nivel_negro:.2f}).")
    sigma_negro = estadisticos_negro.sigma_por_pares
    sigma_negro_usado = float(np.sqrt(max(estadisticos_negro.varianza_por_pares, piso_varianza_negro)))
    sigma_blanco = estadisticos_blanco.sigma_por_pares
    dr = rango / sigma_negro_usado
    dr_en_blanco = rango / sigma_blanco
    return RangoDinamico(
        nivel_blanco=nivel_blanco, nivel_negro=nivel_negro, rango_senal=rango,
        sigma_negro_medido=sigma_negro, sigma_negro_usado=sigma_negro_usado,
        negro_resuelto=bool(estadisticos_negro.varianza_por_pares >= VARIANZA_NEGRO_RESUELTA),
        dr=dr, dr_db=20.0 * np.log10(dr), dr_bits=float(np.log2(dr)),
        dr_con_sigma_medido=rango / sigma_negro if sigma_negro > 0.0 else float("inf"),
        sigma_blanco=sigma_blanco, dr_en_blanco=dr_en_blanco, dr_en_blanco_db=20.0 * np.log10(dr_en_blanco),
        k_rose=tuple(k_rose), c_min_dr=tuple(k / dr for k in k_rose), c_min_dr_en_blanco=tuple(k / dr_en_blanco for k in k_rose),
        c_min_niveles_en_blanco=tuple(k * sigma_blanco for k in k_rose))


# ============================================================
# CNR DE UN GLÓBULO
# ============================================================

@dataclass
class ContrasteGlobulo:
    """CNR de un glóbulo en un canal (ver el encabezado del módulo). Niveles en gris del archivo."""
    n_rayos_validos: int = 0
    nivel_exterior: float = np.nan                  # mediana de A + B entre los rayos válidos
    nivel_interior: float = np.nan                  # mediana de A - B (meseta del ajuste)
    diferencia: float = np.nan                      # mediana de 2 |B|
    sigma_exterior: float = np.nan                  # ruido del modelo al nivel exterior
    sigma_interior: float = np.nan                  # ruido del modelo al nivel interior
    sigma_de_referencia: float = np.nan             # el que divide, según la referencia elegida
    cnr: float = np.nan                             # mediana entre rayos de 2 |B| / sigma
    cnr_std: float = np.nan                         # dispersión entre rayos (no es el error de la mediana: los rayos no son independientes)
    cnr_modelo_alternativo: float = np.nan          # lo mismo con el modelo alternativo (por ejemplo, el de dos puntos)
    cnr_interior_de_pixeles: float = np.nan         # (exterior - mediana de los píxeles del interior) / sigma, sin pasar por el ajuste del interior
    # residuo del ajuste de la ERF (ruido + error del modelo). Chequeo de consistencia con sigma_exterior: el muestreo bilineal del
    # rayo suaviza el ruido, así que con ruido blanco da ~0.6 sigma y con ruido correlacionado entre vecinos se acerca a 1;
    # un valor MUY por encima de sigma_exterior indica textura, vecinos sin marcar o un borde que la ERF no describe.
    rms_residuo_mediano: float = np.nan
    exterior_en_rango: bool = True                  # el nivel exterior cae dentro de los niveles donde se midió el ruido
    interior_en_rango: bool = True
    advertencias: list = field(default_factory=list)


def niveles_de_los_rayos(resultado):
    """(exterior, interior, diferencia, residuo) de cada rayo válido de un ResultadoGlobulo, como arrays: A + B, A - B, 2 |B| y el residuo RMS."""
    validos = [rayo for rayo in resultado.rayos if rayo.valido and rayo.ajuste is not None]
    A = np.array([rayo.ajuste.nivel_medio for rayo in validos], dtype=float)
    B = np.array([rayo.ajuste.amplitud for rayo in validos], dtype=float)
    residuo = np.array([rayo.ajuste.rms_residuo for rayo in validos], dtype=float)
    return A + B, A - B, 2.0 * np.abs(B), residuo


def sigma_de_referencia(sigma_exterior, sigma_interior, referencia="fondo"):
    """El ruido que divide la diferencia de niveles: "fondo", "promedio" o "diferencia" (ver el encabezado del módulo)."""
    sigma_exterior, sigma_interior = np.asarray(sigma_exterior, dtype=float), np.asarray(sigma_interior, dtype=float)
    if referencia == "fondo":
        return sigma_exterior
    if referencia == "promedio":
        return np.sqrt(0.5 * (sigma_exterior ** 2 + sigma_interior ** 2))
    if referencia == "diferencia":
        return np.sqrt(sigma_exterior ** 2 + sigma_interior ** 2)
    raise ValueError(f"referencia de ruido {referencia!r} no válida; las opciones son {REFERENCIAS_DE_RUIDO}.")


def _cnr_por_rayo(exterior, interior, diferencia, modelo, referencia):
    return diferencia / sigma_de_referencia(modelo.sigma(exterior), modelo.sigma(interior), referencia)


def contraste_con_ruido(resultado, modelo, modelo_alternativo=None, referencia="fondo", min_rayos_validos=8):
    """CNR de un glóbulo ya medido con resolucion_contraste.medir_globulo (ResultadoGlobulo) y un ModeloRuido.

    Cada rayo válido aporta su 2|B| dividido por el ruido que el modelo da a sus niveles exterior (A + B) e interior (A - B); el
    CNR del glóbulo es la mediana y cnr_std la dispersión entre rayos. Con menos de min_rayos_validos rayos todo queda en nan.
    """
    salida = ContrasteGlobulo()
    exterior, interior, diferencia, residuo = niveles_de_los_rayos(resultado)
    salida.n_rayos_validos = int(exterior.size)
    if exterior.size < min_rayos_validos:
        salida.advertencias.append(f"solo {exterior.size} rayos válidos (mínimo {min_rayos_validos}): no se calculó el CNR.")
        return salida
    por_rayo = _cnr_por_rayo(exterior, interior, diferencia, modelo, referencia)
    salida.nivel_exterior, salida.nivel_interior = float(np.median(exterior)), float(np.median(interior))
    salida.diferencia = float(np.median(diferencia))
    salida.sigma_exterior = float(modelo.sigma(salida.nivel_exterior))
    salida.sigma_interior = float(modelo.sigma(salida.nivel_interior))
    salida.sigma_de_referencia = float(sigma_de_referencia(salida.sigma_exterior, salida.sigma_interior, referencia))
    salida.cnr, salida.cnr_std = float(np.median(por_rayo)), float(np.std(por_rayo, ddof=1))
    if modelo_alternativo is not None:
        salida.cnr_modelo_alternativo = float(np.median(_cnr_por_rayo(exterior, interior, diferencia, modelo_alternativo, referencia)))
    salida.rms_residuo_mediano = float(np.median(residuo))
    # sin el ajuste del interior: la meseta exterior del ajuste contra la mediana de los píxeles del interior (r < 0.6 radio)
    nivel_interior_pixeles = resultado.nivel_interior
    sigma_ext_px = float(modelo.sigma(resultado.nivel_fondo))
    sigma_int_px = float(modelo.sigma(nivel_interior_pixeles))
    salida.cnr_interior_de_pixeles = float(abs(resultado.nivel_fondo - nivel_interior_pixeles) / sigma_de_referencia(sigma_ext_px, sigma_int_px, referencia))
    salida.exterior_en_rango = bool(modelo.dentro_del_rango(salida.nivel_exterior))
    salida.interior_en_rango = bool(modelo.dentro_del_rango(salida.nivel_interior))
    for nombre, nivel, en_rango in (("exterior", salida.nivel_exterior, salida.exterior_en_rango), ("interior", salida.nivel_interior, salida.interior_en_rango)):
        if not en_rango:
            salida.advertencias.append(f"el nivel {nombre} ({nivel:.0f}) cae fuera de los niveles donde se midió el ruido "
                                       f"({modelo.niveles[0]:.0f} a {modelo.niveles[-1]:.0f}): el modelo '{modelo.nombre}' "
                                       f"{'extrapola' if modelo.extrapola else 'usa el ruido del extremo'}.")
    return salida


def nivel_local(mapa, centro_fila_px, centro_col_px, radio_px, factor=FACTOR_ROI_NIVEL_LOCAL):
    """Media de un mapa 2D (por ejemplo la media temporal del campo blanco) en el disco de factor * radio_px alrededor del centro."""
    alto, ancho = mapa.shape
    r = factor * radio_px
    f0, f1 = max(0, int(np.floor(centro_fila_px - r))), min(alto, int(np.ceil(centro_fila_px + r)) + 1)
    c0, c1 = max(0, int(np.floor(centro_col_px - r))), min(ancho, int(np.ceil(centro_col_px + r)) + 1)
    filas, columnas = np.ogrid[f0:f1, c0:c1]
    dentro = np.hypot(filas - centro_fila_px, columnas - centro_col_px) <= r
    if not dentro.any():
        raise ValueError("el disco no toca la imagen.")
    return float(np.mean(mapa[f0:f1, c0:c1][dentro], dtype=np.float64))


# %%
