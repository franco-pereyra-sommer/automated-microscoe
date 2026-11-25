# %%

"""
Comparación de dos sistemas ópticos sobre los MISMOS glóbulos (ver campo_comun.py para saber cuál es cuál).

Entra con las filas de resumen que da correr_resolucion_construido.procesar_imagen() para cada sistema (una
por glóbulo y canal, con sigma, FWHM, MTF y contraste en píxeles y, si hay escala, en micrómetros) y el
emparejamiento de glóbulos. Devuelve una fila por par de glóbulos y canal, y un resumen por canal.

El cociente comparado/referencia se calcula glóbulo por glóbulo: así cada glóbulo es su propia referencia y
las diferencias entre glóbulos (tamaño, posición en el campo) se cancelan en buena parte. El error del
cociente medio es la dispersión entre glóbulos dividida por raíz de n; a eso se suman en cuadratura los errores
relativos de las dos escalas (um/px), que afectan igual a todos los glóbulos.

La resolución que se compara es sigma del borde del glóbulo (cota superior de la del sistema, ver
resolucion_contraste.py): sirve para decir "A ve el borde X veces más ancho que B", no como valor absoluto.
Sin cámara ni impresora ni módulos del proyecto (categoría "imagen pura" de REGLAS_CODIGO.txt).
"""

import numpy as np


COLUMNAS_PARES = [
    "canal", "globulo_referencia", "globulo_comparado",
    "sigma_um_referencia", "error_sigma_um_referencia", "sigma_um_comparado", "error_sigma_um_comparado",
    "razon_sigma", "error_razon_sigma",
    "mtf50_ciclos_um_referencia", "mtf50_ciclos_um_comparado", "razon_mtf50",
    "weber_borde_referencia", "weber_borde_comparado", "razon_weber",
    "michelson_referencia", "michelson_comparado",
]

COLUMNAS_RESUMEN = [
    "canal", "n_pares",
    "razon_sigma_media", "error_razon_sigma_dispersion", "error_razon_sigma_total", "razon_sigma_mediana",
    "razon_sigma_minima", "razon_sigma_maxima",
    "razon_mtf50_media", "razon_mtf50_error_dispersion",
    "razon_weber_media", "razon_weber_error_dispersion",
]


def _numero(valor):
    """Devuelve el valor como float, o nan si falta o no es un número."""
    try:
        numero = float(valor)
    except (TypeError, ValueError):
        return np.nan
    return numero


def _error_relativo_sigma(fila, error_rel_escala):
    """Error relativo de sigma en um: dispersión del sigma mediano entre rayos y error de la escala, en cuadratura."""
    sigma_px, error_px = _numero(fila["sigma_px"]), _numero(fila["sigma_error_mediana_px"])
    error_rel_medicion = error_px / sigma_px if sigma_px > 0 else np.nan
    return float(np.sqrt(error_rel_medicion ** 2 + error_rel_escala ** 2))


def comparar_pares(filas_referencia, filas_comparado, pares_de_indices, canales, error_rel_escala_referencia=0.0,
                   error_rel_escala_comparado=0.0):
    """Arma una fila por par de glóbulos y canal con lo medido en cada sistema y los cocientes comparado/referencia.

    pares_de_indices: lista de (globulo_en_referencia, globulo_en_comparado), con los números de glóbulo de las
        filas (el índice 1, 2, ... de cada CSV de ImageJ).
    Las filas sin sigma en micrómetros (sin escala) o con error de medición se saltean: no se las puede comparar."""
    por_clave_ref = {(f["globulo"], f["canal"]): f for f in filas_referencia if not f.get("error")}
    por_clave_comp = {(f["globulo"], f["canal"]): f for f in filas_comparado if not f.get("error")}
    resultado = []
    for canal in canales:
        for glob_ref, glob_comp in pares_de_indices:
            fila_ref, fila_comp = por_clave_ref.get((glob_ref, canal)), por_clave_comp.get((glob_comp, canal))
            if fila_ref is None or fila_comp is None:
                continue
            sigma_ref, sigma_comp = _numero(fila_ref.get("sigma_um")), _numero(fila_comp.get("sigma_um"))
            if not (np.isfinite(sigma_ref) and np.isfinite(sigma_comp)) or sigma_ref <= 0:
                continue
            rel_ref = _error_relativo_sigma(fila_ref, error_rel_escala_referencia)
            rel_comp = _error_relativo_sigma(fila_comp, error_rel_escala_comparado)
            razon = sigma_comp / sigma_ref
            mtf_ref, mtf_comp = _numero(fila_ref.get("mtf50_ciclos_um")), _numero(fila_comp.get("mtf50_ciclos_um"))
            weber_ref, weber_comp = _numero(fila_ref["weber_borde"]), _numero(fila_comp["weber_borde"])
            resultado.append({
                "canal": canal, "globulo_referencia": glob_ref, "globulo_comparado": glob_comp,
                "sigma_um_referencia": sigma_ref, "error_sigma_um_referencia": sigma_ref * rel_ref,
                "sigma_um_comparado": sigma_comp, "error_sigma_um_comparado": sigma_comp * rel_comp,
                "razon_sigma": razon, "error_razon_sigma": razon * float(np.hypot(rel_ref, rel_comp)),
                "mtf50_ciclos_um_referencia": mtf_ref, "mtf50_ciclos_um_comparado": mtf_comp,
                "razon_mtf50": mtf_comp / mtf_ref if mtf_ref > 0 else np.nan,
                "weber_borde_referencia": weber_ref, "weber_borde_comparado": weber_comp,
                "razon_weber": weber_comp / weber_ref if weber_ref > 0 else np.nan,
                "michelson_referencia": _numero(fila_ref["michelson"]), "michelson_comparado": _numero(fila_comp["michelson"]),
            })
    return resultado


def _media_y_error(valores):
    """Media y error de la media (desvío / raíz de n) de los valores finitos; (nan, nan) si no hay ninguno."""
    valores = np.asarray([v for v in valores if np.isfinite(v)], dtype=float)
    if len(valores) == 0:
        return np.nan, np.nan
    error = float(np.std(valores, ddof=1) / np.sqrt(len(valores))) if len(valores) > 1 else np.nan
    return float(np.mean(valores)), error


def resumir_por_canal(filas_pares, canales, error_rel_escala_referencia=0.0, error_rel_escala_comparado=0.0):
    """Resumen por canal de las filas de comparar_pares(): cociente medio de sigma (comparado / referencia) y su error.

    error_razon_sigma_total suma en cuadratura la dispersión entre glóbulos y los errores relativos de las dos escalas."""
    resumen = []
    for canal in canales:
        filas = [f for f in filas_pares if f["canal"] == canal]
        if not filas:
            continue
        razones = np.array([f["razon_sigma"] for f in filas])
        media, error_dispersion = _media_y_error(razones)
        error_rel_total = np.sqrt((error_dispersion / media if np.isfinite(error_dispersion) else 0.0) ** 2
                                  + error_rel_escala_referencia ** 2 + error_rel_escala_comparado ** 2)
        mtf_media, mtf_error = _media_y_error([f["razon_mtf50"] for f in filas])
        weber_media, weber_error = _media_y_error([f["razon_weber"] for f in filas])
        resumen.append({
            "canal": canal, "n_pares": len(filas),
            "razon_sigma_media": media, "error_razon_sigma_dispersion": error_dispersion,
            "error_razon_sigma_total": media * error_rel_total, "razon_sigma_mediana": float(np.median(razones)),
            "razon_sigma_minima": float(razones.min()), "razon_sigma_maxima": float(razones.max()),
            "razon_mtf50_media": mtf_media, "razon_mtf50_error_dispersion": mtf_error,
            "razon_weber_media": weber_media, "razon_weber_error_dispersion": weber_error,
        })
    return resumen


# %%
