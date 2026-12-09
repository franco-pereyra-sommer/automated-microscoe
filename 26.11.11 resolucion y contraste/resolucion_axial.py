# %%

"""
Resolución axial a partir de un barrido en z: ancho del borde de los glóbulos contra z (opción (b)).
Carpeta: 26.11.11 resolucion y contraste          Inicio: 2026-12-08
Objetivo: con 7 fotos del MISMO campo sacadas a z distintos (x e y fijos, paso mínimo de la impresora, 2.5 um),
    medir cuánto crece el ancho del borde de los glóbulos al salirse del foco, y de ahí dar la escala axial del
    sistema: k (cuántos px de ancho de borde se agregan por um de desenfoque), la apertura numérica efectiva
    (2k en um/um) y la profundidad de campo con un criterio explícito.
Enfoque (qué se propone para resolverlo):
    1. Modelo. Para el glóbulo i, el ancho (sigma de la ERF del borde) a la altura z es
           sigma_i(z)^2 = sigma0_i^2 + k^2 (z - z0_i)^2
       sigma0_i es el ancho en el mejor foco del glóbulo (incluye el perfil propio del borde del glóbulo, no es
       solo óptico); z0_i es SU mejor foco (puede diferir entre glóbulos si el plano de la muestra está inclinado
       o el campo es curvo); k es común. En óptica geométrica un desenfoque dz da un disco de radio NA*dz, cuya
       sigma equivalente (raíz de la varianza de la función de línea) es NA*dz/2: k = NA/2 (um/um), o sea
       NA efectiva = 2k. Es una comparación de consistencia (con la NA grabada en el objetivo y con la calibración de z).
    2. Medición: con la ERF por rayo (perfiles_de_borde.py) el borde deja de ajustarse con unos pocos um de desenfoque
       (los rayos se descartan por el criterio de fondo plano y el borde se funde con los vecinos), así que solo
       sirve en el cuadro enfocado y sus vecinos. En su lugar se mide el DESENFOQUE RELATIVO: cuánto hay que
       emborronar con una gaussiana el cuadro de referencia (el más enfocado) para que se parezca a cada otro cuadro
       en el recorte alrededor del glóbulo (mínimos cuadrados con ganancia y offset libres). Para gaussianas los
       desvíos suman en cuadratura, entonces sigma_rel^2 = sigma(z)^2 - sigma(z_ref)^2.
    3. Ajuste: sigma_rel^2 = k^2 D^2 - 2 k^2 d_i D, con D = z - z_ref y d_i = z0_i - z_ref. Es LINEAL en (k^2, k^2 d_i),
       así que sale por mínimos cuadrados con solución cerrada, con pocos puntos (sin iterar ni adivinar valores
       iniciales). Pesos 1/sigma_rel^2 (error relativo parejo). Modos de d_i: "celda" (uno por glóbulo), "plano"
       (d_i = a + b x + c y), "comun" (uno solo).
    4. sigma0_i^2 = sigma_ref_i^2 - k^2 d_i^2, con sigma_ref_i el ancho por ERF del glóbulo en el cuadro de referencia.
    5. Profundidad de campo: ancho en z donde sigma(z) <= factor * sigma0. Con factor = raíz(2) (el ancho crece como
       raíz(2): por analogía con el rango de Rayleigh de un haz gaussiano) da 2 sigma0 / k; es una CONVENCIÓN (como el
       FWHM), no sale de un trabajo de microscopía. Equivale a que la MTF a la frecuencia MTF50 del mejor foco caiga a la
       mitad. El resultado depende de sigma0 (que incluye el borde del glóbulo): dar siempre k y el criterio.
    6. Incertidumbre: bootstrap sobre glóbulos (se remuestrean glóbulos enteros).
Módulos base que usa: ninguno. Todo es imagen pura (no importa nada del proyecto).
Propuestas para la base (si hay): ninguna por ahora (Franco, 2026-11-11: no agregar nada a la base todavía).
Estado: EN PRUEBA        Resultado: probado con datos sintéticos (test_resolucion_axial.py) y con el barrido del
    2026-11-25 (ver correr_resolucion_axial.py).
Limitaciones: el desenfoque real no es gaussiano (disco / Airy y aberraciones) y los desvíos suman en cuadratura
    solo para gaussianas; hay que mirar el residuo. Con desenfoques mayores que el glóbulo el recorte ya no ve el
    borde: se descartan los puntos en el borde de la grilla de sigmas. z es el de la impresora (se supone la muestra
    en aire; si hubiera medio de inmersión o cubreobjetos entre objetivo y muestra, el desplazamiento del foco puede
    diferir del de la platina).
"""

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter


# ============================================================
# CONSTANTES
# ============================================================

FACTOR_PROFUNDIDAD_DE_CAMPO = float(np.sqrt(2.0))     # criterio por defecto: sigma(z) <= raiz(2) sigma0
SIGMAS_BUSQUEDA_PX = np.arange(0.0, 81.0, 1.0)        # desenfoques relativos probados (px de la foto completa; paso uniforme)
REDUCCION = 2                                          # se reduce la foto por este factor para buscar (los sigma son >> 1 px)
FACTOR_RECORTE = 2.5                                   # el recorte es un cuadrado de +-FACTOR_RECORTE radios alrededor del glóbulo
MODOS_DESFASE = ("celda", "plano", "comun")


@dataclass
class AjusteAxial:
    """Resultado del ajuste de sigma_rel^2 contra z."""
    k_px_por_um: float
    desfases_um: np.ndarray     # z0_i - z_ref por glóbulo (nan si el glóbulo no tiene puntos)
    residuo_rms_px: float       # RMS de (sigma_rel medido - sigma_rel del modelo)
    n_puntos: int
    n_parametros: int
    modo: str


# ============================================================
# DESENFOQUE RELATIVO
# ============================================================

def recorte_del_globulo(centro_fila_px, centro_col_px, radio_px, forma, factor=FACTOR_RECORTE):
    """Devuelve (slice_filas, slice_columnas) del cuadrado de +-factor radios alrededor del glóbulo, recortado a la imagen de forma (alto, ancho)."""
    m = int(np.ceil(factor * radio_px))
    f0, f1 = max(0, int(centro_fila_px) - m), min(forma[0], int(centro_fila_px) + m + 1)
    c0, c1 = max(0, int(centro_col_px) - m), min(forma[1], int(centro_col_px) + m + 1)
    return slice(f0, f1), slice(c0, c1)


def _reducir(imagen, reduccion):
    """Promedia la imagen por bloques de reduccion x reduccion (float32)."""
    imagen = np.asarray(imagen, dtype=np.float32)
    if reduccion == 1:
        return imagen
    return cv2.resize(imagen, (imagen.shape[1] // reduccion, imagen.shape[0] // reduccion), interpolation=cv2.INTER_AREA)


def _rms_con_ganancia(modelo, objetivo):
    """RMS del residuo de objetivo ~ a * modelo + b con a y b libres (forma cerrada)."""
    var_objetivo = objetivo.var()
    var_modelo = modelo.var()
    if var_modelo < 1e-12:
        return float(np.sqrt(var_objetivo))
    covarianza = np.mean((modelo - modelo.mean()) * (objetivo - objetivo.mean()))
    r2 = min(covarianza ** 2 / (var_modelo * var_objetivo), 1.0) if var_objetivo > 0 else 0.0
    return float(np.sqrt(var_objetivo * (1.0 - r2)))


def _minimo_parabolico(curva, sigmas_px):
    """Sigma del mínimo de la curva (parábola por los tres puntos del mínimo) y si el mínimo cayó en el borde de la grilla."""
    j = int(np.argmin(curva))
    if j == 0 or j == len(curva) - 1:
        return float(sigmas_px[j]), True
    y0, y1, y2 = curva[j - 1:j + 2]
    denominador = y0 - 2.0 * y1 + y2
    desplazamiento = 0.5 * (y0 - y2) / denominador if denominador > 0 else 0.0
    return float(sigmas_px[j] + desplazamiento * (sigmas_px[1] - sigmas_px[0])), False


def desenfoque_relativo(referencia, objetivos, recortes, sigmas_px=SIGMAS_BUSQUEDA_PX, reduccion=REDUCCION):
    """Mide cuánto hay que emborronar `referencia` con una gaussiana para parecerse a cada imagen de `objetivos`, en cada recorte.

    referencia: imagen 2D. objetivos: {z: imagen 2D}. recortes: {nombre: (slice_filas, slice_columnas)} en píxeles de
    la imagen completa. sigmas_px: grilla UNIFORME de desenfoques a probar (px de la imagen completa). Devuelve
    {(nombre, z): (sigma_rel_px, en_el_borde)}; en_el_borde = True si el mínimo cayó en un extremo de la grilla
    (el valor es solo una cota: descartarlo). La imagen y el modelo se ajustan con ganancia y offset libres.
    """
    sigmas_px = np.asarray(sigmas_px, dtype=float)
    referencia = _reducir(referencia, reduccion)
    objetivos = {z: _reducir(imagen, reduccion) for z, imagen in objetivos.items()}
    recortes_reducidos = {nombre: (slice(sf.start // reduccion, -(-sf.stop // reduccion)),
                                   slice(sc.start // reduccion, -(-sc.stop // reduccion)))
                          for nombre, (sf, sc) in recortes.items()}
    curvas = {(nombre, z): np.zeros(len(sigmas_px)) for nombre in recortes for z in objetivos}
    for j, sigma in enumerate(sigmas_px):
        borrosa = referencia if sigma == 0 else gaussian_filter(referencia, sigma / reduccion, mode="nearest")
        for nombre, (sf, sc) in recortes_reducidos.items():
            modelo = borrosa[sf, sc].astype(np.float64).ravel()
            for z, imagen in objetivos.items():
                curvas[(nombre, z)][j] = _rms_con_ganancia(modelo, imagen[sf, sc].astype(np.float64).ravel())
    return {clave: _minimo_parabolico(curva, sigmas_px) for clave, curva in curvas.items()}


# ============================================================
# AJUSTE DEL ANCHO CONTRA z
# ============================================================

def ajustar_ancho_contra_z(desplazamientos_um, sigma_rel_px, posiciones_norm=None, modo="celda", pesar=True):
    """Ajusta sigma_rel^2 = k^2 D^2 - 2 k^2 d_i D por mínimos cuadrados (lineal) y devuelve un AjusteAxial.

    desplazamientos_um: (n_cuadros,) D = z - z_ref de cada cuadro (sin el de referencia). sigma_rel_px:
    (n_globulos, n_cuadros), nan = punto descartado. posiciones_norm: (n_globulos, 2) posición (x, y) en [-1, 1]
    (solo para modo "plano"). modo: "celda" (d_i propio), "plano" (d_i = a + b x + c y) o "comun" (uno solo).
    pesar: pesos 1/sigma_rel^2 (error relativo parejo) en vez de iguales.
    """
    if modo not in MODOS_DESFASE:
        raise ValueError(f"modo {modo!r} no válido; las opciones son {MODOS_DESFASE}.")
    desplazamientos_um = np.asarray(desplazamientos_um, dtype=float)
    sigma_rel_px = np.asarray(sigma_rel_px, dtype=float)
    n_globulos = sigma_rel_px.shape[0]
    if modo == "plano" and posiciones_norm is None:
        raise ValueError("el modo 'plano' necesita posiciones_norm.")
    n_parametros = {"celda": 1 + n_globulos, "plano": 4, "comun": 2}[modo]
    filas, objetivo, pesos, a_donde = [], [], [], []
    for i in range(n_globulos):
        for j, D in enumerate(desplazamientos_um):
            s = sigma_rel_px[i, j]
            if not np.isfinite(s) or s <= 0:
                continue
            if modo == "celda":
                fila = np.zeros(n_parametros)
                fila[0], fila[1 + i] = D ** 2, D
            elif modo == "plano":
                x, y = posiciones_norm[i]
                fila = np.array([D ** 2, D, D * x, D * y])
            else:
                fila = np.array([D ** 2, D])
            filas.append(fila)
            objetivo.append(s ** 2)
            pesos.append(1.0 / s ** 2 if pesar else 1.0)
            a_donde.append(i)
    if len(objetivo) < n_parametros + 1:
        raise ValueError(f"hay {len(objetivo)} puntos válidos para {n_parametros} parámetros: no alcanza.")
    A, y_, w = np.array(filas), np.array(objetivo), np.sqrt(np.array(pesos))
    coef = np.linalg.lstsq(A * w[:, None], y_ * w, rcond=None)[0]
    if coef[0] <= 0:
        raise ValueError(f"el ajuste dio k^2 = {coef[0]:.3g} <= 0: los datos no crecen con el desenfoque.")
    a = coef[0]
    desfases = np.full(n_globulos, np.nan)
    tiene_puntos = np.isin(np.arange(n_globulos), a_donde)
    for i in np.where(tiene_puntos)[0]:
        if modo == "celda":
            b = coef[1 + i]
        elif modo == "plano":
            x, y = posiciones_norm[i]
            b = coef[1] + coef[2] * x + coef[3] * y
        else:
            b = coef[1]
        desfases[i] = -b / (2.0 * a)
    modelo = np.sqrt(np.maximum(A @ coef, 0.0))
    residuo = float(np.sqrt(np.mean((modelo - np.sqrt(y_)) ** 2)))
    return AjusteAxial(k_px_por_um=float(np.sqrt(a)), desfases_um=desfases, residuo_rms_px=residuo,
                       n_puntos=len(objetivo), n_parametros=n_parametros, modo=modo)


def sigma0_por_globulo(sigma_ref_px, k_px_por_um, desfases_um):
    """Ancho del borde en el mejor foco de cada glóbulo: sigma0^2 = sigma_ref^2 - k^2 d^2 (nan si no hay desfase)."""
    sigma_ref_px = np.asarray(sigma_ref_px, dtype=float)
    return np.sqrt(np.maximum(sigma_ref_px ** 2 - (k_px_por_um * np.asarray(desfases_um)) ** 2, 0.0))


def profundidad_de_campo_um(sigma0_px, k_px_por_um, factor=FACTOR_PROFUNDIDAD_DE_CAMPO):
    """Ancho en z (um) donde sigma(z) <= factor * sigma0: 2 sigma0 raiz(factor^2 - 1) / k."""
    return 2.0 * np.asarray(sigma0_px) * np.sqrt(factor ** 2 - 1.0) / k_px_por_um


def apertura_numerica_efectiva(k_px_por_um, um_por_px):
    """NA efectiva = 2 k (um/um) = 2 * k[px/um] * um_por_px, de que el sigma de un desenfoque dz es NA*dz/2 en óptica geométrica."""
    return 2.0 * k_px_por_um * um_por_px


def intervalo_por_bootstrap(desplazamientos_um, sigma_rel_px, sigma_ref_px, posiciones_norm=None, modo="celda",
                            n_remuestras=1000, semilla=0, factor=FACTOR_PROFUNDIDAD_DE_CAMPO):
    """Remuestrea glóbulos enteros con reposición y devuelve {magnitud: (p2.5, mediana, p97.5)} de k, sigma0 (mediana entre glóbulos) y la profundidad de campo."""
    azar = np.random.default_rng(semilla)
    sigma_rel_px = np.asarray(sigma_rel_px, dtype=float)
    sigma_ref_px = np.asarray(sigma_ref_px, dtype=float)
    n = sigma_rel_px.shape[0]
    ks, sigmas0, campos = [], [], []
    for _ in range(n_remuestras):
        elegidos = azar.integers(0, n, size=n)
        try:
            ajuste = ajustar_ancho_contra_z(desplazamientos_um, sigma_rel_px[elegidos],
                                            None if posiciones_norm is None else posiciones_norm[elegidos], modo)
        except ValueError:
            continue
        sigma0 = float(np.nanmedian(sigma0_por_globulo(sigma_ref_px[elegidos], ajuste.k_px_por_um, ajuste.desfases_um)))
        ks.append(ajuste.k_px_por_um)
        sigmas0.append(sigma0)
        campos.append(float(profundidad_de_campo_um(sigma0, ajuste.k_px_por_um, factor)))
    percentiles = lambda v: tuple(float(x) for x in np.percentile(v, [2.5, 50.0, 97.5]))
    return {"k_px_por_um": percentiles(ks), "sigma0_px": percentiles(sigmas0), "profundidad_de_campo_um": percentiles(campos)}


# %%
