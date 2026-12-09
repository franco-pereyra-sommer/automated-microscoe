# %%

"""
Pruebas de resolucion_axial.py con datos sintéticos de k, z0 y sigma0 conocidos (sin hardware, sin fotos).

Correr:  python test_resolucion_axial.py     (desde esta carpeta, o con pixi run python ...)
Que pase no reemplaza mirar el barrido real: el desenfoque sintético es exactamente gaussiano, el real no.
"""

import numpy as np
from scipy.ndimage import gaussian_filter

from resolucion_axial import (
    ajustar_ancho_contra_z,
    apertura_numerica_efectiva,
    desenfoque_relativo,
    intervalo_por_bootstrap,
    profundidad_de_campo_um,
    recorte_del_globulo,
    sigma0_por_globulo,
)


K_VERDADERO_PX_POR_UM = 7.5
DESPLAZAMIENTOS_UM = np.array([7.5, 5.0, 2.5, -2.5, -5.0, -7.5])     # z - z_ref de los 6 cuadros que no son la referencia


def datos_sinteticos(n_globulos=12, ruido_rel=0.03, semilla=0, plano=False):
    """sigma_rel (n_globulos, 6) del modelo con desfases d_i conocidos (al azar o sobre un plano) y ruido relativo."""
    azar = np.random.default_rng(semilla)
    posiciones = azar.uniform(-1, 1, size=(n_globulos, 2))
    desfases = (0.2 + 0.8 * posiciones[:, 0] - 0.9 * posiciones[:, 1]) if plano else azar.uniform(-1.0, 1.0, n_globulos)
    D = DESPLAZAMIENTOS_UM[None, :]
    sigma_rel = np.sqrt(K_VERDADERO_PX_POR_UM ** 2 * (D ** 2 - 2.0 * D * desfases[:, None]))
    return sigma_rel * (1.0 + ruido_rel * azar.standard_normal(sigma_rel.shape)), desfases, posiciones


def prueba_ajuste_recupera_k_y_desfases():
    sigma_rel, desfases, _ = datos_sinteticos()
    ajuste = ajustar_ancho_contra_z(DESPLAZAMIENTOS_UM, sigma_rel, modo="celda")
    print(f"  k = {ajuste.k_px_por_um:.3f} (verdadero {K_VERDADERO_PX_POR_UM}), error máximo de d_i = {np.max(np.abs(ajuste.desfases_um - desfases)):.3f} um")
    assert abs(ajuste.k_px_por_um / K_VERDADERO_PX_POR_UM - 1) < 0.03
    assert np.max(np.abs(ajuste.desfases_um - desfases)) < 0.15


def prueba_ajuste_plano():
    sigma_rel, desfases, posiciones = datos_sinteticos(plano=True, semilla=1)
    ajuste = ajustar_ancho_contra_z(DESPLAZAMIENTOS_UM, sigma_rel, posiciones, modo="plano")
    print(f"  k = {ajuste.k_px_por_um:.3f}, error máximo de d_i = {np.max(np.abs(ajuste.desfases_um - desfases)):.3f} um")
    assert abs(ajuste.k_px_por_um / K_VERDADERO_PX_POR_UM - 1) < 0.03
    assert np.max(np.abs(ajuste.desfases_um - desfases)) < 0.15


def prueba_ajuste_con_puntos_descartados():
    sigma_rel, desfases, _ = datos_sinteticos(semilla=2)
    sigma_rel[:, [0, 5]] = np.nan          # sin los dos cuadros más desenfocados (quedan 4 puntos por glóbulo)
    sigma_rel[3, 1] = np.nan
    ajuste = ajustar_ancho_contra_z(DESPLAZAMIENTOS_UM, sigma_rel, modo="celda")
    print(f"  k = {ajuste.k_px_por_um:.3f} con {ajuste.n_puntos} puntos")
    assert ajuste.n_puntos == 12 * 4 - 1
    assert abs(ajuste.k_px_por_um / K_VERDADERO_PX_POR_UM - 1) < 0.06


def prueba_pocos_puntos_falla_fuerte():
    sigma_rel, _, _ = datos_sinteticos(n_globulos=2)
    sigma_rel[:, 1:] = np.nan          # un solo punto por glóbulo: 2 puntos para 3 parámetros
    try:
        ajustar_ancho_contra_z(DESPLAZAMIENTOS_UM, sigma_rel, modo="celda")
    except ValueError as error:
        print(f"  falla como corresponde: {error}")
        return
    raise AssertionError("tendría que haber fallado: 2 puntos para 3 parámetros no alcanzan")


def prueba_sigma0_profundidad_y_na():
    sigma0 = sigma0_por_globulo(np.array([20.0]), 7.5, np.array([1.0]))
    assert abs(sigma0[0] - np.sqrt(20.0 ** 2 - 7.5 ** 2)) < 1e-12
    assert abs(profundidad_de_campo_um(14.0, 7.5) - 2 * 14.0 / 7.5) < 1e-12          # criterio raiz(2)
    assert abs(profundidad_de_campo_um(14.0, 7.5, factor=2.0) - 2 * 14.0 * np.sqrt(3) / 7.5) < 1e-12
    assert abs(apertura_numerica_efectiva(7.5, 0.04287) - 0.643) < 0.001


def prueba_bootstrap_cubre_el_valor_verdadero():
    sigma_rel, desfases, _ = datos_sinteticos(semilla=3)
    sigma0_verdadero = 14.0
    sigma_ref = np.sqrt(sigma0_verdadero ** 2 + K_VERDADERO_PX_POR_UM ** 2 * desfases ** 2)
    intervalos = intervalo_por_bootstrap(DESPLAZAMIENTOS_UM, sigma_rel, sigma_ref, n_remuestras=300)
    k_bajo, k_med, k_alto = intervalos["k_px_por_um"]
    campo_verdadero = 2 * sigma0_verdadero / K_VERDADERO_PX_POR_UM
    c_bajo, c_med, c_alto = intervalos["profundidad_de_campo_um"]
    print(f"  k en [{k_bajo:.2f}, {k_alto:.2f}], profundidad de campo en [{c_bajo:.2f}, {c_alto:.2f}] (verdadera {campo_verdadero:.2f})")
    assert k_bajo < K_VERDADERO_PX_POR_UM < k_alto
    assert c_bajo < campo_verdadero < c_alto


def imagen_de_discos(forma=(300, 300), centros=((100, 100), (180, 200), (210, 80)), radio=30.0):
    """Discos de nivel 80 sobre fondo 200 (bordes nítidos, con supermuestreo 4 para que no queden escalones)."""
    s = 4
    filas, cols = (np.mgrid[0:forma[0] * s, 0:forma[1] * s] + 0.5) / s - 0.5
    mascara = np.zeros(filas.shape, dtype=bool)
    for cf, cc in centros:
        mascara |= np.hypot(filas - cf, cols - cc) < radio
    nitida = np.where(mascara, 80.0, 200.0)
    return nitida.reshape(forma[0], s, forma[1], s).mean(axis=(1, 3))


def prueba_desenfoque_relativo_recupera_sigma():
    nitida = imagen_de_discos()
    referencia = gaussian_filter(nitida, 3.0)
    sigma_rel_verdadero = 8.0
    objetivo = 0.9 * gaussian_filter(nitida, np.hypot(3.0, sigma_rel_verdadero)) + 5.0      # ganancia y offset distintos
    recortes = {"a": recorte_del_globulo(100, 100, 30.0, nitida.shape), "b": recorte_del_globulo(180, 200, 30.0, nitida.shape)}
    for reduccion in (1, 2):
        medidos = desenfoque_relativo(referencia, {7.5: objetivo}, recortes, np.arange(0.0, 41.0, 1.0), reduccion)
        for nombre in recortes:
            sigma, en_el_borde = medidos[(nombre, 7.5)]
            print(f"  reducción {reduccion}, recorte {nombre}: sigma_rel = {sigma:.2f} px (verdadero {sigma_rel_verdadero})")
            assert not en_el_borde and abs(sigma - sigma_rel_verdadero) < 0.6


def prueba_desenfoque_relativo_marca_el_borde_de_la_grilla():
    nitida = imagen_de_discos()
    referencia = gaussian_filter(nitida, 3.0)
    objetivo = gaussian_filter(nitida, 40.0)           # mucho más allá de la grilla (hasta 20 px)
    recortes = {"a": recorte_del_globulo(100, 100, 30.0, nitida.shape)}
    sigma, en_el_borde = desenfoque_relativo(referencia, {1.0: objetivo}, recortes, np.arange(0.0, 21.0, 1.0), 1)[("a", 1.0)]
    print(f"  sigma_rel = {sigma} en el borde de la grilla: {en_el_borde}")
    assert en_el_borde and sigma == 20.0


def prueba_recorte_dentro_de_la_imagen():
    sf, sc = recorte_del_globulo(5.0, 290.0, 30.0, (300, 300))
    assert sf.start == 0 and sc.stop == 300


PRUEBAS = [prueba_ajuste_recupera_k_y_desfases, prueba_ajuste_plano, prueba_ajuste_con_puntos_descartados,
           prueba_pocos_puntos_falla_fuerte, prueba_sigma0_profundidad_y_na, prueba_bootstrap_cubre_el_valor_verdadero,
           prueba_desenfoque_relativo_recupera_sigma, prueba_desenfoque_relativo_marca_el_borde_de_la_grilla,
           prueba_recorte_dentro_de_la_imagen]


if __name__ == "__main__":
    fallaron = []
    for prueba in PRUEBAS:
        print(prueba.__name__)
        try:
            prueba()
            print("  OK")
        except Exception as error:      # se sigue con las demás para ver todas las fallas juntas
            print(f"  FALLÓ: {type(error).__name__}: {error}")
            fallaron.append(prueba.__name__)
    print()
    print("TODO OK" if not fallaron else f"FALLARON: {fallaron}")


# %%
