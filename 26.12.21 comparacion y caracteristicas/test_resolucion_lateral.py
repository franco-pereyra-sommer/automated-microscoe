# %%

"""
Pruebas de resolucion_lateral.py con grillas sintéticas (test_grilla_imagen.grilla_sintetica) de sigma conocida.

Correr:  python test_resolucion_lateral.py     (desde esta carpeta, o con pixi run python ...)
Que pase no reemplaza mirar las fotos reales: la imagen sintética no tiene halos, aberraciones ni JPEG.
"""

import numpy as np

from comparacion_multifoto import FACTOR_RESOLUCION
from grilla_imagen import mascara_de_lineas, mascara_de_polvo
from resolucion_lateral import (
    POLVO,
    Pico,
    ResultadoLateral,
    mapa_de_resolucion_um,
    medir_resolucion_lateral,
    resolucion_por_linea,
    resolucion_por_zonas,
    trazar_rayos,
)
from test_grilla_imagen import grilla_sintetica


UM_POR_PX = 0.5
PASO_UM = 50.0               # con 0.5 um/px: 100 px entre líneas
SIGMA_PX = 12.0


def prueba_rayos_dentro_de_la_foto():
    geometria, rayos, separacion = trazar_rayos((480, 640), 3.0, n_rayos=20)
    print(f"  {len(rayos)} rayos separados {separacion:.1f} px; largos entre {min(r.t_max_px - r.t_min_px for r in rayos):.0f} y "
          f"{max(r.t_max_px - r.t_min_px for r in rayos):.0f} px")
    for rayo in rayos:
        for t in (rayo.t_min_px, rayo.t_max_px):
            for v in (-3.0, 3.0):
                col = geometria.centro_col_px + (rayo.u_px + v) * geometria.direccion[0] + t * geometria.normal[0]
                fila = geometria.centro_fila_px + (rayo.u_px + v) * geometria.direccion[1] + t * geometria.normal[1]
                assert -1e-6 <= col <= 639 + 1e-6 and -1e-6 <= fila <= 479 + 1e-6
    assert abs(separacion * 20 - (rayos[-1].u_px - rayos[0].u_px + separacion)) < 1e-9


def prueba_recupera_sigma():
    imagen, _ = grilla_sintetica(sigma_px=SIGMA_PX, angulo_grados=3.0)
    resultado = medir_resolucion_lateral(imagen, UM_POR_PX, PASO_UM, n_rayos=20)
    esperado_um = FACTOR_RESOLUCION * SIGMA_PX * UM_POR_PX
    print(f"  ángulo medido {resultado.angulo_lineas_grados:+.3f}° (real +3); {resultado.n} picos; resolución {resultado.media_um:.4f} "
          f"± {resultado.desvio_um:.4f} um (esperada {esperado_um:.4f}); descartes: {resultado.descartes}")
    assert abs(resultado.angulo_lineas_grados - 3.0) < 0.15
    assert resultado.n >= 70                                   # 20 rayos de 4 a 5 líneas, menos las que cortan los bordes
    assert abs(resultado.media_um / esperado_um - 1) < 0.02
    assert resultado.desvio_um / resultado.media_um < 0.04


def prueba_otra_sigma_y_ruido():
    imagen, _ = grilla_sintetica(sigma_px=20.0, angulo_grados=-2.9, ruido=4.0, semilla=3)
    resultado = medir_resolucion_lateral(imagen, UM_POR_PX, PASO_UM, n_rayos=20)
    esperado_um = FACTOR_RESOLUCION * 20.0 * UM_POR_PX
    print(f"  sigma 20 px con ruido 4: {resultado.media_um:.4f} ± {resultado.desvio_um:.4f} um (esperada {esperado_um:.4f}), n = {resultado.n}")
    assert abs(resultado.media_um / esperado_um - 1) < 0.03 and resultado.n >= 60


def prueba_polvo():
    polvos = [(349, 500, 10), (283, 200, 10)]                  # uno sobre una línea y otro entre líneas
    imagen, _ = grilla_sintetica(sigma_px=SIGMA_PX, polvos=polvos)
    polvo = mascara_de_polvo(imagen)
    resultado = medir_resolucion_lateral(imagen, UM_POR_PX, PASO_UM, n_rayos=40, polvo=polvo)
    sigmas = np.array([p.sigma_px for p in resultado.picos])
    print(f"  con polvo: {resultado.n} picos, sigma entre {sigmas.min():.2f} y {sigmas.max():.2f} px; descartes: {resultado.descartes}")
    assert resultado.descartes.get(POLVO, 0) > 0
    assert 0.92 * SIGMA_PX < sigmas.min() and sigmas.max() < 1.08 * SIGMA_PX           # el polvo no deja picos raros
    for fila, col, _ in polvos:
        assert all(np.hypot(p.fila_px - fila, p.col_px - col) > 12 for p in resultado.picos)


def prueba_sin_lineas():
    plano = np.full((300, 400), 180.0) + np.random.default_rng(0).normal(0, 1.5, (300, 400))
    resultado = medir_resolucion_lateral(plano, UM_POR_PX, PASO_UM, n_rayos=10, angulo_lineas_grados=0.0)
    print(f"  foto sin líneas: {resultado.n} picos")
    assert resultado.n == 0 and np.isnan(resultado.media_um)


def prueba_mapa():
    imagen, _ = grilla_sintetica(sigma_px=SIGMA_PX)
    polvo = mascara_de_polvo(imagen)
    resultado = medir_resolucion_lateral(imagen, UM_POR_PX, PASO_UM, n_rayos=30, polvo=polvo)
    lineas, _ = mascara_de_lineas(imagen, polvo)
    mapa = mapa_de_resolucion_um(resultado, lineas)
    pintado = np.isfinite(mapa)
    esperado_um = FACTOR_RESOLUCION * SIGMA_PX * UM_POR_PX
    print(f"  mapa: {100 * pintado.sum() / lineas.sum():.1f} % de los píxeles de línea pintados; valores {np.nanmin(mapa):.3f} a {np.nanmax(mapa):.3f} um")
    assert not (pintado & ~lineas).any()                                        # solo se pinta sobre las líneas
    assert pintado.sum() > 0.7 * lineas.sum()                    # faltan las líneas pegadas a los bordes (ventana cortada)
    assert abs(np.nanmean(mapa) / esperado_um - 1) < 0.03


def prueba_resolucion_por_zonas():
    um_por_px = 0.1
    sigma_arriba, sigma_medio, sigma_abajo = 10.0, 12.0, 15.0                     # en px: la resolución sube de arriba a abajo
    picos = [Pico(0, col, fila, sigma, 50.0, 1.0)
             for sigma, filas in ((sigma_arriba, (10, 100, 200)), (sigma_medio, (350, 420)), (sigma_abajo, (700, 800, 900, 950)))
             for fila, col in zip(filas, (50, 500, 900, 1500)[: len(filas)])]
    resultado = ResultadoLateral(0.0, um_por_px, 40.0, [], picos, {})
    zonas = resolucion_por_zonas(resultado, (1000, 1800))
    por_filas = [media for media, _, _ in zonas["filas"]]
    print(f"  por filas: {[(round(m, 4), n) for m, _, n in zonas['filas']]}; por columnas: {[(round(m, 4), n) for m, _, n in zonas['columnas']]}")
    assert [n for _, _, n in zonas["filas"]] == [3, 2, 4]
    assert np.allclose(por_filas, [FACTOR_RESOLUCION * s * um_por_px for s in (sigma_arriba, sigma_medio, sigma_abajo)])
    assert sum(n for _, _, n in zonas["columnas"]) == len(picos)
    vacia = resolucion_por_zonas(ResultadoLateral(0.0, um_por_px, 40.0, [], [], {}), (1000, 1800))
    assert all(np.isnan(media) and n == 0 for media, _, n in vacia["filas"] + vacia["columnas"])


def prueba_resolucion_por_linea():
    um_por_px, paso_um, angulo = 0.05, 10.0, -2.5                              # líneas cada 200 px que suben hacia la derecha
    paso_px, tangente = paso_um / um_por_px, np.tan(np.deg2rad(angulo))
    sigmas_por_linea = (10.0, 12.0, 15.0)                                      # en px: cada línea tiene su propio ancho
    picos = []
    for k, sigma in enumerate(sigmas_por_linea):
        for col in (100, 400, 700, 1000, 1300, 1600):
            fila = 150.0 + k * paso_px / np.cos(np.deg2rad(angulo)) + col * tangente
            picos.append(Pico(0, float(col), float(fila), sigma * (1.0 + 0.001 * (col // 300)), 50.0, 1.0))
    resultado = ResultadoLateral(angulo, um_por_px, 40.0, [], picos, {})
    lineas, entre, dentro = resolucion_por_linea(resultado, paso_um, min_picos=3)
    esperado = [FACTOR_RESOLUCION * s * um_por_px for s in sigmas_por_linea]
    print(f"  medias por línea {[round(m, 4) for m, _, _ in lineas]}; entre líneas {entre:.4f} um, dentro {dentro:.4f} um")
    assert [n for _, _, n in lineas] == [6, 6, 6]
    assert np.allclose([m for m, _, _ in lineas], esperado, rtol=0.01)
    assert abs(entre - np.std(esperado, ddof=1)) < 0.01 * entre and dentro < 0.02 * entre
    _, entre_exigente, _ = resolucion_por_linea(resultado, paso_um, min_picos=7)               # ninguna línea llega a 7 picos
    assert np.isnan(entre_exigente)
    vacia = resolucion_por_linea(ResultadoLateral(angulo, um_por_px, 40.0, [], [], {}), paso_um)
    assert vacia[0] == [] and np.isnan(vacia[1]) and np.isnan(vacia[2])


PRUEBAS = [prueba_rayos_dentro_de_la_foto, prueba_recupera_sigma, prueba_otra_sigma_y_ruido, prueba_polvo, prueba_sin_lineas, prueba_mapa, prueba_resolucion_por_zonas, prueba_resolucion_por_linea]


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
