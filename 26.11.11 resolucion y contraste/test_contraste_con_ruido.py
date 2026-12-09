# %%

"""
Pruebas de ruido_de_camara.py y contraste_con_ruido.py con datos sintéticos de ruido y de glóbulo conocidos (sin hardware, sin fotos reales).

Correr:  python test_contraste_con_ruido.py     (desde esta carpeta, o con pixi run python ...)
Que pase no reemplaza mirar las fotos reales: el ruido sintético es gaussiano y sin JPEG, el real no.
"""

import tempfile
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter

from contraste_con_ruido import contraste_con_ruido, nivel_local, rango_dinamico, sigma_de_referencia
from perfiles_de_borde import ConfigPerfiles
from resolucion_contraste import medir_globulo
from ruido_de_camara import (
    AcumuladorDePila,
    EstadisticosDePila,
    ModeloRuido,
    estadisticos_de_carpeta,
    modelo_de_dos_puntos,
    modelo_medido,
)


FORMA = (200, 240)


def pila_sintetica(n=40, nivel=100.0, sigma=3.0, gradiente=0.0, sigma_deriva=0.0, filtro=0.0, semilla=0):
    """EstadisticosDePila de n cuadros con una base de nivel medio `nivel` (más un gradiente horizontal de `gradiente` niveles de
    punta a punta), ruido gaussiano de desvío `sigma` (suavizado con gaussiana de `filtro` px si filtro > 0) y una deriva global
    aditiva de desvío `sigma_deriva` entre cuadros."""
    azar = np.random.default_rng(semilla)
    base = nivel + gradiente * (np.linspace(-0.5, 0.5, FORMA[1])[None, :] * np.ones(FORMA))
    acumulador = AcumuladorDePila()
    for _ in range(n):
        ruido = azar.standard_normal(FORMA)
        if filtro > 0.0:
            ruido = gaussian_filter(ruido, filtro)
            ruido /= ruido.std()
        acumulador.agregar(base + sigma * ruido + sigma_deriva * azar.standard_normal())
    return acumulador.resumir()


def estadisticos_a_mano(nivel, sigma, forma=(4, 4)):
    """EstadisticosDePila con nivel y ruido por pares exactos, para probar las fórmulas sin ruido de muestreo."""
    media = np.full(forma, nivel, dtype=np.float32)
    varianza = np.full(forma, sigma ** 2, dtype=np.float32)
    return EstadisticosDePila(
        n_cuadros=50, n_pares=25, media_temporal=media, varianza_temporal=varianza, medias_de_cuadro=np.full(50, nivel),
        varianza_por_pares=sigma ** 2, varianza_por_pares_std=0.0, correlacion_horizontal=0.0, correlacion_vertical=0.0,
        fraccion_en_maximo=0.0, fraccion_en_cero=0.0, fraccion_sin_varianza=0.0)


def prueba_pares_recuperan_el_ruido_y_el_nivel():
    estadisticos = pila_sintetica(sigma=3.0, nivel=100.0)
    print(f"  nivel {estadisticos.nivel_medio:.2f}, sigma por pares {estadisticos.sigma_por_pares:.3f}, por píxel {estadisticos.sigma_por_pixel:.3f} (verdadero 3)")
    assert abs(estadisticos.nivel_medio - 100.0) < 0.2
    assert abs(estadisticos.sigma_por_pares / 3.0 - 1.0) < 0.03
    assert abs(estadisticos.sigma_por_pixel / 3.0 - 1.0) < 0.03
    assert abs(estadisticos.correlacion_horizontal) < 0.03 and abs(estadisticos.correlacion_vertical) < 0.03
    assert estadisticos.n_cuadros == 40 and estadisticos.n_pares == 20


def prueba_el_gradiente_de_iluminacion_no_infla_el_ruido():
    plano = pila_sintetica(gradiente=0.0)
    con_gradiente = pila_sintetica(gradiente=120.0)
    una_foto = con_gradiente.media_temporal.std()
    print(f"  sigma por pares {plano.sigma_por_pares:.3f} sin gradiente y {con_gradiente.sigma_por_pares:.3f} con gradiente (la SD espacial de una foto sería ~{una_foto:.0f})")
    assert abs(con_gradiente.sigma_por_pares / plano.sigma_por_pares - 1.0) < 0.02
    assert una_foto > 30.0           # una sola foto mezclaría esto con el ruido


def prueba_la_deriva_global_de_luz_no_cambia_el_ruido_por_pares():
    estadisticos = pila_sintetica(sigma=3.0, sigma_deriva=2.0)
    print(f"  por pares {estadisticos.sigma_por_pares:.3f} (verdadero 3), por píxel {estadisticos.sigma_por_pixel:.3f} (con la deriva sería ~3.6), "
          f"deriva de cuadros {estadisticos.deriva_de_cuadros:.2f} (verdadera 2)")
    assert abs(estadisticos.sigma_por_pares / 3.0 - 1.0) < 0.03
    assert estadisticos.sigma_por_pixel > 3.4
    assert abs(estadisticos.deriva_de_cuadros / 2.0 - 1.0) < 0.35


def prueba_ruido_correlacionado_entre_vecinos():
    estadisticos = pila_sintetica(filtro=1.0)
    esperado = np.exp(-1.0 / 4.0)          # correlación a un píxel de ruido blanco suavizado con una gaussiana de desvío 1
    print(f"  correlación a un píxel: h {estadisticos.correlacion_horizontal:.3f}, v {estadisticos.correlacion_vertical:.3f} (esperada {esperado:.3f})")
    assert abs(estadisticos.correlacion_horizontal - esperado) < 0.05
    assert abs(estadisticos.correlacion_vertical - esperado) < 0.05


def prueba_acumulador_falla_fuerte():
    acumulador = AcumuladorDePila()
    acumulador.agregar(np.ones(FORMA))
    for accion, nombre in ((acumulador.resumir, "un solo cuadro"), (lambda: acumulador.agregar(np.ones((5, 5))), "forma distinta"),
                           (lambda: acumulador.agregar(np.ones((4, 4, 3))), "cuadro 3D")):
        try:
            accion()
        except ValueError as error:
            print(f"  {nombre}: falla como corresponde: {error}")
            continue
        raise AssertionError(f"{nombre}: tendría que haber fallado")


def prueba_negro_sin_ruido_resuelto_usa_el_piso_de_cuantizacion():
    azar = np.random.default_rng(1)
    acumulador = AcumuladorDePila()
    for _ in range(50):
        acumulador.agregar(4.0 + (azar.random(FORMA) < 0.02))          # nivel 4 con un +1 suelto en el 2 % de los píxeles
    negro = acumulador.resumir()
    blanco = estadisticos_a_mano(150.0, 3.0)
    resultado = rango_dinamico(blanco, negro)
    print(f"  varianza del negro {negro.varianza_por_pares:.3f} DN^2 -> resuelto: {resultado.negro_resuelto}, sigma usado {resultado.sigma_negro_usado:.4f} "
          f"(piso {np.sqrt(1 / 12):.4f}), DR {resultado.dr:.0f}; sin el piso daría {resultado.dr_con_sigma_medido:.0f}")
    assert not resultado.negro_resuelto
    assert abs(resultado.sigma_negro_usado - np.sqrt(1.0 / 12.0)) < 1e-12
    assert resultado.dr < resultado.dr_con_sigma_medido
    assert 0.25 < negro.fraccion_sin_varianza < 0.5          # 0.98 ** 50 = 0.36 de los píxeles no cambian nunca


def prueba_negro_con_ruido_resuelto_usa_el_medido():
    negro = pila_sintetica(nivel=10.0, sigma=2.0)
    resultado = rango_dinamico(estadisticos_a_mano(150.0, 3.0), negro)
    print(f"  sigma del negro {resultado.sigma_negro_medido:.3f}, usado {resultado.sigma_negro_usado:.3f}, resuelto: {resultado.negro_resuelto}")
    assert resultado.negro_resuelto
    assert resultado.sigma_negro_usado == resultado.sigma_negro_medido
    assert abs(resultado.sigma_negro_medido / 2.0 - 1.0) < 0.03


def prueba_rango_dinamico_formulas():
    resultado = rango_dinamico(estadisticos_a_mano(150.0, 3.0), estadisticos_a_mano(0.0, 0.5), k_rose=(4.0, 5.0))
    assert abs(resultado.rango_senal - 150.0) < 1e-9 and resultado.negro_resuelto
    assert abs(resultado.dr - 300.0) < 1e-9
    assert abs(resultado.dr_db - 20.0 * np.log10(300.0)) < 1e-9 and abs(resultado.dr_bits - np.log2(300.0)) < 1e-9
    assert abs(resultado.dr_en_blanco - 50.0) < 1e-9
    assert abs(resultado.c_min_dr[1] - 5.0 / 300.0) < 1e-12 and abs(resultado.c_min_dr[0] - 4.0 / 300.0) < 1e-12
    assert abs(resultado.c_min_dr_en_blanco[1] - 5.0 / 50.0) < 1e-12
    assert abs(resultado.c_min_niveles_en_blanco[1] - 15.0) < 1e-9
    print(f"  DR = {resultado.dr:.0f} = {resultado.dr_db:.1f} dB = {resultado.dr_bits:.2f} bits; en el blanco {resultado.dr_en_blanco:.0f}; C_min(k=5) = {100 * resultado.c_min_dr[1]:.2f} % del rango")
    try:
        rango_dinamico(estadisticos_a_mano(5.0, 3.0), estadisticos_a_mano(5.0, 0.5))
    except ValueError as error:
        print(f"  blanco igual al negro: falla como corresponde: {error}")
        return
    raise AssertionError("el blanco no más claro que el negro tendría que fallar")


def prueba_modelo_de_dos_puntos():
    modelo = modelo_de_dos_puntos(0.0, 0.25, 150.0, 9.0)
    assert abs(modelo.sigma(0.0) - 0.5) < 1e-12 and abs(modelo.sigma(150.0) - 3.0) < 1e-12
    medio = modelo.sigma(75.0)
    assert abs(medio - np.sqrt(0.5 * (0.25 + 9.0))) < 1e-12                  # la varianza es lineal, no el desvío
    por_encima = modelo.sigma(180.0)
    assert abs(por_encima - np.sqrt(0.25 + (9.0 - 0.25) * 180.0 / 150.0)) < 1e-12          # sigue la recta
    assert modelo.sigma(-1000.0) == 0.0                                       # la varianza no baja de 0
    try:
        modelo_de_dos_puntos(100.0, 1.0, 50.0, 4.0)
    except ValueError:
        return
    raise AssertionError("un blanco más oscuro que el negro tendría que fallar")


def prueba_modelo_medido_recupera_el_ruido_contra_nivel():
    azar = np.random.default_rng(3)
    base = 60.0 + 120.0 * (np.linspace(0.0, 1.0, FORMA[1])[None, :] * np.ones(FORMA))       # niveles de 60 a 180
    sigma_base = np.sqrt(2.0 + 0.05 * base)                                                 # ruido de disparo: var = 2 + 0.05 * nivel
    acumulador = AcumuladorDePila()
    for _ in range(50):
        acumulador.agregar(base + sigma_base * azar.standard_normal(FORMA))
    modelo = modelo_medido(acumulador.resumir(), n_bins=8)
    for nivel in (80.0, 120.0, 160.0):
        esperado, medido = np.sqrt(2.0 + 0.05 * nivel), float(modelo.sigma(nivel))
        print(f"  nivel {nivel:.0f}: sigma medido {medido:.3f}, verdadero {esperado:.3f}")
        assert abs(medido / esperado - 1.0) < 0.04
    assert modelo.sigma(300.0) == modelo.sigma(modelo.niveles[-1])          # fuera del rango se queda en el extremo
    assert not modelo.dentro_del_rango(300.0) and modelo.dentro_del_rango(120.0)
    assert not modelo.extrapola


def prueba_modelo_medido_sin_cambio_de_nivel_falla_fuerte():
    acumulador = AcumuladorDePila()
    for _ in range(5):
        acumulador.agregar(np.full(FORMA, 100.0))
    try:
        modelo_medido(acumulador.resumir())
    except ValueError as error:
        print(f"  falla como corresponde: {error}")
        return
    raise AssertionError("un campo sin cambio de nivel no permite armar la curva")


def globulo_sintetico(forma=(400, 400), centro=(200.0, 200.0), radio=60.0, nivel_exterior=170.0, nivel_interior=100.0,
                      sigma_borde=6.0, sigma_ruido=3.0, semilla=0):
    """Disco oscuro sobre fondo claro con borde gaussiano de desvío sigma_borde y ruido blanco sigma_ruido."""
    s = 4
    filas, cols = (np.mgrid[0:forma[0] * s, 0:forma[1] * s] + 0.5) / s - 0.5
    nitida = np.where(np.hypot(filas - centro[0], cols - centro[1]) < radio, nivel_interior, nivel_exterior)
    nitida = nitida.reshape(forma[0], s, forma[1], s).mean(axis=(1, 3))
    imagen = gaussian_filter(nitida, sigma_borde)
    return imagen + sigma_ruido * np.random.default_rng(semilla).standard_normal(forma)


def prueba_cnr_de_un_globulo_sintetico():
    imagen = globulo_sintetico()
    resultado = medir_globulo(imagen, 200.0, 200.0, 60.0, ConfigPerfiles(n_rayos=72))
    plano = ModeloRuido("plano", np.array([0.0, 255.0]), np.array([9.0, 9.0]), extrapola=False)
    medido = contraste_con_ruido(resultado, plano)
    esperado = (170.0 - 100.0) / 3.0
    print(f"  {medido.n_rayos_validos} rayos; exterior {medido.nivel_exterior:.1f} (170), interior {medido.nivel_interior:.1f} (100), diferencia {medido.diferencia:.1f} (70)")
    print(f"  CNR {medido.cnr:.2f} +- {medido.cnr_std:.2f} (esperado {esperado:.2f}); con píxeles del interior {medido.cnr_interior_de_pixeles:.2f}; residuo del ajuste {medido.rms_residuo_mediano:.2f} (ruido 3)")
    assert medido.n_rayos_validos >= 60
    assert abs(medido.nivel_exterior - 170.0) < 2.0 and abs(medido.nivel_interior - 100.0) < 2.0
    assert abs(medido.cnr / esperado - 1.0) < 0.06
    assert abs(medido.cnr_interior_de_pixeles / esperado - 1.0) < 0.10
    # el muestreo bilineal del rayo suaviza el ruido blanco: el residuo da ~0.6 del ruido (más cerca de 1 si el ruido está correlacionado)
    assert 0.5 < medido.rms_residuo_mediano / 3.0 < 0.75
    assert medido.exterior_en_rango and medido.interior_en_rango and not medido.advertencias


def prueba_cnr_con_ruido_que_depende_del_nivel_y_modelo_alternativo():
    imagen = globulo_sintetico()
    resultado = medir_globulo(imagen, 200.0, 200.0, 60.0, ConfigPerfiles(n_rayos=72))
    # ruido de 2 en el nivel 100 y de 4 en el nivel 170, lineal en la varianza
    modelo = modelo_de_dos_puntos(100.0, 4.0, 170.0, 16.0)
    plano = ModeloRuido("plano", np.array([0.0, 255.0]), np.array([9.0, 9.0]), extrapola=False)
    con_fondo = contraste_con_ruido(resultado, modelo, modelo_alternativo=plano, referencia="fondo")
    promedio = contraste_con_ruido(resultado, modelo, referencia="promedio")
    diferencia = contraste_con_ruido(resultado, modelo, referencia="diferencia")
    print(f"  sigma exterior {con_fondo.sigma_exterior:.2f} (4), interior {con_fondo.sigma_interior:.2f} (2); CNR fondo {con_fondo.cnr:.2f}, promedio {promedio.cnr:.2f}, "
          f"diferencia {diferencia.cnr:.2f}; con el modelo plano de 3: {con_fondo.cnr_modelo_alternativo:.2f}")
    assert abs(con_fondo.sigma_exterior - 4.0) < 0.1 and abs(con_fondo.sigma_interior - 2.0) < 0.1
    assert abs(con_fondo.cnr / (70.0 / 4.0) - 1.0) < 0.06
    assert abs(promedio.cnr / diferencia.cnr - np.sqrt(2.0)) < 1e-9          # sqrt((a^2 + b^2) / 2) contra sqrt(a^2 + b^2)
    assert abs(con_fondo.cnr_modelo_alternativo / (70.0 / 3.0) - 1.0) < 0.06


def prueba_cnr_avisa_si_el_nivel_cae_fuera_del_ruido_medido():
    imagen = globulo_sintetico()
    resultado = medir_globulo(imagen, 200.0, 200.0, 60.0, ConfigPerfiles(n_rayos=72))
    angosto = ModeloRuido("angosto", np.array([110.0, 150.0]), np.array([9.0, 9.0]), extrapola=False)      # no llega a 170 ni a 100
    medido = contraste_con_ruido(resultado, angosto)
    print(f"  avisos: {medido.advertencias}")
    assert not medido.exterior_en_rango and not medido.interior_en_rango and len(medido.advertencias) == 2
    assert abs(medido.sigma_exterior - 3.0) < 1e-9                         # se queda con el ruido del extremo


def prueba_cnr_con_pocos_rayos_queda_en_nan():
    imagen = globulo_sintetico()
    resultado = medir_globulo(imagen, 200.0, 200.0, 60.0, ConfigPerfiles(n_rayos=72))
    plano = ModeloRuido("plano", np.array([0.0, 255.0]), np.array([9.0, 9.0]), extrapola=False)
    medido = contraste_con_ruido(resultado, plano, min_rayos_validos=1000)
    assert np.isnan(medido.cnr) and medido.advertencias


def prueba_sigma_de_referencia():
    assert sigma_de_referencia(3.0, 2.0, "fondo") == 3.0
    assert abs(sigma_de_referencia(3.0, 2.0, "promedio") - np.sqrt(13.0 / 2.0)) < 1e-12
    assert abs(sigma_de_referencia(3.0, 2.0, "diferencia") - np.sqrt(13.0)) < 1e-12
    try:
        sigma_de_referencia(3.0, 2.0, "otra")
    except ValueError:
        return
    raise AssertionError("una referencia desconocida tendría que fallar")


def prueba_nivel_local():
    filas, cols = np.mgrid[0:200, 0:300]
    mapa = 100.0 + 0.2 * cols                       # gradiente horizontal
    centro = nivel_local(mapa, 100.0, 150.0, 20.0)
    en_el_borde = nivel_local(mapa, 5.0, 295.0, 20.0)          # el disco se sale de la imagen
    print(f"  centro {centro:.2f} (130), en el borde {en_el_borde:.2f}")
    assert abs(centro - 130.0) < 0.05
    assert 150.0 < en_el_borde < 160.0
    try:
        nivel_local(mapa, 1000.0, 1000.0, 10.0)
    except ValueError:
        return
    raise AssertionError("un disco fuera de la imagen tendría que fallar")


def prueba_estadisticos_de_carpeta_respeta_el_orden_natural():
    """Las fotos se llaman '0 ...', '1 ...', ..., '10 ...': en orden alfabético el 10 iría antes que el 2 y los pares mezclarían cuadros distintos."""
    azar = np.random.default_rng(5)
    with tempfile.TemporaryDirectory() as carpeta:
        for i in range(12):
            nivel = 60.0 + 20.0 * (i // 2)                 # cada par (0,1), (2,3), ... tiene el mismo nivel; entre pares cambia
            cuadro = np.clip(np.round(nivel + 2.0 * azar.standard_normal((60, 80))), 0, 255).astype(np.uint8)
            cv2.imwrite(str(Path(carpeta) / f"{i} 2026-11-25_12-55-{i:02d}.png"), np.dstack([cuadro] * 3))
        por_canal = estadisticos_de_carpeta(carpeta, ("gris", "G"), patron="*.png")
    for canal, estadisticos in por_canal.items():
        print(f"  {canal}: {estadisticos.n_cuadros} cuadros, sigma por pares {estadisticos.sigma_por_pares:.3f} (verdadero ~2.02)")
        assert estadisticos.n_cuadros == 12 and estadisticos.n_pares == 6
        assert abs(estadisticos.sigma_por_pares / 2.02 - 1.0) < 0.08
    try:
        with tempfile.TemporaryDirectory() as vacia:
            estadisticos_de_carpeta(vacia, ("gris",))
    except ValueError as error:
        print(f"  carpeta vacía: falla como corresponde: {error}")
        return
    raise AssertionError("una carpeta sin fotos tendría que fallar")


PRUEBAS = [prueba_pares_recuperan_el_ruido_y_el_nivel, prueba_el_gradiente_de_iluminacion_no_infla_el_ruido,
           prueba_la_deriva_global_de_luz_no_cambia_el_ruido_por_pares, prueba_ruido_correlacionado_entre_vecinos,
           prueba_acumulador_falla_fuerte, prueba_negro_sin_ruido_resuelto_usa_el_piso_de_cuantizacion,
           prueba_negro_con_ruido_resuelto_usa_el_medido, prueba_rango_dinamico_formulas, prueba_modelo_de_dos_puntos,
           prueba_modelo_medido_recupera_el_ruido_contra_nivel, prueba_modelo_medido_sin_cambio_de_nivel_falla_fuerte,
           prueba_cnr_de_un_globulo_sintetico, prueba_cnr_con_ruido_que_depende_del_nivel_y_modelo_alternativo,
           prueba_cnr_avisa_si_el_nivel_cae_fuera_del_ruido_medido, prueba_cnr_con_pocos_rayos_queda_en_nan,
           prueba_sigma_de_referencia, prueba_nivel_local, prueba_estadisticos_de_carpeta_respeta_el_orden_natural]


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
