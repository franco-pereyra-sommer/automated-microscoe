# %%

"""
Pruebas de escala_grilla.py con grillas sintéticas de paso, inclinación, ruido y distorsión conocidos
(sin hardware, sin fotos).

Correr:  python test_escala_grilla.py     (desde esta carpeta, o con pixi run python ...)
Que pase no reemplaza mirar la foto real: la grilla sintética no tiene suciedad, halos ni aberración cromática.
"""

import numpy as np

from escala_grilla import ConfigGrilla, medir_escala_grilla


def grilla_sintetica(alto=1080, ancho=1920, paso_px=108.27, sigma_marca_px=9.0, inclinacion_grados=0.8,
                     desfase_px=37.3, largas_cada=5, tramo_cortas=(0.2, 0.7), contraste=120.0, fondo=200.0,
                     ruido=2.0, vineteo=0.2, distorsion_rel=0.0, distorsion_cubica_rel=0.0, jitter_marcas_px=0.0, polaridad=-1,
                     cartel=True, semilla=0):
    """Grilla vertical con marcas gaussianas: largas (toda la altura) cada 'largas_cada' y cortas en el tramo central.

    paso_px es el paso PERPENDICULAR a las marcas. distorsion_rel hace que el paso local varíe linealmente de
    paso*(1 - d) en el borde izquierdo a paso*(1 + d) en el derecho (el promedio es paso_px). distorsion_cubica_rel
    (k) hace que el paso local sea paso*(1 + 3k s^2), con s la posición relativa al centro en anchos de imagen:
    crece hacia los dos bordes, como una distorsión de lente (el promedio es paso_px*(1 + k/4)). polaridad: -1 marcas
    oscuras sobre fondo claro, +1 al revés. Devuelve imagen float (alto x ancho)."""
    generador = np.random.default_rng(semilla)
    tangente = np.tan(np.radians(inclinacion_grados))
    paso_horizontal = paso_px / np.cos(np.radians(inclinacion_grados))
    x = np.arange(ancho, dtype=float)[None, :]
    y = np.arange(alto, dtype=float)[:, None]
    desplazamiento = tangente * (y - alto / 2.0)
    senal = np.zeros((alto, ancho))
    n_marcas = int(ancho / paso_horizontal) + 4
    for k in range(-2, n_marcas):
        u = desfase_px + k * paso_horizontal
        posicion = (u + distorsion_rel * (u - ancho / 2.0) ** 2 / ancho + distorsion_cubica_rel * (u - ancho / 2.0) ** 3 / ancho ** 2
                    + generador.normal(0.0, jitter_marcas_px))
        amplitud = np.ones((alto, 1))
        if k % largas_cada != 0:
            amplitud = ((y >= tramo_cortas[0] * alto) & (y <= tramo_cortas[1] * alto)).astype(float)
        senal += amplitud * np.exp(-0.5 * ((x - posicion - desplazamiento) / sigma_marca_px) ** 2)
    iluminacion = fondo * (1.0 - vineteo * ((x - ancho / 2.0) ** 2 + (y - alto / 2.0) ** 2) / ((ancho / 2.0) ** 2 + (alto / 2.0) ** 2))
    imagen = iluminacion + polaridad * contraste * senal
    if polaridad > 0:
        imagen = iluminacion * 0.3 + contraste * senal
    if cartel:
        # cartel blanco con barra negra abajo a la derecha, como el del micro de mesa
        f0, f1, c0, c1 = int(0.94 * alto), int(0.985 * alto), ancho - int(0.07 * ancho), ancho - int(0.005 * ancho)
        imagen[f0:f1, c0:c1] = 245.0
        imagen[int(0.965 * alto):int(0.97 * alto), c0 + 8:c1 - 8] = 20.0
    imagen = imagen + generador.normal(0.0, ruido, imagen.shape)
    return np.clip(imagen, 0, 255)


def prueba_recupera_paso():
    paso_verdadero = 108.27
    resultado = medir_escala_grilla(grilla_sintetica(paso_px=paso_verdadero), um_entre_marcas=10.0)
    error_rel = abs(resultado.paso_px - paso_verdadero) / paso_verdadero
    print(f"  paso {resultado.paso_px:.3f} px (verdadero {paso_verdadero}); error relativo {error_rel:.1e}; "
          f"error informado {resultado.error_rel:.1e}; {resultado.n_marcas} marcas")
    assert error_rel < 3e-4
    assert abs(resultado.um_por_px - 10.0 / paso_verdadero) / (10.0 / paso_verdadero) < 3e-4
    assert resultado.n_marcas >= 15 and not resultado.advertencias


def prueba_inclinacion_y_marcas_largas():
    resultado = medir_escala_grilla(grilla_sintetica(inclinacion_grados=-1.3), um_entre_marcas=10.0)
    print(f"  inclinación {resultado.inclinacion_grados:.3f} grados (verdadera -1.3); marcas por larga {resultado.marcas_por_marca_larga}")
    assert abs(resultado.inclinacion_grados - (-1.3)) < 0.02
    assert resultado.marcas_por_marca_larga == 5.0


def prueba_inclinacion_corrige_el_coseno():
    # con 6 grados el paso horizontal es 0.55% mayor que el perpendicular: el módulo tiene que devolver el perpendicular
    resultado = medir_escala_grilla(grilla_sintetica(paso_px=100.0, inclinacion_grados=6.0), um_entre_marcas=10.0)
    print(f"  paso perpendicular {resultado.paso_px:.3f} px (verdadero 100)")
    assert abs(resultado.paso_px - 100.0) / 100.0 < 5e-4


def prueba_imagen_traspuesta():
    imagen = grilla_sintetica()
    normal = medir_escala_grilla(imagen, 10.0)
    girada = medir_escala_grilla(np.rot90(imagen).copy(), 10.0)
    print(f"  normal {normal.paso_px:.3f}; girada 90 grados {girada.paso_px:.3f}, traspuesta={girada.imagen_traspuesta}")
    assert girada.imagen_traspuesta and not normal.imagen_traspuesta
    assert abs(girada.paso_px - normal.paso_px) / normal.paso_px < 3e-4


def prueba_marcas_claras_sobre_fondo_oscuro():
    resultado = medir_escala_grilla(grilla_sintetica(polaridad=+1, paso_px=90.0), 10.0)
    print(f"  marcas claras: paso {resultado.paso_px:.3f} px (verdadero 90)")
    assert abs(resultado.paso_px - 90.0) / 90.0 < 3e-4


def prueba_paso_chico_y_poco_contraste():
    # parecido a una foto del micro construido: 2592x1944, paso corto, marcas anchas y poco contraste
    imagen = grilla_sintetica(alto=1944, ancho=2592, paso_px=22.4, sigma_marca_px=3.2, contraste=25.0, ruido=3.0,
                              largas_cada=5, desfase_px=11.0)
    resultado = medir_escala_grilla(imagen, 10.0)
    print(f"  paso {resultado.paso_px:.3f} px (verdadero 22.4); {resultado.n_marcas} marcas; error informado {resultado.error_rel:.1e}")
    assert abs(resultado.paso_px - 22.4) / 22.4 < 5e-4


def prueba_distorsion_se_informa():
    d = 0.004
    resultado = medir_escala_grilla(grilla_sintetica(distorsion_rel=d), 10.0)
    esperado = d / np.sqrt(3.0)
    print(f"  no linealidad {resultado.no_linealidad_rel:.2e} (esperada {esperado:.2e}); paso medio {resultado.paso_px:.3f} "
          f"(verdadero 108.27); izq {resultado.paso_izquierda_px:.3f} der {resultado.paso_derecha_px:.3f}")
    assert 0.6 * esperado < resultado.no_linealidad_rel < 1.4 * esperado
    # el paso medio sigue siendo el verdadero dentro del error total informado (con holgura de 2 desvíos)
    assert abs(resultado.paso_px - 108.27) / 108.27 < 2 * resultado.error_rel + 3e-4


def prueba_distorsion_hacia_los_bordes():
    # paso que crece hacia los dos bordes (forma de U): comparar mitades no lo vería, el polinomio sí
    k = 0.01
    esperado = 3.0 * k / np.sqrt(180.0)
    resultado = medir_escala_grilla(grilla_sintetica(distorsion_cubica_rel=k), 10.0)
    print(f"  no linealidad {resultado.no_linealidad_rel:.2e} (esperada {esperado:.2e}); paso medio {resultado.paso_px:.3f}; "
          f"paso local entre {resultado.paso_local_min_px:.3f} y {resultado.paso_local_max_px:.3f} (verdadero 108.27 a {108.27 * (1 + 0.75 * k):.3f})")
    assert 0.6 * esperado < resultado.no_linealidad_rel < 1.4 * esperado
    # la escala informada es el promedio en el campo: está entre el paso del centro y el de los bordes
    assert 108.27 < resultado.paso_px < 108.27 * (1 + 0.75 * k)
    assert abs(resultado.paso_px - 108.27 * (1 + 0.15 * k)) / 108.27 < 2 * resultado.error_rel


def prueba_error_estadistico_calibrado():
    # ruido de imagen + posición de cada marca con jitter: el desvío real del paso estimado
    # tiene que parecerse al error estadístico que informa el módulo
    config = ConfigGrilla(n_bootstrap=400)
    estimaciones, informados = [], []
    for semilla in range(24):
        resultado = medir_escala_grilla(grilla_sintetica(jitter_marcas_px=0.6, ruido=3.0, semilla=semilla,
                                                         desfase_px=20.0 + 3.1 * semilla), 10.0, config=config)
        estimaciones.append(resultado.paso_px)
        informados.append(resultado.error_estadistico_rel * resultado.paso_px)
    desvio_real = float(np.std(estimaciones, ddof=1))
    desvio_informado = float(np.mean(informados))
    print(f"  desvío real del paso {desvio_real:.4f} px; error estadístico informado (promedio) {desvio_informado:.4f} px; "
          f"cociente {desvio_real / desvio_informado:.2f}")
    assert 0.5 < desvio_real / desvio_informado < 2.0
    assert abs(np.mean(estimaciones) - 108.27) < 3 * desvio_real / np.sqrt(len(estimaciones)) + 0.01


def prueba_cartel_y_suciedad_dentro_del_campo():
    imagen = grilla_sintetica()
    generador = np.random.default_rng(3)
    # manchas oscuras chicas y un cartel en medio de la zona útil, sobre una marca larga
    for _ in range(40):
        f, c = generador.integers(100, 1000), generador.integers(50, 1850)
        imagen[f:f + 6, c:c + 6] -= 70.0
    imagen[800:900, 1400:1700] = 245.0
    resultado = medir_escala_grilla(imagen, 10.0)
    print(f"  con cartel y manchas: paso {resultado.paso_px:.3f} px (verdadero 108.27); {resultado.n_marcas} marcas")
    assert abs(resultado.paso_px - 108.27) / 108.27 < 5e-4


def prueba_sin_marcas_o_pocas():
    ruido = np.random.default_rng(0).normal(128.0, 5.0, (600, 800))
    try:
        medir_escala_grilla(ruido, 10.0)
    except ValueError as error:
        print(f"  sin marcas -> ValueError: {str(error)[:70]}...")
    else:
        raise AssertionError("una imagen de ruido debería levantar ValueError")
    # pocas marcas: sale, pero avisa
    resultado = medir_escala_grilla(grilla_sintetica(ancho=1000, alto=800, paso_px=150.0), 10.0)
    print(f"  pocas marcas ({resultado.n_marcas}): advertencias = {resultado.advertencias}")
    assert resultado.n_marcas < 8 and resultado.advertencias


def prueba_incertidumbre_nominal():
    sin = medir_escala_grilla(grilla_sintetica(), 10.0)
    con = medir_escala_grilla(grilla_sintetica(), 10.0, incertidumbre_nominal_um=0.05)
    esperado = np.sqrt(sin.error_rel ** 2 + 0.005 ** 2)
    print(f"  error sin tolerancia {sin.error_rel:.2e}; con 0.05 um sobre 10 um {con.error_rel:.2e} (esperado {esperado:.2e})")
    assert abs(con.error_rel - esperado) < 1e-9


PRUEBAS = [prueba_recupera_paso, prueba_inclinacion_y_marcas_largas, prueba_inclinacion_corrige_el_coseno,
           prueba_imagen_traspuesta, prueba_marcas_claras_sobre_fondo_oscuro, prueba_paso_chico_y_poco_contraste,
           prueba_distorsion_se_informa, prueba_distorsion_hacia_los_bordes, prueba_error_estadistico_calibrado,
           prueba_cartel_y_suciedad_dentro_del_campo, prueba_sin_marcas_o_pocas, prueba_incertidumbre_nominal]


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
