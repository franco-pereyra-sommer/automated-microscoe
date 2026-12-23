# %%

"""
Pruebas de grilla_imagen.py con una grilla sintética (líneas gaussianas inclinadas, gradiente de fondo, ruido y polvo).

Correr:  python test_grilla_imagen.py     (desde esta carpeta, o con pixi run python ...)
Que pase no reemplaza mirar las fotos reales: la imagen sintética no tiene halos, aberraciones ni JPEG.
grilla_sintetica() también la usan los tests de resolucion_lateral, resolucion_axial_roi y contraste_grilla.
"""

import numpy as np

from grilla_imagen import mascara_de_lineas, mascara_de_polvo, orientacion_de_lineas_grados


def grilla_sintetica(alto=480, ancho=640, paso_px=100.0, sigma_px=12.0, angulo_grados=3.0, amplitud=80.0, fondo=200.0,
                     gradiente=30.0, ruido=1.5, polvos=(), semilla=0):
    """Líneas oscuras de perfil gaussiano (desvío sigma_px, profundidad amplitud) cada paso_px, inclinadas angulo_grados.

    gradiente: cuántos niveles más claro es el borde de abajo que el de arriba. polvos: lista de (fila, col, radio_px), discos casi
    negros. Devuelve (imagen, s0): s0 = posición de una línea sobre la perpendicular, medida desde el centro de la foto."""
    filas, cols = np.mgrid[0:alto, 0:ancho].astype(float)
    th = np.radians(angulo_grados)
    centro_fila, centro_col = (alto - 1) / 2.0, (ancho - 1) / 2.0
    s = -np.sin(th) * (cols - centro_col) + np.cos(th) * (filas - centro_fila)      # coordenada perpendicular a las líneas
    distancia = np.mod(s + paso_px / 2.0, paso_px) - paso_px / 2.0                  # a la línea más cercana (con signo)
    imagen = fondo + gradiente * (filas / alto - 0.5) - amplitud * np.exp(-0.5 * (distancia / sigma_px) ** 2)
    for fila, col, radio in polvos:
        imagen[(filas - fila) ** 2 + (cols - col) ** 2 <= radio ** 2] = 5.0
    imagen += np.random.default_rng(semilla).normal(0.0, ruido, imagen.shape)
    return np.clip(imagen, 0, 255), distancia


def prueba_polvo():
    imagen, _ = grilla_sintetica(polvos=[(100, 500, 10)])
    mascara = mascara_de_polvo(imagen)
    print(f"  píxeles de polvo marcados: {mascara.sum()} (disco de 10 px de radio = {int(np.pi * 100)})")
    assert mascara[100, 500] and mascara[108, 500]
    assert mascara.sum() >= np.pi * 100 and mascara.sum() < np.pi * 20 ** 2        # el disco más el margen, nada más
    assert not mascara_de_polvo(grilla_sintetica()[0]).any()                      # sin polvo no marca nada (las líneas no cuentan)


def prueba_orientacion():
    for angulo in (3.0, -2.9, 0.0, 10.0):
        imagen, _ = grilla_sintetica(angulo_grados=angulo, polvos=[(100, 500, 10)])
        medido = orientacion_de_lineas_grados(imagen, ignorar=mascara_de_polvo(imagen))
        print(f"  ángulo real {angulo:+.1f}° -> medido {medido:+.3f}°")
        assert abs(medido - angulo) < 0.15


def prueba_lineas():
    imagen, distancia = grilla_sintetica(polvos=[(100, 500, 10)])
    polvo = mascara_de_polvo(imagen)
    mascara, umbral = mascara_de_lineas(imagen, polvo)
    centro_de_linea = (np.abs(distancia) < 5) & ~polvo
    lejos = (np.abs(distancia) > 40) & ~polvo
    print(f"  umbral de caída = {umbral:.0f} niveles; línea: {mascara.mean() * 100:.1f} % de la foto")
    assert mascara[centro_de_linea].mean() > 0.99 and not mascara[lejos].any() and not mascara[polvo].any()
    assert 20 < umbral < 60


PRUEBAS = [prueba_polvo, prueba_orientacion, prueba_lineas]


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
