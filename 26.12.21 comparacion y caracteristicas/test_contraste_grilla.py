# %%

"""
Pruebas de contraste_grilla.py y ruido_de_campos.py con imágenes sintéticas de contraste y ruido conocidos.

Correr:  python test_contraste_grilla.py     (desde esta carpeta, o con pixi run python ...)
Que pase no reemplaza mirar las fotos reales: la imagen sintética no tiene halos, aberraciones ni JPEG.
"""

import tempfile
from pathlib import Path

import cv2
import numpy as np

from contraste_grilla import contrastes_de_roi, medir_contrastes, resumen_de_contrastes
from grilla_imagen import mascara_de_lineas, mascara_de_polvo
from ruido_de_campos import estadisticos_de_carpeta, medir_ruido_de_campos


FONDO, OBJETO, RUIDO = 200.0, 100.0, 3.0
FRACCION_OBJETO = 0.25            # como en la grilla real, las líneas son una parte chica de la foto (mascara_de_lineas lo supone)


def rayas_sinteticas(alto=240, ancho=320, ruido=RUIDO, polvos=(), semilla=0):
    """Rayas horizontales de 12 px de objeto (nivel OBJETO) cada 48 px (el resto, nivel FONDO), más ruido gaussiano y polvo."""
    filas, cols = np.mgrid[0:alto, 0:ancho].astype(float)
    imagen = np.where(np.floor(filas / 12) % 4 == 0, OBJETO, FONDO)
    for fila, col, radio in polvos:
        imagen[(filas - fila) ** 2 + (cols - col) ** 2 <= radio ** 2] = 5.0
    return imagen + np.random.default_rng(semilla).normal(0.0, ruido, imagen.shape)


def prueba_los_tres_contrastes():
    imagen = rayas_sinteticas()
    polvo = mascara_de_polvo(imagen)
    lineas, _ = mascara_de_lineas(imagen, polvo)
    medidos, descartadas = medir_contrastes(imagen, 1, polvo, lineas, nivel_negro=2.0, varianza_ruido=RUIDO ** 2)
    c = medidos[0]
    esperado_cnr = (FONDO - OBJETO) / (RUIDO * np.sqrt(2.0))
    esperado_rms = np.sqrt(FRACCION_OBJETO * (1 - FRACCION_OBJETO)) * (FONDO - OBJETO) / (FRACCION_OBJETO * OBJETO + (1 - FRACCION_OBJETO) * FONDO)
    print(f"  I_max/I_min = {c.i_max:.1f}/{c.i_min:.1f}; C_DR nominal {c.c_dr_nominal:.4f}, efectivo {c.c_dr_efectivo:.4f}; CNR {c.cnr:.2f} (esperado {esperado_cnr:.2f}); "
          f"C_RMS {c.c_rms:.4f}, corregido {c.c_rms_corregido:.4f} (esperado {esperado_rms:.4f})")
    assert descartadas == [] and len(medidos) == 1
    assert abs(c.c_dr_nominal - (c.i_max - c.i_min) / 255.0) < 1e-12 and abs(c.c_dr_efectivo - (c.i_max - c.i_min) / 253.0) < 1e-12
    assert abs(c.cnr / esperado_cnr - 1) < 0.05                                    # el borde de las rayas queda afuera de las clases
    assert abs(c.c_rms_corregido / esperado_rms - 1) < 0.003
    assert 0 < c.c_rms - c.c_rms_corregido < 0.003 * c.c_rms                       # restar el ruido baja un poco el C_RMS, nunca lo sube


def prueba_correccion_de_ruido_limite():
    imagen = np.full((100, 100), 128.0) + np.random.default_rng(0).normal(0, 2.0, (100, 100))
    polvo = np.zeros(imagen.shape, dtype=bool)
    lineas = np.zeros(imagen.shape, dtype=bool)
    roi = (slice(None), slice(None))
    c = contrastes_de_roi("[1,1]", imagen, roi, polvo, lineas, 2.0, varianza_ruido=100.0)
    print(f"  ruido mayor que la señal: C_RMS = {c.c_rms:.4f}, corregido = {c.c_rms_corregido}")
    assert c.c_rms_corregido == 0.0 and c.c_rms > 0 and np.isnan(c.cnr)            # sin líneas no hay CNR


def prueba_polvo_no_cuenta():
    imagen = rayas_sinteticas(polvos=[(100, 200, 8)])
    polvo = mascara_de_polvo(imagen)
    lineas, _ = mascara_de_lineas(imagen, polvo)
    c = medir_contrastes(imagen, 1, polvo, lineas, 2.0, RUIDO ** 2)[0][0]
    print(f"  con polvo: I_min = {c.i_min:.1f} (el polvo vale 5); píxeles usados {c.n_pixeles} de {imagen.size}")
    assert c.i_min > 80 and c.n_pixeles < imagen.size
    sin_excluir = contrastes_de_roi("x", imagen, (slice(None), slice(None)), np.zeros(imagen.shape, dtype=bool), lineas, 2.0, RUIDO ** 2)
    assert sin_excluir.i_min < 10


def prueba_varias_rois():
    imagen = rayas_sinteticas(alto=240, ancho=320, semilla=5)
    polvo = mascara_de_polvo(imagen)
    lineas, _ = mascara_de_lineas(imagen, polvo)
    medidos, descartadas = medir_contrastes(imagen, 4, polvo, lineas, 2.0, RUIDO ** 2)
    resumen = resumen_de_contrastes(medidos)
    media, desvio, n = resumen["cnr"]
    print(f"  4 ROIs: CNR {media:.2f} ± {desvio:.2f} (n = {n}); C_RMS corregido {resumen['c_rms_corregido'][0]:.4f} ± {resumen['c_rms_corregido'][1]:.4f}")
    assert n == 4 and descartadas == [] and desvio < 0.1 * media
    una = resumen_de_contrastes(medir_contrastes(imagen, 1, polvo, lineas, 2.0, RUIDO ** 2)[0])
    assert una["cnr"][2] == 1 and np.isnan(una["cnr"][1])                          # con una sola ROI no hay desvío entre ROIs


def prueba_ruido_de_campos():
    rng = np.random.default_rng(1)
    with tempfile.TemporaryDirectory() as carpeta:
        carpeta = Path(carpeta)
        for nombre, nivel, ruido in (("blanco", 150.0, 3.0), ("negro", 2.0, 0.0)):
            (carpeta / nombre).mkdir()
            degrade = nivel + np.linspace(-40, 40, 120)[None, :] * (nivel > 100)        # el campo blanco tiene viñeteo
            for k in range(30):
                foto = np.clip(np.rint(np.broadcast_to(degrade, (80, 120)) + rng.normal(0, ruido, (80, 120))), 0, 255).astype(np.uint8)
                cv2.imwrite(str(carpeta / nombre / f"{k} foto.png"), foto)
        blanco = estadisticos_de_carpeta(carpeta / "blanco", patron="*.png")
        ruido = medir_ruido_de_campos(carpeta / "blanco", carpeta / "negro", patron="*.png")
        print(f"  blanco: nivel {blanco.nivel_medio:.2f}, varianza temporal {blanco.varianza_media:.2f} (esperada 9 + 1/12); "
              f"negro: nivel {ruido.nivel_negro:.2f}, varianza {ruido.negro.varianza_media:.4f}; n = {blanco.n_fotos}")
        assert blanco.n_fotos == 30 and abs(blanco.nivel_medio - 150) < 0.5
        assert abs(blanco.varianza_media / (9.0 + 1 / 12) - 1) < 0.1                    # el degradé espacial no entra: la varianza es temporal
        assert ruido.nivel_negro == 2.0 and ruido.negro.varianza_media == 0.0 and abs(ruido.varianza_ruido - blanco.varianza_media) < 1e-9
        try:
            estadisticos_de_carpeta(carpeta / "negro", patron="*.jpg")
        except FileNotFoundError as error:
            assert "al menos 2" in str(error)
        else:
            raise AssertionError("una carpeta sin fotos debería dar error")


PRUEBAS = [prueba_los_tres_contrastes, prueba_correccion_de_ruido_limite, prueba_polvo_no_cuenta, prueba_varias_rois, prueba_ruido_de_campos]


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
