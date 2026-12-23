# %%

"""
Pruebas de resolucion_axial_roi.py con barridos en z sintéticos: grillas (test_grilla_imagen.grilla_sintetica) cuyo contraste
depende de z como una gaussiana de z conocido, con polvo fijo y una zona sin líneas.

Correr:  python test_resolucion_axial_roi.py     (desde esta carpeta, o con pixi run python ...)
Que pase no reemplaza mirar las fotos reales: la imagen sintética no tiene halos, aberraciones ni JPEG.
"""

import tempfile
from pathlib import Path

import cv2
import numpy as np

from grilla_imagen import lado_de_rois, nombre_de_roi, rois_rectangulares
from resolucion_axial_roi import (
    MOTIVO_BORDE,
    MOTIVO_PISO_ALTO,
    MOTIVO_SIN_PISO,
    ajustar_parabola,
    contraste_de_michelson,
    leer_barrido_z,
    resolucion_axial_por_roi,
    rutas_de_barrido,
)
from test_grilla_imagen import grilla_sintetica


Z0_MM = 27.4750
ALTO, ANCHO = 240, 320
POLVO = (120, 200, 6)


def barrido_sintetico(z0_mm=Z0_MM, sigma_z_um=6.0, paso_um=2.5, mitad_um=30.0, piso=8.0, amplitud=72.0, con_polvo=True, semilla=0):
    """Pila (n, alto, ancho): grilla cuya amplitud es piso + amplitud * gaussiana(z - z0); el 20 % izquierdo no tiene líneas."""
    z_mm = z0_mm + np.arange(-mitad_um, mitad_um + paso_um / 2, paso_um) / 1000.0
    fotos = []
    for i, z in enumerate(z_mm):
        a = piso + amplitud * np.exp(-0.5 * ((z - z0_mm) * 1000.0 / sigma_z_um) ** 2)
        con_lineas, _ = grilla_sintetica(ALTO, ANCHO, paso_px=50.0, sigma_px=5.0, amplitud=a, polvos=[POLVO] if con_polvo else (), semilla=semilla + i)
        sin_lineas, _ = grilla_sintetica(ALTO, ANCHO, paso_px=50.0, sigma_px=5.0, amplitud=0.0, polvos=[POLVO] if con_polvo else (), semilla=semilla + 100 + i)
        foto = con_lineas.copy()
        foto[:, : int(0.2 * ANCHO)] = sin_lineas[:, : int(0.2 * ANCHO)]
        fotos.append(foto)
    return z_mm, np.array(fotos, dtype=np.float32)


def prueba_nombres_y_proporciones():
    rois = rois_rectangulares((ALTO, ANCHO), 16)
    print(f"  16 ROIs: {list(rois)[:5]} ...")
    assert list(rois)[0] == "[1,1]" and list(rois)[-1] == "[4,4]" and nombre_de_roi(2, 3) in rois
    assert rois["[1,1]"][0].start == 0 and rois["[1,1]"][1].start == 0                      # [1,1] es la de arriba a la izquierda
    assert rois["[2,1]"][0].start == ALTO // 4                                               # la primera cifra es la fila
    for filas, cols in rois.values():
        assert filas.stop - filas.start == ALTO // 4 and cols.stop - cols.start == ANCHO // 4
    assert list(rois_rectangulares((ALTO, ANCHO), 1)) == ["[1,1]"] and rois_rectangulares((ALTO, ANCHO), 1)["[1,1]"] == (slice(0, ALTO), slice(0, ANCHO))
    for malo in (2, 3, 8, 15, 0):
        try:
            lado_de_rois(malo)
        except ValueError as error:
            assert str(malo) in str(error)
        else:
            raise AssertionError(f"n_rois = {malo} debería dar error")


def prueba_michelson():
    valores = np.array([10.0, 50.0, 30.0, 90.0, 20.0])
    assert abs(contraste_de_michelson(valores) - (90 - 10) / (90 + 10)) < 1e-12
    muchos = np.r_[np.full(500, 100.0), [0.0], [255.0]]                  # un píxel muerto y uno saturado
    assert abs(contraste_de_michelson(muchos) - 1.0) < 1e-12                                # los extremos son exactos: no hay percentiles


def prueba_parabola_exacta():
    z_mm = 27.4400 + np.arange(0, 21) * 0.0025
    z_v, y_v, semiancho_um = 27.4663, 0.40, 10.0
    a = 0.5 * y_v / semiancho_um ** 2                                    # vale y_v / 2 a +-semiancho_um del vértice
    c = y_v - a * ((z_mm - z_v) * 1000.0) ** 2
    ajuste = ajustar_parabola(z_mm, np.maximum(c, 0.0))
    print(f"  parábola exacta: z_v = {ajuste.z_vertice_mm:.5f}, y_v = {ajuste.y_vertice:.4f}, ancho = {ajuste.ancho_um:.3f} um, puntos {ajuste.ultimo - ajuste.primero + 1}")
    assert ajuste.valido and abs(ajuste.z_vertice_mm - z_v) < 1e-6 and abs(ajuste.y_vertice - y_v) < 1e-6
    assert abs(ajuste.ancho_um - 2 * semiancho_um) < 1e-3 and ajuste.dentro_del_barrido
    assert abs(ajuste.evaluar(z_v) - y_v) < 1e-6 and abs(ajuste.evaluar(ajuste.z_derecha_mm) - y_v / 2) < 1e-6
    assert ajuste.piso == 0.0 and ajuste.n_puntos_piso == 9                    # lo que está a más de 15 um del vértice vale 0: 5 fotos a la izquierda y 4 a la derecha
    con_ruido = c + np.random.default_rng(1).normal(0, 0.01, c.shape)
    ruidoso = ajustar_parabola(z_mm, np.maximum(con_ruido, 0.0))
    print(f"  con ruido 0.01: z_v = {ruidoso.z_vertice_mm:.5f}, ancho = {ruidoso.ancho_um:.2f} um")
    assert ruidoso.valido and abs(ruidoso.z_vertice_mm - z_v) < 0.0015 and abs(ruidoso.ancho_um / 20.0 - 1) < 0.15


def prueba_parabola_no_valida():
    z_mm = 27.44 + np.arange(0, 12) * 0.0025
    creciente = np.linspace(0.1, 0.5, 12)
    ajuste = ajustar_parabola(z_mm, creciente)
    print(f"  curva creciente: {ajuste.motivo}")
    assert not ajuste.valido and ajuste.motivo == MOTIVO_BORDE and np.isnan(ajuste.ancho_um)
    assert not ajustar_parabola(z_mm, creciente[::-1]).valido


def prueba_ventana_con_vecinos():
    contraste = np.r_[np.full(6, 0.08), [0.08, 0.08, 0.09, 0.10, 0.19, 0.39, 0.37, 0.28, 0.20, 0.18, 0.10], np.full(6, 0.10)]       # el vecino izquierdo del máximo vale menos de la mitad
    z_mm = 27.420 + 0.0025 * np.arange(len(contraste))
    a = ajustar_parabola(z_mm, contraste)
    k = int(np.argmax(contraste))
    print(f"  máximo en {k}; puntos del ajuste {a.primero} a {a.ultimo}; vértice z = {a.z_vertice_mm:.5f} mm (ventana {z_mm[a.primero]:.5f} a {z_mm[a.ultimo]:.5f}); ancho {a.ancho_um:.2f} um")
    assert a.valido and a.primero == k - 1                                 # sin el vecino de la izquierda el vértice saldría de un solo flanco
    assert z_mm[a.primero] <= a.z_vertice_mm <= z_mm[a.ultimo]


def prueba_piso():
    z_mm = 27.4400 + np.arange(0, 21) * 0.0025
    z_v, y_v, piso, semiancho_um = 27.4663, 0.50, 0.10, 10.0
    c = piso + (y_v - piso) * np.maximum(0.0, 1.0 - ((z_mm - z_v) * 1000.0 / semiancho_um) ** 2)      # parábola de 10 um de semiancho sobre un piso de 0.1
    a = ajustar_parabola(z_mm, c)
    print(f"  piso 0.1: valido {a.valido}, piso = {a.piso:.4f} con {a.n_puntos_piso} fotos, y_v = {a.y_vertice:.4f}, ancho = {a.ancho_um:.3f} um")
    assert a.valido and abs(a.piso - piso) < 1e-9 and a.n_puntos_piso == 9 and abs(a.y_vertice - y_v) < 1e-6
    assert abs(a.ancho_um - np.sqrt(2.0) * semiancho_um) < 1e-3                        # vale piso + (y_v - piso) / 2 = 0.3 a +-raíz(2) * 5 um del vértice
    assert abs(a.evaluar(a.z_izquierda_mm) - (piso + 0.5 * (y_v - piso))) < 1e-9 and abs(a.evaluar(a.z_derecha_mm) - 0.3) < 1e-9
    ancho_sin_piso_um = 2.0 * np.sqrt(0.5 * y_v / a.curvatura_por_um2)                 # el que daría medir contra el cero
    assert a.ancho_um < ancho_sin_piso_um and abs(a.ancho_um - ancho_sin_piso_um * np.sqrt(1.0 - piso / y_v)) < 1e-9
    lejos = ajustar_parabola(z_mm, c, distancia_piso_um=20.0)                          # un piso más lejos tiene menos fotos y el mismo valor
    assert lejos.valido and lejos.n_puntos_piso == 5 and abs(lejos.piso - piso) < 1e-9 and abs(lejos.ancho_um - a.ancho_um) < 1e-9
    assert all(abs(z_mm[i] - a.z_vertice_mm) * 1000.0 > 15.0 for i in a.indices_piso)
    con_suelto = c.copy()
    con_suelto[2] = 0.40                                                                # un punto suelto entre las fotos del piso (con el promedio el piso subiría a 0.13): la mediana no lo nota
    suelto = ajustar_parabola(z_mm, con_suelto)
    assert suelto.valido and abs(suelto.piso - piso) < 1e-9 and abs(suelto.ancho_um - a.ancho_um) < 1e-9


def prueba_sin_piso():
    z_mm = 27.4575 + 0.0025 * np.arange(11)                                           # todas las fotos a menos de 15 um del vértice
    z_v, y_v = 27.4700, 0.40
    c = y_v - (0.5 * y_v / 10.0 ** 2) * ((z_mm - z_v) * 1000.0) ** 2
    a = ajustar_parabola(z_mm, c)
    print(f"  sin fotos lejos: {a.motivo}")
    assert not a.valido and a.motivo == MOTIVO_SIN_PISO and np.isnan(a.ancho_um) and a.n_puntos_piso == 0
    assert ajustar_parabola(z_mm, c, distancia_piso_um=5.0).valido                    # con un piso más cerca sí hay fotos para medirlo


def prueba_piso_sobre_el_vertice():
    contraste = np.full(21, 0.39)
    contraste[6:15] = 0.05
    contraste[10] = 0.40                                                              # un pico de una sola foto sobre un hueco: la parábola ajustada queda por debajo del piso
    z_mm = 27.44 + 0.0025 * np.arange(21)
    a = ajustar_parabola(z_mm, contraste)
    print(f"  vértice bajo el piso: {a.motivo}; piso = {a.piso:.3f} con {a.n_puntos_piso} fotos")
    assert not a.valido and a.motivo == MOTIVO_PISO_ALTO and np.isnan(a.ancho_um)
    assert abs(a.piso - 0.39) < 1e-9 and a.n_puntos_piso == 9


def prueba_barrido_completo():
    z_mm, pila = barrido_sintetico()
    resultado = resolucion_axial_por_roi(pila, z_mm, 25)
    descartadas = set(resultado.descartadas)
    print(f"  25 ROIs: descartadas (sin línea) {sorted(descartadas)}; {resultado.n_ajustes} ajustes válidos; "
          f"ancho {resultado.media_um:.2f} ± {resultado.desvio_um:.2f} um; paso de z {resultado.paso_z_um:.2f} um")
    assert descartadas == {nombre_de_roi(i, 1) for i in range(1, 6)}                      # la primera columna no tiene líneas
    assert resultado.n_ajustes >= 18 and abs(resultado.paso_z_um - 2.5) < 1e-6
    z_vertices = np.array([a.z_vertice_mm for a in resultado.ajustes.values() if a.valido])
    print(f"  z del vértice: {1000 * (z_vertices.mean() - Z0_MM):+.2f} um respecto del real, dispersión {1000 * z_vertices.std():.2f} um")
    assert abs(z_vertices.mean() - Z0_MM) < 0.0008 and z_vertices.std() < 0.0008
    assert 8.0 < resultado.media_um < 30.0 and resultado.desvio_um < 0.3 * resultado.media_um
    pisos = np.array([a.piso for a in resultado.ajustes.values() if a.valido])
    print(f"  piso de las ROIs válidas: de {pisos.min():.3f} a {pisos.max():.3f}; fotos por piso: {sorted({a.n_puntos_piso for a in resultado.ajustes.values() if a.valido})}")
    assert np.all(pisos >= 0) and all(a.piso < a.y_vertice and a.n_puntos_piso >= 3 for a in resultado.ajustes.values() if a.valido)


def prueba_polvo_no_cuenta():
    z_mm, pila = barrido_sintetico(con_polvo=True)
    resultado = resolucion_axial_por_roi(pila, z_mm, 4)
    n_la_roi_con_polvo = [n for n in resultado.validas if resultado.rois[n][0].start <= POLVO[0] < resultado.rois[n][0].stop
                          and resultado.rois[n][1].start <= POLVO[1] < resultado.rois[n][1].stop][0]
    contraste = resultado.contraste[n_la_roi_con_polvo]
    print(f"  ROI con polvo {n_la_roi_con_polvo}: contraste entre {contraste.min():.2f} y {contraste.max():.2f} (con el polvo contando sería ~0.95 siempre)")
    assert contraste.max() < 0.7 and contraste.min() < 0.5 * contraste.max()
    assert resultado.polvo[POLVO[0], POLVO[1]]


def prueba_leer_barrido():
    z_mm, pila = barrido_sintetico(mitad_um=10.0)
    with tempfile.TemporaryDirectory() as carpeta:
        for k in (3, 0, 4, 1, 2):                                          # fuera de orden a propósito
            nombre = f"2026-01-01_00-00-0{k} (148.3625, 149.2, {z_mm[k]:.4f}).jpg"
            cv2.imwrite(str(Path(carpeta) / nombre), np.clip(pila[k], 0, 255).astype(np.uint8))
        z_leido, pila_leida = leer_barrido_z(carpeta)
        print(f"  leído: z = {z_leido}")
        assert np.allclose(z_leido, z_mm[:5], atol=1e-9) and pila_leida.shape == (5, ALTO, ANCHO)
        rutas = rutas_de_barrido(carpeta)                                 # la k-ésima ruta es la k-ésima foto de la pila, no la del orden alfabético
        assert [z for z, _ in rutas] == sorted(z for z, _ in rutas) and all(f"{z:.4f}" in ruta.name for z, ruta in rutas)
        assert np.array_equal(cv2.imread(str(rutas[1][1]), cv2.IMREAD_GRAYSCALE), np.clip(pila_leida[1], 0, 255).astype(np.uint8))
        cv2.imwrite(str(Path(carpeta) / "sin coordenadas.jpg"), np.zeros((4, 4), np.uint8))
        try:
            leer_barrido_z(carpeta)
        except ValueError as error:
            assert "coordenadas" in str(error)
        else:
            raise AssertionError("un nombre sin (x, y, z) debería dar error")


PRUEBAS = [prueba_nombres_y_proporciones, prueba_michelson, prueba_parabola_exacta, prueba_parabola_no_valida, prueba_ventana_con_vecinos, prueba_piso, prueba_sin_piso,
           prueba_piso_sobre_el_vertice, prueba_barrido_completo, prueba_polvo_no_cuenta, prueba_leer_barrido]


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
