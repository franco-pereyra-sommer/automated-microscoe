# %%

"""
Pruebas de repetibilidad.py con fotos sintéticas: textura suave con un objeto en forma de medialuna, desplazada un valor conocido
(con parte sub-píxel) de la foto A a la B, con polvo del sensor fijo en los mismos píxeles y círculos rojos "dibujados a mano" algo corridos.

Correr:  python test_repetibilidad.py     (desde esta carpeta, o con pixi run python ...)
Que pase no reemplaza mirar las fotos reales: la textura sintética no tiene desenfoque ni cambios de iluminación entre fotos.
"""

import cv2
import numpy as np

from grilla_imagen import mascara_de_polvo
from repetibilidad import (
    CORRELACION_MINIMA,
    FRACCION_MAX_SEGUNDO_PICO,
    desplazamiento_por_correlacion,
    detectar_circulo_marcado,
    medir_repetibilidad,
)


ALTO, ANCHO = 720, 960
ORIGEN_A = (400, 250)                      # (columna, fila) de la base donde empieza la foto A
OBJETO_EN_BASE = (650, 630)                # (columna, fila) del centro de la medialuna en la base: queda en (250, 380) de la foto A
DESPLAZAMIENTO = (321.4, -87.3)            # (columnas, filas) que se mueve el contenido de A a B
POLVOS = [(290, 400, 9), (700, 100, 9)]    # (columna, fila, radio): fijos en los mismos píxeles de las dos fotos; el primero cae dentro de la plantilla
ERROR_CIRCULO_A, ERROR_CIRCULO_B = (5, -4), (-3, 6)    # lo que se aparta del objeto el círculo dibujado a mano
RADIO_CIRCULO_A, RADIO_CIRCULO_B = 80, 90
UM_POR_PX = 0.05


def base_sintetica(semilla=0):
    """Textura suave con una medialuna brillante en OBJETO_EN_BASE."""
    rng = np.random.default_rng(semilla)
    base = np.full((1300, 2200), 120.0, dtype=np.float32)
    for sigma, amplitud in ((40, 30.0), (12, 18.0), (4, 8.0)):
        ruido = cv2.GaussianBlur(rng.normal(0, 1, base.shape).astype(np.float32), (0, 0), sigma)
        base += amplitud * ruido / ruido.std()
    filas, cols = np.mgrid[0:base.shape[0], 0:base.shape[1]]
    cx, cy = OBJETO_EN_BASE
    medialuna = ((cols - cx) ** 2 + (filas - cy) ** 2 <= 45 ** 2) & ~((cols - cx - 14) ** 2 + (filas - cy + 6) ** 2 <= 38 ** 2)
    base[medialuna] = 215.0
    return base


def recorte(base, origen, semilla):
    """Foto de ALTO x ANCHO que empieza en origen = (columna, fila) de la base (con parte sub-píxel), con polvo fijo y ruido. Devuelve gris uint8."""
    traslacion = np.float32([[1, 0, origen[0]], [0, 1, origen[1]]])
    foto = cv2.warpAffine(base, traslacion, (ANCHO, ALTO), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP)
    filas, cols = np.mgrid[0:ALTO, 0:ANCHO]
    for col, fila, radio in POLVOS:
        foto[(cols - col) ** 2 + (filas - fila) ** 2 <= radio ** 2] = 6.0
    foto += np.random.default_rng(semilla).normal(0, 2.0, foto.shape).astype(np.float32)
    return np.clip(np.rint(foto), 0, 255).astype(np.uint8)


def par_de_fotos():
    """Devuelve (gris A, gris B, A BGR, B BGR, marcada A, marcada B, (col, fila) del objeto en A, id. en B)."""
    base = base_sintetica()
    gris_a = recorte(base, ORIGEN_A, 1)
    gris_b = recorte(base, (ORIGEN_A[0] - DESPLAZAMIENTO[0], ORIGEN_A[1] - DESPLAZAMIENTO[1]), 2)
    bgr_a, bgr_b = cv2.cvtColor(gris_a, cv2.COLOR_GRAY2BGR), cv2.cvtColor(gris_b, cv2.COLOR_GRAY2BGR)
    objeto_a = (OBJETO_EN_BASE[0] - ORIGEN_A[0], OBJETO_EN_BASE[1] - ORIGEN_A[1])
    objeto_b = (objeto_a[0] + DESPLAZAMIENTO[0], objeto_a[1] + DESPLAZAMIENTO[1])
    marcadas = []
    for bgr, objeto, error, radio in ((bgr_a, objeto_a, ERROR_CIRCULO_A, RADIO_CIRCULO_A), (bgr_b, objeto_b, ERROR_CIRCULO_B, RADIO_CIRCULO_B)):
        marcada = bgr.copy()
        cv2.circle(marcada, (int(round(objeto[0] + error[0])), int(round(objeto[1] + error[1]))), radio, (0, 0, 255), 5, cv2.LINE_AA)
        cv2.putText(marcada, "X= 144.275  Y= 146.675", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2, cv2.LINE_AA)
        cv2.putText(marcada, "2026-11-25_11-02-13", (ANCHO - 330, ALTO - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2, cv2.LINE_AA)
        marcadas.append(marcada)
    return gris_a, gris_b, bgr_a, bgr_b, marcadas[0], marcadas[1], objeto_a, objeto_b


def prueba_circulo_marcado():
    _, _, bgr_a, bgr_b, marcada_a, marcada_b, objeto_a, objeto_b = par_de_fotos()
    for nombre, marcada, original, objeto, error, radio in (("A", marcada_a, bgr_a, objeto_a, ERROR_CIRCULO_A, RADIO_CIRCULO_A),
                                                              ("B", marcada_b, bgr_b, objeto_b, ERROR_CIRCULO_B, RADIO_CIRCULO_B)):
        circulo = detectar_circulo_marcado(marcada, original)
        real = (objeto[0] + error[0], objeto[1] + error[1])
        print(f"  {nombre}: centro ({circulo.centro_col_px:.2f}, {circulo.centro_fila_px:.2f}) contra ({real[0]:.2f}, {real[1]:.2f}), "
              f"radio {circulo.radio_px:.2f} contra {radio}, rms {circulo.rms_radial_px:.2f} px")
        assert abs(circulo.centro_col_px - real[0]) < 1.0 and abs(circulo.centro_fila_px - real[1]) < 1.0
        assert abs(circulo.radio_px - radio) < 2.0                   # el texto rojo no se confunde con el círculo


def prueba_correlacion_subpixel():
    gris_a, gris_b, _, _, _, _, objeto_a, _ = par_de_fotos()
    polvo = mascara_de_polvo(np.maximum(gris_a, gris_b))
    c = desplazamiento_por_correlacion(gris_a, gris_b, objeto_a, 80, polvo)
    print(f"  desplazamiento medido ({c.d_col_px:.2f}, {c.d_fila_px:.2f}) contra ({DESPLAZAMIENTO[0]}, {DESPLAZAMIENTO[1]}); pico {c.pico:.3f}, segundo pico {c.segundo_pico:.3f}")
    assert abs(c.d_col_px - DESPLAZAMIENTO[0]) < 0.3 and abs(c.d_fila_px - DESPLAZAMIENTO[1]) < 0.3
    assert c.pico > 0.9 and c.segundo_pico < FRACCION_MAX_SEGUNDO_PICO * c.pico


def prueba_polvo_fijo():
    gris_a, gris_b, _, _, _, _, objeto_a, _ = par_de_fotos()
    polvo = mascara_de_polvo(np.maximum(gris_a, gris_b))
    con = desplazamiento_por_correlacion(gris_a, gris_b, objeto_a, 80, polvo)
    sin = desplazamiento_por_correlacion(gris_a, gris_b, objeto_a, 80, np.zeros_like(polvo))
    print(f"  polvo tapado: pico {con.pico:.3f}; sin tapar: pico {sin.pico:.3f}, error {np.hypot(sin.d_col_px - DESPLAZAMIENTO[0], sin.d_fila_px - DESPLAZAMIENTO[1]):.2f} px")
    assert polvo.sum() > 0 and con.pico > sin.pico                  # la mancha fija dentro de la plantilla le resta correlación si no se tapa


def prueba_medir_y_convenciones():
    _, _, bgr_a, bgr_b, marcada_a, marcada_b, _, _ = par_de_fotos()
    r = medir_repetibilidad(bgr_a, bgr_b, marcada_a, marcada_b, UM_POR_PX)
    esperado_dx, esperado_dy = -DESPLAZAMIENTO[1] * UM_POR_PX, -DESPLAZAMIENTO[0] * UM_POR_PX
    print(f"  campo: dx = {r.campo_dx_um:+.3f} um (esperado {esperado_dx:+.3f}), dy = {r.campo_dy_um:+.3f} um (esperado {esperado_dy:+.3f}), módulo {r.modulo_um:.3f} um; "
          f"círculos: {r.modulo_circulos_um:.3f} um, diferencia {r.diferencia_circulos_px:.1f} px; avisos: {r.avisos()}")
    assert abs(r.campo_dx_um - esperado_dx) < 0.02 and abs(r.campo_dy_um - esperado_dy) < 0.02
    assert abs(r.modulo_um - np.hypot(esperado_dx, esperado_dy)) < 0.02
    esperado_diferencia = np.hypot(ERROR_CIRCULO_B[0] - ERROR_CIRCULO_A[0], ERROR_CIRCULO_B[1] - ERROR_CIRCULO_A[1])      # los círculos arrastran el error de dibujo
    assert abs(r.diferencia_circulos_px - esperado_diferencia) < 1.5 and r.avisos() == []
    marca_en_b = r.objeto_en_b_px                      # la marca de A corrida lo que dice la correlación
    assert abs(marca_en_b[0] - (OBJETO_EN_BASE[0] - ORIGEN_A[0] + ERROR_CIRCULO_A[0] + DESPLAZAMIENTO[0])) < 1.0
    assert abs(marca_en_b[1] - (OBJETO_EN_BASE[1] - ORIGEN_A[1] + ERROR_CIRCULO_A[1] + DESPLAZAMIENTO[1])) < 1.0


def prueba_avisos():
    _, _, bgr_a, bgr_b, marcada_a, marcada_b, _, _ = par_de_fotos()
    ruido = np.random.default_rng(7).integers(0, 255, bgr_b.shape, dtype=np.uint8)           # una foto B que no se parece a la A
    marcada_ruido = ruido.copy()
    cv2.circle(marcada_ruido, (500, 300), 80, (0, 0, 255), 5)
    r = medir_repetibilidad(bgr_a, ruido, marcada_a, marcada_ruido, UM_POR_PX)
    print(f"  foto B sin relación: pico {r.correlacion.pico:.2f} (mínimo {CORRELACION_MINIMA}); avisos: {len(r.avisos())}")
    assert r.correlacion.pico < CORRELACION_MINIMA and len(r.avisos()) >= 1


def prueba_errores():
    _, _, bgr_a, bgr_b, marcada_a, _, objeto_a, _ = par_de_fotos()
    for descripcion, llamada in (
        ("sin marca roja", lambda: detectar_circulo_marcado(bgr_a, bgr_a)),
        ("tamaños distintos", lambda: detectar_circulo_marcado(marcada_a[:100], bgr_a)),
        ("fotos de distinto tamaño", lambda: medir_repetibilidad(bgr_a, bgr_b[:100], marcada_a, marcada_a, UM_POR_PX)),
        ("plantilla fuera de la foto", lambda: desplazamiento_por_correlacion(bgr_a[..., 0], bgr_b[..., 0], objeto_a, 500, np.zeros(bgr_a.shape[:2], dtype=bool))),
    ):
        try:
            llamada()
        except ValueError as error:
            print(f"  {descripcion}: ValueError ({str(error)[:70]}...)")
        else:
            raise AssertionError(f"{descripcion} debería dar ValueError")


PRUEBAS = [prueba_circulo_marcado, prueba_correlacion_subpixel, prueba_polvo_fijo, prueba_medir_y_convenciones, prueba_avisos, prueba_errores]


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
