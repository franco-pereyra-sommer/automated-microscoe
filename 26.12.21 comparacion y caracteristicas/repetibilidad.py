# %%

"""
Repetibilidad en x-y: cuánto se corrió el campo visual entre dos fotos pedidas a la misma posición de la impresora pero tomadas en
momentos distintos (por ejemplo, con dos horas de diferencia).

Las dos fotos ven el mismo objeto de referencia de la muestra; en las "fotos marcadas" está encerrado en un círculo rojo dibujado a mano.

  1. detectar_circulo_marcado(): en cada foto marcada se buscan los píxeles rojos que no están en la foto original (el círculo y el texto),
     se toma la componente conexa más grande (el círculo) y se le ajusta un círculo por cuadrados mínimos (Kåsa). Da dónde está el
     objeto en cada foto según lo marcado a mano.
  2. desplazamiento_por_correlacion(): de la foto A se recorta una plantilla alrededor del objeto y se la busca en toda la foto B con
     correlación normalizada (ZNCC); el pico, afinado a sub-píxel con una parábola, da cuánto se movió el objeto en la imagen. Antes se
     tapa el polvo del sensor (manchas que están en el mismo píxel en las dos fotos): sin eso la correlación tira hacia desplazamiento cero.
     Es el desplazamiento que se informa; el de los círculos queda como control.
  3. El centro de la imagen se movió lo mismo que el contenido pero al revés. Con la convención de ejes de la base (las filas son el eje x
     de la impresora y las columnas el y; un objeto debajo del centro se centra moviendo +x y uno a la derecha moviendo +y):
         desplazamiento del campo:  dx = -d_fila * um_por_px,   dy = -d_col * um_por_px.
     Se supone la escala igual en filas y columnas (la grilla solo la mide perpendicular a sus líneas) y la cámara sin girar
     respecto de los ejes de la impresora.

Si las dos fotos tienen z distintas cambia el foco; en x-y eso solo mueve el objeto si el eje óptico está inclinado respecto de z.

Imagen pura: sin cámara ni impresora. Fotos BGR (3D) o de niveles de gris (2D) como arrays de numpy.
"""

from dataclasses import dataclass

import cv2
import numpy as np

from grilla_imagen import mascara_de_polvo
from resolucion_contraste import canal_de_trabajo


UMBRAL_DIFERENCIA_MARCA = 60          # un píxel es de la marca si la foto marcada difiere de la original en más que esto (niveles, en algún canal)...
ROJO_MINIMO_MARCA = 80                # ...y su canal R supera a los otros dos en más que esto
MAX_RMS_CIRCULO_SOBRE_RADIO = 0.2     # si el círculo ajustado se aparta más que esto de la marca (rms / radio), la marca no es un círculo
FACTOR_SEMILADO_PLANTILLA = 1.0       # mitad del lado de la plantilla, en radios del círculo marcado en la foto A
SIGMA_SUAVIZADO_PX = 2.0              # suavizado de las dos fotos antes de correlacionar (ruido JPEG y diferencia de foco)
RADIO_TAPADO_POLVO_PX = 7             # radio con que cv2.inpaint rellena el polvo
RADIO_EXCLUSION_SEGUNDO_PICO_PX = 150
CORRELACION_MINIMA = 0.5              # por debajo de este pico de ZNCC se avisa que el emparejamiento no es confiable
FRACCION_MAX_SEGUNDO_PICO = 0.8       # si el segundo pico llega a esta fracción del primero, el emparejamiento es ambiguo
TOLERANCIA_CIRCULOS_PX = 40.0         # aviso si la correlación y los círculos marcados difieren más que esto (~1.7 um con 0.043 um/px)


@dataclass(frozen=True)
class CirculoMarcado:
    """Círculo ajustado a la marca roja de una foto. Posiciones en píxeles de la foto (columna hacia la derecha, fila hacia abajo)."""
    centro_col_px: float
    centro_fila_px: float
    radio_px: float
    rms_radial_px: float
    n_pixeles: int


@dataclass(frozen=True)
class Correlacion:
    """Cuánto se movió el objeto de la foto A a la B según la correlación normalizada."""
    d_col_px: float
    d_fila_px: float
    pico: float
    segundo_pico: float
    semilado_plantilla_px: int


@dataclass(frozen=True)
class ResultadoRepetibilidad:
    """Desplazamiento entre dos fotos: contenido (en la imagen) y campo visual (en los ejes de la impresora)."""
    um_por_px: float
    forma: tuple
    circulo_a: CirculoMarcado
    circulo_b: CirculoMarcado
    correlacion: Correlacion

    @property
    def d_col_px(self):
        """Cuánto se movió el contenido en columnas (+ = hacia la derecha), según la correlación."""
        return self.correlacion.d_col_px

    @property
    def d_fila_px(self):
        """Cuánto se movió el contenido en filas (+ = hacia abajo), según la correlación."""
        return self.correlacion.d_fila_px

    @property
    def d_col_circulos_px(self):
        return self.circulo_b.centro_col_px - self.circulo_a.centro_col_px

    @property
    def d_fila_circulos_px(self):
        return self.circulo_b.centro_fila_px - self.circulo_a.centro_fila_px

    @property
    def diferencia_circulos_px(self):
        """Distancia entre el desplazamiento por correlación y el de los círculos marcados."""
        return float(np.hypot(self.d_col_px - self.d_col_circulos_px, self.d_fila_px - self.d_fila_circulos_px))

    @property
    def campo_dx_um(self):
        """Desplazamiento del campo visual en el eje x de la impresora (filas), en um."""
        return -self.d_fila_px * self.um_por_px

    @property
    def campo_dy_um(self):
        """Desplazamiento del campo visual en el eje y de la impresora (columnas), en um."""
        return -self.d_col_px * self.um_por_px

    @property
    def modulo_um(self):
        return float(np.hypot(self.campo_dx_um, self.campo_dy_um))

    @property
    def modulo_circulos_um(self):
        return float(np.hypot(self.d_col_circulos_px, self.d_fila_circulos_px) * self.um_por_px)

    @property
    def objeto_en_b_px(self):
        """(columna, fila) del objeto en la foto B según la correlación."""
        return self.circulo_a.centro_col_px + self.d_col_px, self.circulo_a.centro_fila_px + self.d_fila_px

    def avisos(self):
        """Lista de textos con lo que hace dudar de la medición (vacía si no hay nada)."""
        avisos = []
        c = self.correlacion
        if c.pico < CORRELACION_MINIMA:
            avisos.append(f"el pico de correlación es bajo ({c.pico:.2f} < {CORRELACION_MINIMA}): el emparejamiento no es confiable")
        if c.segundo_pico >= FRACCION_MAX_SEGUNDO_PICO * c.pico:
            avisos.append(f"hay un segundo pico de correlación casi tan alto ({c.segundo_pico:.2f} contra {c.pico:.2f}): emparejamiento ambiguo")
        if self.diferencia_circulos_px > TOLERANCIA_CIRCULOS_PX:
            avisos.append(f"la correlación y los círculos marcados difieren {self.diferencia_circulos_px:.0f} px (más de {TOLERANCIA_CIRCULOS_PX:.0f})")
        return avisos


def _ajustar_circulo(cols, filas):
    """Círculo por cuadrados mínimos algebraicos (Kåsa) a los puntos (cols, filas). Devuelve (centro_col, centro_fila, radio, rms radial)."""
    cols, filas = np.asarray(cols, dtype=float), np.asarray(filas, dtype=float)
    sistema = np.column_stack([cols, filas, np.ones_like(cols)])
    (a, b, c), *_ = np.linalg.lstsq(sistema, cols ** 2 + filas ** 2, rcond=None)
    centro_col, centro_fila = a / 2.0, b / 2.0
    radio = float(np.sqrt(c + centro_col ** 2 + centro_fila ** 2))
    rms = float(np.sqrt(np.mean((np.hypot(cols - centro_col, filas - centro_fila) - radio) ** 2)))
    return float(centro_col), float(centro_fila), radio, rms


def detectar_circulo_marcado(marcada_bgr, original_bgr, umbral_diferencia=UMBRAL_DIFERENCIA_MARCA, rojo_minimo=ROJO_MINIMO_MARCA,
                             max_rms_sobre_radio=MAX_RMS_CIRCULO_SOBRE_RADIO):
    """Círculo rojo dibujado sobre una foto: lo que cambió entre la original y la marcada y es rojo, componente más grande. Devuelve un CirculoMarcado."""
    if marcada_bgr.shape != original_bgr.shape or marcada_bgr.ndim != 3:
        raise ValueError(f"la foto marcada y la original tienen que ser BGR del mismo tamaño ({marcada_bgr.shape} contra {original_bgr.shape})")
    marcada, original = marcada_bgr.astype(np.int16), original_bgr.astype(np.int16)
    cambio = np.abs(marcada - original).max(axis=2) > umbral_diferencia
    rojo = (marcada[..., 2] - np.maximum(marcada[..., 0], marcada[..., 1])) > rojo_minimo
    n_componentes, etiquetas, estadisticas, _ = cv2.connectedComponentsWithStats((cambio & rojo).astype(np.uint8), connectivity=8)
    if n_componentes < 2:
        raise ValueError("no hay ninguna marca roja en la foto marcada (que no esté en la original)")
    lado = np.maximum(estadisticas[1:, cv2.CC_STAT_WIDTH], estadisticas[1:, cv2.CC_STAT_HEIGHT])
    filas, cols = np.nonzero(etiquetas == 1 + int(np.argmax(lado)))
    centro_col, centro_fila, radio, rms = _ajustar_circulo(cols, filas)
    if rms > max_rms_sobre_radio * radio:
        raise ValueError(f"la marca roja más grande no parece un círculo (rms radial {rms:.1f} px sobre un radio de {radio:.1f} px)")
    return CirculoMarcado(centro_col, centro_fila, radio, rms, int(cols.size))


def _preparar_para_correlacion(gris, polvo, sigma_px=SIGMA_SUAVIZADO_PX, radio_tapado_px=RADIO_TAPADO_POLVO_PX):
    """Foto en float32 con el polvo tapado (cv2.inpaint) y suavizada, lista para correlacionar."""
    gris8 = np.clip(np.rint(gris), 0, 255).astype(np.uint8)
    tapada = cv2.inpaint(gris8, polvo.astype(np.uint8) * 255, radio_tapado_px, cv2.INPAINT_TELEA)
    return cv2.GaussianBlur(tapada.astype(np.float32), (0, 0), sigma_px)


def _desvio_del_vertice(a, b, c):
    """Posición del vértice de la parábola que pasa por (-1, a), (0, b), (1, c), respecto del punto central."""
    denominador = a - 2.0 * b + c
    return 0.0 if denominador == 0 else 0.5 * (a - c) / denominador


def desplazamiento_por_correlacion(gris_a, gris_b, centro_a_px, semilado_px, polvo, sigma_px=SIGMA_SUAVIZADO_PX,
                                   radio_tapado_px=RADIO_TAPADO_POLVO_PX, radio_exclusion_px=RADIO_EXCLUSION_SEGUNDO_PICO_PX):
    """Cuánto se movió el objeto centrado en centro_a_px = (columna, fila) de la foto A hasta la B (ZNCC con plantilla de lado 2 * semilado_px). Devuelve una Correlacion."""
    alto, ancho = gris_a.shape
    x0, y0 = int(round(centro_a_px[0])) - semilado_px, int(round(centro_a_px[1])) - semilado_px
    if x0 < 0 or y0 < 0 or x0 + 2 * semilado_px > ancho or y0 + 2 * semilado_px > alto:
        raise ValueError(f"la plantilla de {2 * semilado_px} px alrededor de {centro_a_px} se sale de la foto A ({ancho} x {alto} px)")
    foto_a = _preparar_para_correlacion(gris_a, polvo, sigma_px, radio_tapado_px)
    foto_b = _preparar_para_correlacion(gris_b, polvo, sigma_px, radio_tapado_px)
    mapa = cv2.matchTemplate(foto_b, foto_a[y0:y0 + 2 * semilado_px, x0:x0 + 2 * semilado_px], cv2.TM_CCOEFF_NORMED)
    _, pico, _, (col, fila) = cv2.minMaxLoc(mapa)
    sin_el_pico = mapa.copy()
    cv2.circle(sin_el_pico, (col, fila), radio_exclusion_px, -1.0, -1)
    segundo_pico = float(cv2.minMaxLoc(sin_el_pico)[1])
    d_col = col + (_desvio_del_vertice(mapa[fila, col - 1], mapa[fila, col], mapa[fila, col + 1]) if 0 < col < mapa.shape[1] - 1 else 0.0)
    d_fila = fila + (_desvio_del_vertice(mapa[fila - 1, col], mapa[fila, col], mapa[fila + 1, col]) if 0 < fila < mapa.shape[0] - 1 else 0.0)
    return Correlacion(float(d_col - x0), float(d_fila - y0), float(pico), segundo_pico, int(semilado_px))


def medir_repetibilidad(foto_a_bgr, foto_b_bgr, marcada_a_bgr, marcada_b_bgr, um_por_px, canal="gris",
                        factor_semilado_plantilla=FACTOR_SEMILADO_PLANTILLA):
    """Desplazamiento del campo entre dos fotos de la misma posición pedida, con el objeto marcado en las fotos marcadas. Devuelve un ResultadoRepetibilidad."""
    if foto_a_bgr.shape != foto_b_bgr.shape:
        raise ValueError(f"las dos fotos tienen que ser del mismo tamaño ({foto_a_bgr.shape} contra {foto_b_bgr.shape})")
    gris_a, gris_b = canal_de_trabajo(foto_a_bgr, canal), canal_de_trabajo(foto_b_bgr, canal)
    circulo_a = detectar_circulo_marcado(marcada_a_bgr, foto_a_bgr)
    circulo_b = detectar_circulo_marcado(marcada_b_bgr, foto_b_bgr)
    polvo = mascara_de_polvo(np.maximum(gris_a, gris_b))
    correlacion = desplazamiento_por_correlacion(gris_a, gris_b, (circulo_a.centro_col_px, circulo_a.centro_fila_px),
                                                 int(round(factor_semilado_plantilla * circulo_a.radio_px)), polvo)
    return ResultadoRepetibilidad(um_por_px, gris_a.shape, circulo_a, circulo_b, correlacion)


# %%
