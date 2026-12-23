# %%

"""
Utilidades de la foto de la grilla (líneas oscuras paralelas, separadas 10 um, sobre fondo claro) que comparten la
resolución lateral, la resolución axial y los contrastes.

  mascara_de_polvo(): las manchas oscuras fijas del sensor (polvo), que caen en el mismo píxel de todas las fotos.
  orientacion_de_lineas_grados(): ángulo de las líneas respecto del eje de las columnas (tensor de estructura).
  mascara_de_lineas(): los píxeles que pertenecen a una línea oscura (fondo local restado y corte de Otsu).
  rois_rectangulares(), rois_con_linea(): la foto dividida en n_rois regiones iguales ("[fila,columna]") y cuáles tienen líneas.
  extremos_de_intensidad(): máximo y mínimo de un conjunto de píxeles (exactos o por percentil).

Imagen pura: solo numpy y cv2, sin cámara ni impresora (categoría "imagen pura" de REGLAS_CODIGO.txt).
Las imágenes son 2D de niveles de gris; fila = eje x de la impresora, columna = eje y.
"""

import cv2
import numpy as np


FRACCION_POLVO = 0.30            # polvo: píxeles por debajo de esta fracción de la mediana de la foto (las líneas quedan sobre ~0.4)
DILATACION_POLVO_PX = 6          # margen alrededor de cada mancha (su borde es borroso)
SIGMA_SUAVIZADO_PX = 2.0         # suavizado antes de medir gradientes o buscar las líneas
PASO_FONDO_PX = 8                # el fondo local se estima sobre la foto reducida en este factor
VENTANA_FONDO_PX = 601           # lado (impar) de la ventana de la mediana que estima el fondo: mayor que una línea, menor que el campo
FRACCION_MIN_LINEA = 0.05        # una ROI cuenta como "con línea" si al menos esta fracción de sus píxeles es de línea
PERCENTIL_EXTREMOS_PCT = 0.0     # 0 = máximo y mínimo exactos; p > 0 = percentiles p y 100 - p (ignora píxeles aislados)


def mascara_de_polvo(gris, fraccion=FRACCION_POLVO, dilatacion_px=DILATACION_POLVO_PX):
    """Marca las manchas oscuras fijas del sensor: píxeles muy por debajo de la mediana, más un margen alrededor.

    Para una pila de fotos del mismo campo conviene pasar el máximo de la pila (el polvo es oscuro en todas las fotos)."""
    mascara = (gris < fraccion * np.median(gris)).astype(np.uint8)
    nucleo = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilatacion_px + 1, 2 * dilatacion_px + 1))
    return cv2.dilate(mascara, nucleo) > 0


def orientacion_de_lineas_grados(gris, ignorar=None, sigma_px=SIGMA_SUAVIZADO_PX):
    """Ángulo de las líneas respecto del eje de las columnas, en grados (entre -90 y 90), con el tensor de estructura.

    Positivo = la línea baja hacia la derecha (la fila crece con la columna). ignorar: máscara de píxeles que no se cuentan (polvo)."""
    suave = cv2.GaussianBlur(gris.astype(np.float32), (0, 0), sigma_px)
    g_col = cv2.Sobel(suave, cv2.CV_32F, 1, 0, ksize=3).astype(np.float64)
    g_fila = cv2.Sobel(suave, cv2.CV_32F, 0, 1, ksize=3).astype(np.float64)
    peso = np.ones(gris.shape) if ignorar is None else (~ignorar).astype(np.float64)
    j_cc, j_ff, j_cf = (peso * g_col * g_col).sum(), (peso * g_fila * g_fila).sum(), (peso * g_col * g_fila).sum()
    angulo_gradiente = 0.5 * np.arctan2(2.0 * j_cf, j_cc - j_ff)
    angulo = angulo_gradiente + np.pi / 2.0               # la línea es perpendicular al gradiente dominante
    angulo = (angulo + np.pi / 2.0) % np.pi - np.pi / 2.0
    return float(np.degrees(angulo))


def mascara_de_lineas(gris, polvo=None, sigma_px=SIGMA_SUAVIZADO_PX, paso_fondo_px=PASO_FONDO_PX,
                      ventana_fondo_px=VENTANA_FONDO_PX):
    """Píxeles de las líneas oscuras. Devuelve (mascara, umbral).

    Se estima el fondo local con una mediana grande, se mide cuánto baja cada píxel por debajo de él y se corta con el umbral de
    Otsu de esa caída. umbral: la caída (en niveles de gris por debajo del fondo) a partir de la cual un píxel cuenta como línea.
    polvo: máscara de píxeles que no cuentan (ni como línea ni para calcular el umbral)."""
    suave = cv2.GaussianBlur(gris.astype(np.float32), (0, 0), sigma_px)
    chica = cv2.resize(np.clip(suave, 0, 255).astype(np.uint8), None, fx=1.0 / paso_fondo_px, fy=1.0 / paso_fondo_px,
                       interpolation=cv2.INTER_AREA)
    lado = int(ventana_fondo_px / paso_fondo_px) | 1
    mitad = lado // 2          # se refleja la foto en los bordes: replicando el último píxel una línea en el borde se tomaría por fondo
    reflejada = cv2.copyMakeBorder(chica, mitad, mitad, mitad, mitad, cv2.BORDER_REFLECT_101)
    fondo_chico = cv2.medianBlur(reflejada, lado)[mitad:-mitad, mitad:-mitad]
    fondo = cv2.resize(fondo_chico, (gris.shape[1], gris.shape[0]), interpolation=cv2.INTER_LINEAR)
    caida = np.clip(fondo.astype(np.float32) - suave, 0, 255)
    if polvo is not None:
        caida[polvo] = 0
    umbral, _ = cv2.threshold(caida.astype(np.uint8), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mascara = caida > umbral
    if polvo is not None:
        mascara &= ~polvo
    return mascara, float(umbral)


def extremos_de_intensidad(valores, percentil_pct=PERCENTIL_EXTREMOS_PCT):
    """(mínimo, máximo) de un conjunto de píxeles. Con percentil_pct > 0 son los percentiles p y 100 - p (ignoran píxeles aislados)."""
    if percentil_pct > 0:
        minimo, maximo = np.percentile(valores, [percentil_pct, 100.0 - percentil_pct])
        return float(minimo), float(maximo)
    return float(valores.min()), float(valores.max())


def lado_de_rois(n_rois):
    """Cantidad de ROIs por lado para n_rois en total; n_rois tiene que ser un cuadrado perfecto (1, 4, 9, 16, 25, ...)."""
    lado = int(round(np.sqrt(n_rois)))
    if lado < 1 or lado * lado != n_rois:
        raise ValueError(f"n_rois = {n_rois} no es válido: tiene que ser un cuadrado perfecto (1, 4, 9, 16, 25, ...).")
    return lado


def nombre_de_roi(fila, columna):
    """Nombre de una ROI, "[fila,columna]" contando desde 1 y con [1,1] arriba a la izquierda."""
    return f"[{fila},{columna}]"


def rois_rectangulares(forma, n_rois):
    """Divide la foto (alto, ancho) en n_rois rectángulos iguales con su proporción. Devuelve {nombre: (slice de filas, slice de columnas)}."""
    lado = lado_de_rois(n_rois)
    alto, ancho = forma
    bordes_filas = np.rint(np.linspace(0, alto, lado + 1)).astype(int)
    bordes_cols = np.rint(np.linspace(0, ancho, lado + 1)).astype(int)
    return {nombre_de_roi(i + 1, j + 1): (slice(bordes_filas[i], bordes_filas[i + 1]), slice(bordes_cols[j], bordes_cols[j + 1]))
            for i in range(lado) for j in range(lado)}


def rois_con_linea(rois, mascara_lineas, fraccion_minima=FRACCION_MIN_LINEA):
    """Qué ROIs contienen alguna línea de la grilla. Devuelve (nombres de las que tienen, {nombre: fracción de píxeles de línea})."""
    fracciones = {nombre: float(mascara_lineas[filas, cols].mean()) for nombre, (filas, cols) in rois.items()}
    return [nombre for nombre, f in fracciones.items() if f >= fraccion_minima], fracciones


# %%
