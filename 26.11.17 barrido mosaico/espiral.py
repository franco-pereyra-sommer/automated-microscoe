# %%

"""
Recorrido en espiral cuadrada y pasos de la grilla de la impresora (helpers del barrido del mosaico).
Carpeta: 26.11.17 barrido mosaico          Inicio: 2026-11-17
Objetivo: dar el orden en que se visitan los tiles del mosaico y llevar los pasos al múltiplo de 12.5 µm que
    puede hacer la impresora.
Módulos base que usa: ninguno (el 0.0125 se lee de la instancia de la impresora y se pasa como parámetro).
Propuestas para la base: ninguna.
Estado: PROBADO (tests/test_barrido_mosaico.py)
"""

import numpy as np


def generar_offsets_espiral(pasos_radiales):
    """
    Lista de (i, j) en espiral cuadrada desde (0, 0), con max(|i|, |j|) <= pasos_radiales.
    Da (2n + 1)^2 celdas sin repetir. i corre sobre x de la impresora (filas de la imagen) y j sobre y.
    """

    if pasos_radiales < 0:
        raise ValueError("pasos_radiales tiene que ser >= 0")

    offsets = [(0, 0)]

    if pasos_radiales == 0:
        return offsets

    i, j = 0, 0
    paso = 1

    while paso <= 2 * pasos_radiales + 2:
        for _ in range(paso):       # derecha
            i += 1
            if max(abs(i), abs(j)) <= pasos_radiales:
                offsets.append((i, j))
        for _ in range(paso):       # arriba
            j += 1
            if max(abs(i), abs(j)) <= pasos_radiales:
                offsets.append((i, j))
        paso += 1
        for _ in range(paso):       # izquierda
            i -= 1
            if max(abs(i), abs(j)) <= pasos_radiales:
                offsets.append((i, j))
        for _ in range(paso):       # abajo
            j -= 1
            if max(abs(i), abs(j)) <= pasos_radiales:
                offsets.append((i, j))
        paso += 1

    return offsets


def a_grilla(valor_mm, resolucion_mm):
    """Múltiplo de 'resolucion_mm' más cercano a 'valor_mm' (la impresora redondea hacia abajo: así no se pierde un paso)."""

    return float(np.round(np.round(valor_mm / resolucion_mm) * resolucion_mm, 6))


def paso_entre_tiles(campo_visual_mm, solape, resolucion_mm):
    """
    Paso entre tiles consecutivos (mm) para que se solapen una fracción 'solape' del campo visual
    (0.5 = la mitad), llevado a la grilla de la impresora. Nunca da 0.
    """

    if not 0 <= solape < 1:
        raise ValueError(f"'solape' tiene que estar en [0, 1), no {solape}")

    paso = a_grilla(campo_visual_mm * (1 - solape), resolucion_mm)

    return max(paso, resolucion_mm)
