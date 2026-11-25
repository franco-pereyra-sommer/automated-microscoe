# %%

"""
Campo común de dos sistemas ópticos: qué glóbulo de una foto es cuál de la otra.

El micro construido ve una región más chica que el micro de mesa (el campo del construido está dentro del
de la mesa). Con el rectángulo que marca ese campo en la foto de la mesa (ImageJ) se pasan los glóbulos de una
foto a las coordenadas de la otra, se los empareja con el vecino más cercano (asignación óptima, un glóbulo
con uno solo) y se refina con un ajuste de semejanza (escala, rotación, traslación) hecho con los propios
pares. Del ajuste sale, de paso, cuántos píxeles de B hay por píxel de A: si se conoce la escala (um/px) de A
da la de B sin necesitar una grilla (calibración cruzada).

Supone que las dos fotos tienen la misma orientación salvo una rotación chica (nada de espejos ni giros de 90
grados): si no es así los residuos del ajuste salen grandes y se avisa.
Sin cámara ni impresora ni módulos del proyecto (categoría "imagen pura" de REGLAS_CODIGO.txt).
Las coordenadas son (x = columna, y = fila) en píxeles, con el origen en el borde de la imagen (el centro del
primer píxel está en 0.5), que es lo que da ImageJ: para pasar de índice de numpy se suma 0.5.
"""

import csv
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment


# Un rectángulo de ImageJ no rotado cumple diagonal = raíz(ancho^2 + alto^2) con esta tolerancia relativa.
TOLERANCIA_DIAGONAL_REL = 0.02
# Hasta cuántas pasadas de (asignar, ajustar) antes de rendirse.
MAX_ITERACIONES = 10
# Un par con residuo mayor que esta fracción del lado menor de B es sospechoso.
RESIDUO_SOSPECHOSO_REL = 0.04


@dataclass(frozen=True)
class RectanguloImageJ:
    """Rectángulo marcado en ImageJ, en píxeles de la foto donde se lo marcó (coordenadas de borde de píxel)."""
    x0_px: float
    y0_px: float
    ancho_px: float
    alto_px: float

    @property
    def centro_px(self):
        return self.x0_px + self.ancho_px / 2.0, self.y0_px + self.alto_px / 2.0


@dataclass
class Emparejamiento:
    """Resultado de emparejar glóbulos de la foto A con los de la foto B.

    pares: lista de (i_a, i_b), posiciones 0-based en las listas de centros que se pasaron.
    escala_b_por_a: píxeles de B por píxel de A (y su error por jackknife, nan si hay menos de 4 pares)."""
    pares: list
    residuos_b_px: np.ndarray
    escala_b_por_a: float
    error_escala_b_por_a: float
    rotacion_grados: float
    sin_par_a: list = field(default_factory=list)
    sin_par_b: list = field(default_factory=list)
    advertencias: list = field(default_factory=list)


def leer_rectangulo_imagej(ruta_csv, px_por_unidad=1.0, lado_largo_horizontal=True):
    """Lee el CSV de ImageJ de un rectángulo (sin rotar) y devuelve un RectanguloImageJ en píxeles.

    Usa X, Y (centro), Area y MinFeret (lado corto): el lado largo es Area / MinFeret. Si el CSV no es de un
    rectángulo (la diagonal, Feret, no cierra con los lados) levanta ValueError. px_por_unidad: píxeles por
    unidad del CSV (96 si el TIFF trae 96 dpi y ImageJ midió en pulgadas, como el de la mesa)."""
    with open(ruta_csv, newline="", encoding="utf-8-sig") as f:
        filas = list(csv.DictReader(f))
    if not filas:
        raise ValueError(f"el CSV {ruta_csv} no tiene filas.")
    fila = filas[0]
    try:
        centro_x, centro_y = float(fila["X"]), float(fila["Y"])
        area, lado_corto, diagonal = float(fila["Area"]), float(fila["MinFeret"]), float(fila["Feret"])
    except KeyError as error:
        raise ValueError(f"al CSV del rectángulo le falta la columna {error}: se necesitan X, Y, Area, MinFeret y Feret.") from error
    lado_largo = area / lado_corto
    if abs(np.hypot(lado_largo, lado_corto) - diagonal) > TOLERANCIA_DIAGONAL_REL * diagonal:
        raise ValueError("el CSV no parece de un rectángulo sin rotar (la diagonal no cierra con los lados).")
    ancho, alto = (lado_largo, lado_corto) if lado_largo_horizontal else (lado_corto, lado_largo)
    ancho_px, alto_px = ancho * px_por_unidad, alto * px_por_unidad
    return RectanguloImageJ(centro_x * px_por_unidad - ancho_px / 2.0, centro_y * px_por_unidad - alto_px / 2.0, ancho_px, alto_px)


def _ajuste_semejanza(puntos_a, puntos_b):
    """Mínimos cuadrados de z_b = a z_a + b con z = x + iy. Devuelve (a, b); |a| es la escala y arg(a) la rotación."""
    z_a, z_b = puntos_a @ [1, 1j], puntos_b @ [1, 1j]
    media_a, media_b = z_a.mean(), z_b.mean()
    a = np.vdot(z_a - media_a, z_b - media_b) / np.vdot(z_a - media_a, z_a - media_a)
    return a, media_b - a * media_a


def _asignar(llevados_a_b, centros_b, distancia_maxima):
    """Asignación óptima uno a uno entre glóbulos de A (ya llevados a B) y de B; descarta pares más lejos que distancia_maxima."""
    costo = np.hypot(llevados_a_b[:, None, 0] - centros_b[None, :, 0], llevados_a_b[:, None, 1] - centros_b[None, :, 1])
    filas, columnas = linear_sum_assignment(costo)
    return [(int(i), int(j)) for i, j in zip(filas, columnas) if costo[i, j] <= distancia_maxima]


def emparejar_globulos(centros_a_px, centros_b_px, rectangulo_en_a, forma_b_px):
    """Empareja los glóbulos de la foto A con los de la foto B y devuelve un Emparejamiento.

    centros_a_px, centros_b_px: arrays (n, 2) con (x, y) en píxeles (coordenadas de borde de píxel).
    rectangulo_en_a: RectanguloImageJ con el campo de B dentro de la foto A.
    forma_b_px: (ancho, alto) de la foto B en píxeles.
    Levanta ValueError si no se puede formar ningún par."""
    centros_a = np.asarray(centros_a_px, dtype=float).reshape(-1, 2)
    centros_b = np.asarray(centros_b_px, dtype=float).reshape(-1, 2)
    if len(centros_a) == 0 or len(centros_b) == 0:
        raise ValueError("hace falta al menos un glóbulo en cada foto.")
    ancho_b, alto_b = forma_b_px
    lado_menor_b = min(ancho_b, alto_b)
    advertencias = []

    # modelo inicial: el rectángulo del campo de B dentro de A se estira a toda la foto B, sin rotación
    escala_inicial = np.sqrt((ancho_b / rectangulo_en_a.ancho_px) * (alto_b / rectangulo_en_a.alto_px))
    cx, cy = rectangulo_en_a.centro_px
    a = complex(escala_inicial)
    b = complex(ancho_b / 2.0, alto_b / 2.0) - a * complex(cx, cy)
    distancia_maxima = 0.15 * lado_menor_b

    pares = []
    for _ in range(MAX_ITERACIONES):
        nuevos = _asignar(_llevar(centros_a, a, b), centros_b, distancia_maxima)
        if not nuevos:
            raise ValueError("ningún glóbulo de A cae cerca de uno de B con el rectángulo dado: revisar el rectángulo, "
                             "las coordenadas o si una foto está espejada o girada.")
        if nuevos == pares:
            break
        pares = nuevos
        if len(pares) >= 2:
            a, b = _ajuste_semejanza(centros_a[[i for i, _ in pares]], centros_b[[j for _, j in pares]])
            residuos = np.abs(_llevar(centros_a[[i for i, _ in pares]], a, b) @ [1, 1j] - centros_b[[j for _, j in pares]] @ [1, 1j])
            distancia_maxima = max(5.0 * float(np.median(residuos)), 0.02 * lado_menor_b)

    indices_a, indices_b = [i for i, _ in pares], [j for _, j in pares]
    residuos = np.abs((_llevar(centros_a[indices_a], a, b) - centros_b[indices_b]) @ [1, 1j])
    if len(pares) < 3:
        advertencias.append(f"solo {len(pares)} pares: el ajuste de escala y rotación no es confiable.")
    if residuos.max() > RESIDUO_SOSPECHOSO_REL * lado_menor_b:
        advertencias.append(f"un par queda a {residuos.max():.0f} px después del ajuste (más del {100 * RESIDUO_SOSPECHOSO_REL:.0f} % "
                            "del lado menor): puede estar mal emparejado, o una foto espejada o girada 90 grados.")

    error_escala = np.nan
    if len(pares) >= 4:
        escalas = []
        for quitado in range(len(pares)):
            resto = [k for k in range(len(pares)) if k != quitado]
            escalas.append(abs(_ajuste_semejanza(centros_a[[indices_a[k] for k in resto]], centros_b[[indices_b[k] for k in resto]])[0]))
        escalas = np.array(escalas)
        error_escala = float(np.sqrt((len(escalas) - 1) / len(escalas) * np.sum((escalas - escalas.mean()) ** 2)))

    return Emparejamiento(
        pares=pares, residuos_b_px=residuos, escala_b_por_a=float(abs(a)), error_escala_b_por_a=error_escala,
        rotacion_grados=float(np.degrees(np.angle(a))),
        sin_par_a=[i for i in range(len(centros_a)) if i not in indices_a],
        sin_par_b=[j for j in range(len(centros_b)) if j not in indices_b], advertencias=advertencias)


def _llevar(centros, a, b):
    """Lleva puntos (n, 2) con z -> a z + b y los devuelve como (n, 2)."""
    z = (centros @ [1, 1j]) * a + b
    return np.c_[z.real, z.imag]


# %%
