# %%

"""
Caracterización aproximada del microscopio construido con la grilla (líneas paralelas cada 10 um): resolución lateral, resolución
axial, tres contrastes y repetibilidad.
Carpeta: 26.12.21 comparacion y caracteristicas          Inicio: 2026-12-21
Objetivo: medir, de forma aproximada y no universal (la muestra es la grilla, no un patrón calibrado), qué tan bien resuelve el
    microscopio construido en el plano (resolución lateral) y en profundidad (resolución axial), cuánto contraste da la grilla (tres
    definiciones) y cuánto se corre el campo entre dos tiempos con la misma posición pedida (repetibilidad).
Enfoque (qué se propone para resolverlo):
    1. Lateral: unos 60 rayos perpendiculares a las líneas cruzan toda la foto; en el perfil de cada rayo cada línea es un pico al que
       se le ajusta una gaussiana (d = sigma, resolución = raíz(2) * d, como en la comparación). Se informa la media y el desvío de
       todos los picos y la media por tercios de la foto, y se dibuja un mapa de color sobre las líneas de la foto.
    2. Axial: de un barrido en z, el contraste de Michelson de cada ROI (n_rois = 1, 4, 9, 16, ... regiones con las proporciones de la
       foto; solo las que tienen alguna línea) en función de z. A cada curva se le ajusta una parábola y = y_v - a (z - z_v)^2 cerca del
       máximo. El piso C0 es la mediana de C(z) en las fotos a más de DISTANCIA_PISO_UM del vértice, y el ancho entre los puntos donde
       la parábola vale C0 + (y_v - C0) / 2 es la resolución axial de esa ROI. Los extremos del contraste son siempre exactos.
    3. Contrastes de la foto con la que se midió la escala: normalizado al rango dinámico del sensor, CNR (líneas contra fondo) y RMS
       corregido por el ruido temporal que miden las fotos de campo en blanco y en negro. Con más de una ROI sale media y desvío.
    4. Repetibilidad: el objeto marcado a mano en una foto se busca por correlación en la otra y su corrimiento da cuánto se corrió
       el campo; se compara con el círculo que se dibujó a mano en cada foto marcada.
    Salida: cada corrida crea en CARPETA_SALIDA una subcarpeta con su fecha y hora (AAAA-MM-DD_HH-MM-SS) con las figuras, los CSV,
    resumen.txt y configuracion.txt (los argumentos y las constantes con que se midió).
    Detalle de cada método y de las incertidumbres: encabezados de los módulos.
Módulos base que usa: ninguno. Todo es imagen pura (los módulos de esta carpeta no importan nada del proyecto).
Propuestas para la base (si hay): la escala (um/px) del construido, que hoy no está en la base (ver el bloque "PROPUESTAS PARA LA
    BASE" más abajo, y REGLAS_CODIGO.txt sección 4).
Estado: EN PRUEBA        Resultado: probado con datos sintéticos (los test_*.py) y corrido sobre las fotos de 2026-11 y 2026-12 en la
    nube; falta correrlo en el equipo.

Archivos de esta carpeta que usa esta aplicación:
    correr_caracteristicas.py     ESTE: configuración y flujo completo
    grilla_imagen.py              polvo del sensor, líneas de la grilla y ROIs de una foto de la grilla
    resolucion_lateral.py         rayos, picos, resolución lateral, mapa y resolución por zonas
    resolucion_axial_roi.py       barrido en z, contraste de Michelson por ROI y parábola
    ruido_de_campos.py            ruido temporal de las fotos de campo en blanco y en negro
    contraste_grilla.py           los tres contrastes
    repetibilidad.py              círculo marcado y corrimiento por correlación
    graficos_caracteristicas.py   las figuras (con el estilo de graficos_multifoto.py)
    graficos_multifoto.py, resolucion_contraste.py, perfiles_de_borde.py, comparacion_multifoto.py, campo_comun.py, circulos_imagej.py
                                  (copiados sin cambios de 26.11.11 resolucion y contraste: estilo de las figuras, canal de trabajo y
                                  la definición de la resolución, FACTOR_RESOLUCION)
    test_grilla_imagen.py, test_resolucion_lateral.py, test_resolucion_axial_roi.py, test_contraste_grilla.py, test_repetibilidad.py
                                  pruebas con datos sintéticos
"""

import csv
import re
from dataclasses import asdict, fields
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

import contraste_grilla
import grilla_imagen
import repetibilidad
import resolucion_axial_roi
import resolucion_lateral
from comparacion_multifoto import FACTOR_RESOLUCION
from contraste_grilla import ContrastesDeRoi, MAGNITUDES, medir_contrastes, resumen_de_contrastes
from graficos_caracteristicas import (
    graficar_contraste_vs_z_de_roi,
    graficar_contrastes_englobador,
    graficar_mapa_de_resolucion,
    graficar_repetibilidad,
    graficar_rois_sobre_foto,
)
from grilla_imagen import mascara_de_lineas, mascara_de_polvo
from repetibilidad import medir_repetibilidad
from resolucion_axial_roi import MIN_PUNTOS_PISO, MOTIVO_BORDE, MOTIVO_SIN_PISO, PATRON_COORDENADAS, leer_barrido_z, resolucion_axial_por_roi, rutas_de_barrido
from resolucion_contraste import canal_de_trabajo
from resolucion_lateral import N_ZONAS, mapa_de_resolucion_um, medir_resolucion_lateral, resolucion_por_linea, resolucion_por_zonas
from ruido_de_campos import medir_ruido_de_campos


# ============================================================
# CONFIGURACIÓN (lo que se toca)
# ============================================================

CARPETA_FOTOS = Path(r"C:\BackUp\Facultad\Labo 7\env_labo7\26.12.21 comparacion y caracteristicas\Fotos")
CARPETA_SALIDA = Path(r"C:\BackUp\Facultad\Labo 7\env_labo7\26.12.21 comparacion y caracteristicas\resultados\caracteristicas")

# Qué partes correr (en cualquier orden y combinación): "lateral", "axial", "contraste", "repetibilidad".
PARTES = ("lateral", "axial", "contraste", "repetibilidad")

# PROPUESTAS PARA LA BASE (REGLAS_CODIGO.txt, sección 4): la base no tiene la escala del microscopio construido.
#   UM_POR_PX: um por píxel de la foto de la grilla de marcas cada 10 um (correr_escala_grilla.py de 26.11.11 resolucion y contraste,
#       corrida del 2026-12-15 con 2026-11-17_12-06-33 (148.3625, 149.2, 27.475).jpg). Es la misma que ESCALA_UM_PX["construido"] de
#       correr_comparacion_multifoto.py y coincide con BITACORA.txt.
#   ERROR_REL_ESCALA: error relativo de esa escala (0.2 %, el mismo que usa correr_comparacion_multifoto.py).
UM_POR_PX = 0.042867
ERROR_REL_ESCALA = 0.0020

# La foto de la grilla (dentro de CARPETA_FOTOS): la misma con la que se midió la escala; sirve para la resolución lateral y los contrastes.
FOTO_GRILLA = "2026-11-17_12-06-33 (148.3625, 149.2, 27.475).jpg"
PASO_GRILLA_UM = 10.0                     # separación entre las líneas de la grilla
CANAL = "gris"                            # opciones: ver resolucion_contraste.CANALES

# Resolución lateral.
N_RAYOS = 60                              # rayos que cubren la foto (cada uno cruza todas las líneas que le tocan)
ANCHO_RAYO_PX = 7                         # píxeles que se promedian a lo largo de las líneas en cada rayo

# Resolución axial: barridos en z de la grilla (subcarpetas de CARPETA_FOTOS). Clave = nombre corto (sale en los archivos).
BARRIDOS_Z = {
    "auto": "Pixformat RGB565 - resolucion 4K - Exposure 50000 - Gain 25 - Whitebal auto",
    # "fija": "Pixformat RGB565 - resolucion 4K - Exposure 50000 - Gain 25 - Whitebal 66.2224-61.4303-60.206",
}
N_ROIS_AXIAL = 4                         # solo 1, 4, 9, 16, 25, ... (1 = la foto entera); las ROIs sin línea no se usan
ROIS_A_GRAFICAR = "todas"                 # "todas" o una lista de nombres, por ejemplo ["[2,2]", "[3,3]"]; [] = ninguna
DISTANCIA_PISO_UM = 15.0                  # el piso de C(z) es la mediana de las fotos a más de esta distancia del vértice (mayor que el semiancho del pico)

# Contrastes (con la foto de la grilla).
N_ROIS_CONTRASTE = 1                      # 1, 4, 9, ...; con más de una sale media y desvío entre ROIs
PERCENTIL_EXTREMOS_PCT = 1              # solo para los contrastes. 0 = máximo y mínimo exactos; 1 = percentiles 1 y 99 (menos sensible a un píxel suelto). La resolución axial usa siempre el máximo y el mínimo exactos
CARPETA_RUIDO_BLANCO = "ruido campo en blanco"
CARPETA_RUIDO_NEGRO = "ruido campo en negro"

# Repetibilidad: dos fotos de la misma posición pedida en dos momentos y las mismas fotos con el objeto de referencia marcado
# (círculo rojo a mano). El nombre de cada foto tiene el z pedido y la hora (así se arman las etiquetas de la figura).
CARPETA_REPETIBILIDAD = "repetibilidad"
FOTOS_REPETIBILIDAD = dict(
    foto_a="0000 i0_j0 (144.275, 146.675, 27.4475) - 2026-11-25_11-02-13.jpg",
    foto_b="2026-11-25_13-03-18 (144.275, 146.675, 27.425).jpg",
    marcada_a="foto marcada 0000 i0_j0 (144.275, 146.675, 27.4475) - 2026-11-25_11-02-13.jpg",
    marcada_b="foto marcada 2026-11-25_13-03-18 (144.275, 146.675, 27.425).jpg",
)

COLUMNAS_PICOS = ("rayo", "col_px", "fila_px", "sigma_px", "resolucion_um", "amplitud", "rms_residuo")
COLUMNAS_AJUSTES = ("roi", "fraccion_de_linea", "ajuste_valido", "motivo", "z_vertice_mm", "y_vertice", "piso", "puntos_del_piso", "ancho_um", "z_izquierda_mm",
                    "z_derecha_mm", "puntos_del_ajuste", "rms_residuo", "extremos_del_ancho_dentro_del_barrido")
NOMBRES_DE_CONTRASTES = {
    "c_dr_nominal": "C_DR con el rango nominal del sensor (0 a 255)",
    "c_dr_efectivo": "C_DR con el rango desde el nivel del campo en negro",
    "cnr": "CNR (líneas contra fondo)",
    "c_rms": "C_RMS sin corregir el ruido",
    "c_rms_corregido": "C_RMS,corr (corregido por el ruido temporal)",
}
MAX_ROIS_NOMBRADAS = 8                  # si un mismo motivo de ajuste inválido afecta a más ROIs que estas, el resumen da la cantidad y no los nombres
PATRON_HORA = re.compile(r"(\d{4}-\d{2}-\d{2})_(\d{2})-(\d{2})-(\d{2})")      # "... 2026-11-25_11-02-13 ...": fecha y hora de la foto
FORMATO_DE_CORRIDA = "%Y-%m-%d_%H-%M-%S"                                          # nombre de la subcarpeta de cada corrida: el mismo formato que la hora de las fotos
MODULOS_CON_CONSTANTES = (grilla_imagen, resolucion_lateral, resolucion_axial_roi, contraste_grilla, repetibilidad)      # sus constantes numéricas van a configuracion.txt


# ============================================================
# PROCESAMIENTO
# ============================================================

def _leer_foto(ruta):
    """Lee una foto en color (BGR); levanta FileNotFoundError con la ruta si no se puede."""
    imagen = cv2.imread(str(ruta), cv2.IMREAD_COLOR)
    if imagen is None:
        raise FileNotFoundError(f"no se pudo leer la imagen: {ruta}")
    return imagen


def _escribir_csv(ruta, columnas, filas):
    """Escribe una lista de diccionarios como CSV (UTF-8 con BOM, para que Excel lea bien los acentos)."""
    with open(ruta, "w", newline="", encoding="utf-8-sig") as f:
        escritor = csv.DictWriter(f, fieldnames=list(columnas), extrasaction="ignore")
        escritor.writeheader()
        escritor.writerows(filas)


def _nombre_de_archivo_de_roi(nombre):
    """"[3,2]" -> "3-2" (para los nombres de archivo)."""
    return nombre.strip("[]").replace(",", "-")


def _z_y_hora_de_foto(nombre_de_archivo):
    """z pedido (mm) y hora (datetime) que lleva el nombre de una foto "... (x, y, z) ... AAAA-MM-DD_HH-MM-SS ...". Levanta ValueError si falta alguno."""
    coincidencia_z, coincidencia_hora = PATRON_COORDENADAS.search(nombre_de_archivo), PATRON_HORA.search(nombre_de_archivo)
    if coincidencia_z is None or coincidencia_hora is None:
        raise ValueError(f"el nombre {nombre_de_archivo!r} no tiene (x, y, z) y AAAA-MM-DD_HH-MM-SS")
    fecha, hora, minuto, segundo = coincidencia_hora.groups()
    return float(coincidencia_z.group(3)), datetime.strptime(f"{fecha} {hora}:{minuto}:{segundo}", "%Y-%m-%d %H:%M:%S")


def _formato_duracion(segundos):
    """Segundos como "2 h 01 min 05 s"."""
    horas, resto = divmod(int(round(segundos)), 3600)
    minutos, segundos = divmod(resto, 60)
    return f"{horas} h {minutos:02d} min {segundos:02d} s"


def _texto_de_zonas(zonas):
    """"media ± desvío (n = ...)" de cada franja o línea, separadas por " | "."""
    return " | ".join(f"{media:.3f} ± {desvio:.3f} (n = {n})" for media, desvio, n in zonas)


def _resolucion_lateral(imagen_bgr, gris, polvo, lineas, um_por_px, paso_grilla_um, n_rayos, ancho_rayo_px, n_zonas, nombre_foto, carpeta_salida):
    """Mide la resolución lateral de la foto de la grilla y dibuja su mapa. Devuelve (ResultadoLateral, líneas de texto para el resumen)."""
    resultado = medir_resolucion_lateral(gris, um_por_px, paso_grilla_um, n_rayos, ancho_rayo_px, polvo=polvo)
    texto = [f"RESOLUCIÓN LATERAL (foto {nombre_foto})",
             f"  ángulo de las líneas {resultado.angulo_lineas_grados:+.3f}°; {len(resultado.rayos)} rayos; {resultado.n} picos ajustados; "
             "descartados: " + (", ".join(f"{motivo}: {n}" for motivo, n in resultado.descartes.items()) or "ninguno")]
    if resultado.n == 0:
        return resultado, texto + ["  no se pudo ajustar ninguna línea"]
    resolucion = resultado.resolucion_um
    zonas = resolucion_por_zonas(resultado, gris.shape, n_zonas)
    por_linea, desvio_entre_lineas_um, desvio_dentro_de_lineas_um = resolucion_por_linea(resultado, paso_grilla_um)
    texto += [f"  resolución = raíz(2) * sigma = {FACTOR_RESOLUCION:.4f} * sigma: {resultado.media_um:.3f} ± {resultado.desvio_um:.3f} um "
              f"(media ± desvío de los {resultado.n} picos; mínimo {resolucion.min():.3f}, mediana {np.median(resolucion):.3f}, máximo {resolucion.max():.3f})",
              f"  por franjas de filas (de arriba a abajo):          {_texto_de_zonas(zonas['filas'])}",
              f"  por franjas de columnas (de izquierda a derecha):  {_texto_de_zonas(zonas['columnas'])}",
              f"  por línea de la grilla (de arriba a abajo):        {_texto_de_zonas(por_linea)}",
              f"  desvío entre las medias de las líneas: {desvio_entre_lineas_um:.3f} um; desvío dentro de una línea (promedio cuadrático): {desvio_dentro_de_lineas_um:.3f} um "
              "(si domina lo de entre líneas, el mapa muestra líneas de ancho propio distinto y no un gradiente de enfoque)",
              "  (la sigma de cada línea incluye el ancho propio de la línea de la grilla: es una cota superior de la resolución del sistema óptico)"]
    graficar_mapa_de_resolucion(imagen_bgr, mapa_de_resolucion_um(resultado, lineas), um_por_px,
                                f"{resultado.media_um:.3f} ± {resultado.desvio_um:.3f} um (n = {resultado.n})", carpeta_salida / "lateral_mapa_de_resolucion.png")
    filas = [dict(rayo=p.rayo, col_px=p.col_px, fila_px=p.fila_px, sigma_px=p.sigma_px, resolucion_um=r, amplitud=p.amplitud, rms_residuo=p.rms_residuo)
             for p, r in zip(resultado.picos, resolucion)]
    _escribir_csv(carpeta_salida / "lateral_picos.csv", COLUMNAS_PICOS, filas)
    print("  lateral_mapa_de_resolucion.png, lateral_picos.csv")
    return resultado, texto


def _filas_de_ajustes(resultado):
    """Una fila por ROI con línea: fracción de línea y resultado del ajuste de la parábola (con su piso, también cuando el ajuste no vale por el piso)."""
    filas = []
    for nombre in resultado.validas:
        a = resultado.ajustes[nombre]
        con_piso = len(a.indices_piso) > 0
        filas.append(dict(roi=nombre, fraccion_de_linea=resultado.fraccion_de_linea[nombre], ajuste_valido=a.valido, motivo=a.motivo,
                          z_vertice_mm=a.z_vertice_mm, y_vertice=a.y_vertice, piso=a.piso if con_piso else "", puntos_del_piso=a.n_puntos_piso if con_piso else "",
                          ancho_um=a.ancho_um, z_izquierda_mm=a.z_izquierda_mm, z_derecha_mm=a.z_derecha_mm,
                          puntos_del_ajuste=(a.ultimo - a.primero + 1) if a.valido else "", rms_residuo=a.rms_residuo,
                          extremos_del_ancho_dentro_del_barrido=a.dentro_del_barrido if a.valido else ""))
    return filas


def _texto_de_motivos(ajustes, max_nombradas=MAX_ROIS_NOMBRADAS):
    """"motivo: ROIs" por cada motivo de ajuste inválido, separados por "; " (las ROIs por su nombre, o su cantidad si son muchas)."""
    por_motivo = {}
    for nombre, ajuste in ajustes.items():
        if not ajuste.valido:
            por_motivo.setdefault(ajuste.motivo, []).append(nombre)
    return "; ".join(f"{motivo}: " + (", ".join(nombres) if len(nombres) <= max_nombradas else f"{len(nombres)} ROIs") for motivo, nombres in por_motivo.items())


def _texto_axial(barrido, resultado, n_rois, distancia_piso_um):
    """Líneas de resumen de un barrido en z."""
    z_mm = resultado.z_mm
    validos = [(n, a) for n, a in resultado.ajustes.items() if a.valido]
    texto = [f'RESOLUCIÓN AXIAL, barrido "{barrido}" ({len(z_mm)} fotos, z de {z_mm[0]:.4f} a {z_mm[-1]:.4f} mm, paso {resultado.paso_z_um:.2f} um; '
             f"ROIs pedidas: {n_rois}; extremos del contraste: máximo y mínimo exactos; piso: mediana de las fotos a más de {distancia_piso_um:g} um del vértice)",
             f"  ROIs con línea: {len(resultado.validas)}; sin línea (no se usan): {', '.join(resultado.descartadas) or 'ninguna'}",
             f"  ajustes válidos: {len(validos)} de {len(resultado.validas)}" + ("; sin ajuste, por ROI: " + _texto_de_motivos(resultado.ajustes) if len(validos) < len(resultado.validas) else "")]
    en_extremo = [n for n, a in resultado.ajustes.items() if a.motivo == MOTIVO_BORDE]
    if en_extremo:
        en_ultimo = sum(int(np.argmax(resultado.contraste[n])) == len(z_mm) - 1 for n in en_extremo)
        texto.append(f"  el máximo de C(z) está en el último punto (z = {z_mm[-1]:.4f} mm) en {en_ultimo} ROIs y en el primero (z = {z_mm[0]:.4f} mm) en {len(en_extremo) - en_ultimo}: "
                     "el barrido tiene que seguir en esa dirección para encerrar el máximo")
    sin_piso = [n for n, a in resultado.ajustes.items() if a.motivo == MOTIVO_SIN_PISO]
    if sin_piso:
        texto.append(f"  {len(sin_piso)} ROIs sin piso: tienen menos de {MIN_PUNTOS_PISO} fotos a más de {distancia_piso_um:g} um de su vértice; "
                     "hay que barrer más lejos del foco o achicar DISTANCIA_PISO_UM")
    if not validos:
        return texto + ["  sin ningún ajuste válido: no hay ancho que informar"]
    anchos = resultado.anchos_um
    pisos = np.array([a.piso for _, a in validos])
    puntos_del_piso = [a.n_puntos_piso for _, a in validos]
    z_vertices = np.array([a.z_vertice_mm for _, a in validos])
    fuera = [n for n, a in validos if not a.dentro_del_barrido]
    texto += [f"  ancho entre los puntos donde la parábola vale la mitad entre el piso y el vértice (resolución axial): {resultado.media_um:.2f} ± {resultado.desvio_um:.2f} um "
              f"(media ± desvío entre las {len(validos)} ROIs; mínimo {anchos.min():.2f}, máximo {anchos.max():.2f})",
              f"  piso de C(z) (mediana de las fotos lejos del vértice): {pisos.mean():.3f} de media entre las ROIs (mínimo {pisos.min():.3f}, máximo {pisos.max():.3f}; {min(puntos_del_piso)} a {max(puntos_del_piso)} fotos en cada piso); "
              f"vértice (y_v) medio {np.mean([a.y_vertice for _, a in validos]):.3f}",
              f"  z del vértice: de {z_vertices.min():.4f} a {z_vertices.max():.4f} mm (diferencia {1000 * (z_vertices.max() - z_vertices.min()):.1f} um entre ROIs: "
              "refleja la inclinación del plano de mejor enfoque)"]
    if fuera:
        texto.append(f"  ROIs con alguno de los dos puntos del ancho fuera del rango de z medido: {', '.join(fuera)}: su ancho supone que la curva sigue la parábola donde no se midió")
    return texto


def _resolucion_axial(carpeta_fotos, barridos_z, canal, um_por_px, n_rois, rois_a_graficar, distancia_piso_um, carpeta_salida):
    """Mide y dibuja la resolución axial de cada barrido en z. Devuelve ({barrido: ResultadoAxial}, líneas de texto para el resumen)."""
    resultados, texto = {}, []
    for barrido, subcarpeta in barridos_z.items():
        carpeta = carpeta_fotos / subcarpeta
        z_mm, pila = leer_barrido_z(carpeta, canal)
        resultado = resolucion_axial_por_roi(pila, z_mm, n_rois, distancia_piso_um=distancia_piso_um)
        del pila
        resultados[barrido] = resultado
        texto += ([""] if texto else []) + _texto_axial(barrido, resultado, n_rois, distancia_piso_um)
        print(f"  barrido {barrido}: {len(z_mm)} fotos, {resultado.n_ajustes} ajustes válidos de {len(resultado.validas)} ROIs con línea")
        foto_de_referencia = _leer_foto(rutas_de_barrido(carpeta)[resultado.indice_de_referencia][1])
        graficar_rois_sobre_foto(foto_de_referencia, resultado.rois, resultado.validas, um_por_px, carpeta_salida / f"axial_{barrido}_rois_sobre_la_grilla.png")
        nombres = list(resultado.validas) if rois_a_graficar == "todas" else list(rois_a_graficar)
        for nombre in nombres:
            if nombre not in resultado.validas:
                print(f"  ! {nombre} no es una ROI con línea del barrido {barrido}: no se grafica (ROIs con línea: {', '.join(resultado.validas)})")
                continue
            graficar_contraste_vs_z_de_roi(resultado, nombre, carpeta_salida / f"axial_{barrido}_contraste_vs_z_roi_{_nombre_de_archivo_de_roi(nombre)}.png")
        graficar_contrastes_englobador(resultado, carpeta_salida / f"axial_{barrido}_englobador.png")
        _escribir_csv(carpeta_salida / f"axial_{barrido}_por_roi.csv", COLUMNAS_AJUSTES, _filas_de_ajustes(resultado))
        curvas = [dict({"z_mm": z}, **{nombre: resultado.contraste[nombre][k] for nombre in resultado.validas}) for k, z in enumerate(z_mm)]
        _escribir_csv(carpeta_salida / f"axial_{barrido}_contraste_vs_z.csv", ["z_mm", *resultado.validas], curvas)
        print(f"  axial_{barrido}_*.png ({len(nombres)} ROIs + ROIs sobre la grilla + englobador), axial_{barrido}_por_roi.csv, axial_{barrido}_contraste_vs_z.csv")
    return resultados, texto


def _contrastes(gris, polvo, lineas, carpeta_fotos, carpeta_ruido_blanco, carpeta_ruido_negro, canal, n_rois, percentil_extremos_pct, nombre_foto, carpeta_salida):
    """Mide los tres contrastes de la foto de la grilla. Devuelve (lista de ContrastesDeRoi, {magnitud: (media, desvío, n)}, líneas de texto para el resumen)."""
    ruido = medir_ruido_de_campos(carpeta_fotos / carpeta_ruido_blanco, carpeta_fotos / carpeta_ruido_negro, canal)
    medidos, descartadas = medir_contrastes(gris, n_rois, polvo, lineas, ruido.nivel_negro, ruido.varianza_ruido, percentil_extremos_pct)
    resumen = resumen_de_contrastes(medidos)
    extremos = "máximo y mínimo exactos" if percentil_extremos_pct == 0 else f"percentiles {percentil_extremos_pct:g} y {100 - percentil_extremos_pct:g}"
    texto = [f"CONTRASTES (foto {nombre_foto}; ROIs pedidas: {n_rois}, con línea: {len(medidos)}; extremos: {extremos})",
             f"  ruido temporal: campo en blanco ({ruido.blanco.n_fotos} fotos) varianza media {ruido.varianza_ruido:.3f} (sigma = {np.sqrt(ruido.varianza_ruido):.2f} niveles); "
             f"campo en negro ({ruido.negro.n_fotos} fotos) nivel medio {ruido.nivel_negro:.3f}"]
    if len(medidos) == 1:
        m = medidos[0]
        texto.append(f"  I_max = {m.i_max:g}, I_min = {m.i_min:g}; objeto (líneas): n = {m.n_objeto}, media {m.media_objeto:.2f}, sigma {m.desvio_objeto:.2f}; "
                     f"fondo: n = {m.n_fondo}, media {m.media_fondo:.2f}, sigma {m.desvio_fondo:.2f}; imagen: media {m.media_imagen:.2f}, sigma {m.desvio_imagen:.2f}")
    for magnitud in MAGNITUDES:
        media, desvio, n = resumen[magnitud]
        valor = f"{media:.4f}" if n < 2 else f"{media:.4f} ± {desvio:.4f} (media ± desvío entre {n} ROIs)"
        texto.append(f"  {NOMBRES_DE_CONTRASTES[magnitud]}: {valor}")
    if descartadas:
        texto.append(f"  ROIs sin línea (no se usan): {', '.join(descartadas)}")
    _escribir_csv(carpeta_salida / "contrastes_por_roi.csv", [campo.name for campo in fields(ContrastesDeRoi)], [asdict(m) for m in medidos])
    print("  contrastes_por_roi.csv")
    return medidos, resumen, texto


def _repetibilidad(carpeta_fotos, carpeta_repetibilidad, fotos, um_por_px, error_rel_escala, carpeta_salida):
    """Mide cuánto se corrió el campo entre dos fotos de la misma posición pedida y dibuja la figura. Devuelve (ResultadoRepetibilidad, líneas de texto para el resumen)."""
    carpeta = carpeta_fotos / carpeta_repetibilidad
    foto_a, foto_b, marcada_a, marcada_b = (_leer_foto(carpeta / fotos[clave]) for clave in ("foto_a", "foto_b", "marcada_a", "marcada_b"))
    resultado = medir_repetibilidad(foto_a, foto_b, marcada_a, marcada_b, um_por_px)
    z_a_mm, hora_a = _z_y_hora_de_foto(fotos["foto_a"])
    z_b_mm, hora_b = _z_y_hora_de_foto(fotos["foto_b"])
    graficar_repetibilidad(foto_a, foto_b, resultado, f"A: z = {z_a_mm:.4f} mm, {hora_a:%H:%M}", f"B: z = {z_b_mm:.4f} mm, {hora_b:%H:%M}", carpeta_salida / "repetibilidad.png")
    error_escala_um = resultado.modulo_um * error_rel_escala
    texto = [f"REPETIBILIDAD (foto A {fotos['foto_a']}; foto B {fotos['foto_b']})",
             f"  tiempo entre las fotos: {_formato_duracion((hora_b - hora_a).total_seconds())}; z pedido: A {z_a_mm:.4f} mm, B {z_b_mm:.4f} mm (diferencia {1000 * (z_b_mm - z_a_mm):+.1f} um)",
             f"  el objeto de referencia se corrió en la imagen {resultado.d_col_px:+.2f} px en columnas y {resultado.d_fila_px:+.2f} px en filas "
             f"(correlación: pico {resultado.correlacion.pico:.3f}, segundo pico {resultado.correlacion.segundo_pico:.3f}; plantilla de +-{resultado.correlacion.semilado_plantilla_px:.0f} px)",
             f"  corrimiento del campo, en ejes de la impresora (x = filas, y = columnas): dx = {resultado.campo_dx_um:+.2f} um, dy = {resultado.campo_dy_um:+.2f} um, "
             f"módulo = {resultado.modulo_um:.2f} um (incertidumbre por la escala: +-{error_escala_um:.2f} um)",
             f"  con los círculos marcados a mano: {resultado.d_col_circulos_px:+.2f} px en columnas y {resultado.d_fila_circulos_px:+.2f} px en filas, módulo {resultado.modulo_circulos_um:.2f} um "
             f"(difieren {resultado.diferencia_circulos_px:.1f} px entre los dos métodos)",
             "  se supone la escala isótropa y los ejes de la cámara alineados con los de la impresora (x con las filas, y con las columnas)"]
    texto += [f"  ! {aviso}" for aviso in resultado.avisos()]
    columnas = ("foto_a", "foto_b", "tiempo_entre_fotos_s", "z_pedido_a_mm", "z_pedido_b_mm", "um_por_px", "d_col_px", "d_fila_px", "pico_correlacion", "segundo_pico",
                "semilado_plantilla_px", "d_col_circulos_px", "d_fila_circulos_px", "diferencia_circulos_px", "campo_dx_um", "campo_dy_um", "modulo_um",
                "modulo_circulos_um", "error_por_escala_um")
    fila = dict(foto_a=fotos["foto_a"], foto_b=fotos["foto_b"], tiempo_entre_fotos_s=(hora_b - hora_a).total_seconds(), z_pedido_a_mm=z_a_mm, z_pedido_b_mm=z_b_mm,
                um_por_px=um_por_px, d_col_px=resultado.d_col_px, d_fila_px=resultado.d_fila_px, pico_correlacion=resultado.correlacion.pico,
                segundo_pico=resultado.correlacion.segundo_pico, semilado_plantilla_px=resultado.correlacion.semilado_plantilla_px,
                d_col_circulos_px=resultado.d_col_circulos_px, d_fila_circulos_px=resultado.d_fila_circulos_px, diferencia_circulos_px=resultado.diferencia_circulos_px,
                campo_dx_um=resultado.campo_dx_um, campo_dy_um=resultado.campo_dy_um, modulo_um=resultado.modulo_um, modulo_circulos_um=resultado.modulo_circulos_um,
                error_por_escala_um=error_escala_um)
    _escribir_csv(carpeta_salida / "repetibilidad.csv", columnas, [fila])
    print("  repetibilidad.png, repetibilidad.csv")
    return resultado, texto


def _constantes_de_los_modulos(modulos, excluir):
    """[(módulo, NOMBRE, valor)] de las constantes numéricas en mayúsculas de los módulos, sin repetir las que dos módulos comparten con el mismo valor
    y sin las que se llaman como un argumento de ejecutar() (nombre en minúsculas en excluir): de esas vale lo que recibe ejecutar()."""
    vistas, constantes = set(), []
    for modulo in modulos:
        for nombre, valor in vars(modulo).items():
            if nombre.isupper() and isinstance(valor, (int, float)) and nombre.lower() not in excluir and (nombre, valor) not in vistas:
                vistas.add((nombre, valor))
                constantes.append((modulo.__name__, nombre, valor))
    return constantes


def _texto_de_configuracion(inicio, argumentos):
    """Texto de configuracion.txt: la hora de la corrida, los argumentos de ejecutar() y las constantes numéricas de los módulos de análisis."""
    lineas = [f"Configuración de la corrida {inicio.strftime(FORMATO_DE_CORRIDA)} (la escribe correr_caracteristicas.py antes de medir).",
              "Para repetirla: poner estos valores en la CONFIGURACIÓN de correr_caracteristicas.py (o pasarlos a ejecutar()), con los módulos en la misma versión.",
              "", "ARGUMENTOS DE ejecutar()"]
    for nombre, valor in argumentos.items():
        if isinstance(valor, dict):
            lineas += [f"  {nombre}:"] + [f"      {clave} = {contenido}" for clave, contenido in valor.items()]
        else:
            lineas.append(f"  {nombre} = {valor}")
    lineas += ["", "CONSTANTES DE LOS MÓDULOS DE ANÁLISIS (se cambian editando el módulo; no están las que ejecutar() recibe como argumento)"]
    lineas += [f"  {modulo}.{nombre} = {valor}" for modulo, nombre, valor in _constantes_de_los_modulos(MODULOS_CON_CONSTANTES, argumentos)]
    return "\n".join(lineas) + "\n"


def ejecutar(carpeta_fotos=CARPETA_FOTOS, carpeta_salida=CARPETA_SALIDA, partes=PARTES, um_por_px=UM_POR_PX, error_rel_escala=ERROR_REL_ESCALA,
             foto_grilla=FOTO_GRILLA, paso_grilla_um=PASO_GRILLA_UM, canal=CANAL, n_rayos=N_RAYOS, ancho_rayo_px=ANCHO_RAYO_PX, n_zonas=N_ZONAS,
             barridos_z=BARRIDOS_Z, n_rois_axial=N_ROIS_AXIAL, rois_a_graficar=ROIS_A_GRAFICAR, distancia_piso_um=DISTANCIA_PISO_UM,
             n_rois_contraste=N_ROIS_CONTRASTE, percentil_extremos_pct=PERCENTIL_EXTREMOS_PCT, carpeta_ruido_blanco=CARPETA_RUIDO_BLANCO, carpeta_ruido_negro=CARPETA_RUIDO_NEGRO,
             carpeta_repetibilidad=CARPETA_REPETIBILIDAD, fotos_repetibilidad=FOTOS_REPETIBILIDAD):
    """Corre las partes pedidas de la caracterización, escribe figuras, CSV, resumen.txt y configuracion.txt y devuelve un dict con lo calculado.

    Todo se escribe en una subcarpeta de carpeta_salida con la fecha y hora de la corrida (cada corrida tiene la suya y nunca pisa otra).
    Claves (solo las partes corridas): "carpeta" (la subcarpeta de la corrida), "lateral" (ResultadoLateral), "axial" ({barrido: ResultadoAxial}),
    "contraste" (lista de ContrastesDeRoi y {magnitud: (media, desvío, n)}), "repetibilidad" (ResultadoRepetibilidad) y "texto" (el resumen)."""
    argumentos = dict(locals())
    desconocidas = [parte for parte in partes if parte not in PARTES]
    if desconocidas:
        raise ValueError(f"partes desconocidas: {desconocidas}; las posibles son {PARTES}")
    carpeta_fotos = Path(carpeta_fotos)
    inicio = datetime.now()
    carpeta_corrida = Path(carpeta_salida) / inicio.strftime(FORMATO_DE_CORRIDA)
    carpeta_corrida.mkdir(parents=True, exist_ok=False)
    (carpeta_corrida / "configuracion.txt").write_text(_texto_de_configuracion(inicio, argumentos), encoding="utf-8")
    texto = [f"Caracterización del microscopio construido con la grilla de {paso_grilla_um:g} um. Escala {um_por_px} um/px (+-{100 * error_rel_escala:.1f} %); "
             f"la separación de las líneas es {paso_grilla_um / um_por_px:.1f} px; canal {canal}."]
    print(texto[0])
    resultados = {}
    if "lateral" in partes or "contraste" in partes:
        imagen_grilla = _leer_foto(carpeta_fotos / foto_grilla)
        gris = canal_de_trabajo(imagen_grilla, canal)
        polvo = mascara_de_polvo(gris)
        lineas, _ = mascara_de_lineas(gris, polvo)
        print(f"Foto de la grilla {foto_grilla}: {100 * polvo.mean():.3f} % de píxeles de polvo del sensor, {100 * lineas.mean():.1f} % de píxeles de línea.")
    if "lateral" in partes:
        print("\nResolución lateral:")
        resultados["lateral"], lineas_parte = _resolucion_lateral(imagen_grilla, gris, polvo, lineas, um_por_px, paso_grilla_um, n_rayos, ancho_rayo_px, n_zonas,
                                                                  foto_grilla, carpeta_corrida)
        texto += [""] + lineas_parte
    if "axial" in partes:
        print("\nResolución axial:")
        resultados["axial"], lineas_parte = _resolucion_axial(carpeta_fotos, barridos_z, canal, um_por_px, n_rois_axial, rois_a_graficar, distancia_piso_um, carpeta_corrida)
        texto += [""] + lineas_parte
    if "contraste" in partes:
        print("\nContrastes:")
        medidos, resumen, lineas_parte = _contrastes(gris, polvo, lineas, carpeta_fotos, carpeta_ruido_blanco, carpeta_ruido_negro, canal, n_rois_contraste,
                                                     percentil_extremos_pct, foto_grilla, carpeta_corrida)
        resultados["contraste"] = (medidos, resumen)
        texto += [""] + lineas_parte
    if "repetibilidad" in partes:
        print("\nRepetibilidad:")
        resultados["repetibilidad"], lineas_parte = _repetibilidad(carpeta_fotos, carpeta_repetibilidad, fotos_repetibilidad, um_por_px, error_rel_escala, carpeta_corrida)
        texto += [""] + lineas_parte
    resumen_completo = "\n".join(texto) + "\n"
    (carpeta_corrida / "resumen.txt").write_text(resumen_completo, encoding="utf-8")
    print("\n" + resumen_completo)
    print(f"Resultados en: {carpeta_corrida}")
    resultados["texto"] = resumen_completo
    resultados["carpeta"] = carpeta_corrida
    return resultados


# %%

if __name__ == "__main__":
    ejecutar()


# %%
