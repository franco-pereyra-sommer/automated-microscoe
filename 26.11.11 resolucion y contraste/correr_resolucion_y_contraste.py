# %%

"""
Resolución y contraste de dos sistemas ópticos (micro de mesa y micro construido) sobre los mismos glóbulos rojos.
Carpeta: 26.11.11 resolucion y contraste          Inicio: 2026-11-15
Objetivo: con las fotos de glóbulos de cada sistema, los CSV de ImageJ que los marcan, el rectángulo del campo
    del construido dentro de la foto de la mesa y las fotos de las grillas de 10 um, obtener para cada sistema
    la escala (um/px) con su error, la resolución (ancho del borde, MTF) y el contraste de cada glóbulo, y
    compararlos glóbulo por glóbulo.
Enfoque (qué se propone para resolverlo):
    1. Escala de cada sistema: de la foto de su grilla si hay (escala_grilla.py); si no, del valor manual; si no,
       por calibración cruzada: el ajuste de escala entre los glóbulos de las dos fotos (campo_comun.py) da
       cuántos píxeles del construido hay por píxel de la mesa, y con la escala de la mesa sale la del construido.
    2. Cada glóbulo se mide con los rayos y la ERF por rayo (correr_resolucion_construido.procesar_imagen).
    3. Los glóbulos se emparejan por posición (no por el orden de los CSV, que puede no coincidir) y se
       compara sigma, MTF50 y contraste de cada par (comparacion_sistemas.py).
Módulos base que usa: ninguno. Todo es imagen pura (los módulos de esta carpeta no importan nada del proyecto).
Propuestas para la base (si hay): ninguna por ahora (Franco, 2026-11-11: no agregar nada a la base todavía).
    escala_grilla.py y campo_comun.py son candidatos a la base (sección 4 de REGLAS_CODIGO.txt) cuando Franco lo pida.
Estado: EN PRUEBA        Resultado: probado con datos sintéticos y con las fotos del 2026-10-29 (construido) y
    de la mesa; falta correrlo en el equipo y la foto de la grilla del construido.

Archivos de esta carpeta (los de cada pieza están descriptos en su encabezado):
    correr_resolucion_y_contraste.py  ESTE: junta todo, con todas las entradas
    correr_resolucion_construido.py   una sola foto de glóbulos (procesar_imagen, que este script reutiliza)
    correr_escala_grilla.py           una o más fotos de grillas (procesar_grillas, que este script reutiliza)
    escala_grilla.py, graficos_escala.py, campo_comun.py, comparacion_sistemas.py, graficos_comparacion.py,
    circulos_imagej.py, perfiles_de_borde.py, resolucion_contraste.py, graficos_resolucion.py
    test_*.py                         pruebas con datos sintéticos
"""

import csv
from pathlib import Path

import cv2
import numpy as np

from campo_comun import emparejar_globulos, leer_rectangulo_imagej
from circulos_imagej import leer_circulos_imagej
from comparacion_sistemas import COLUMNAS_PARES, COLUMNAS_RESUMEN, comparar_pares, resumir_por_canal
from correr_escala_grilla import procesar_grillas
from correr_resolucion_construido import procesar_imagen
from escala_grilla import ConfigGrilla
from graficos_comparacion import graficar_comparacion
from perfiles_de_borde import ConfigPerfiles


# ============================================================
# CONFIGURACIÓN (lo que se toca)
# ============================================================

CARPETA_FOTOS = Path(r"C:\BackUp\Facultad\Labo 7\Fotos\26.11.11 en busca de sacar resolucion y contraste")
CARPETA_SALIDA = Path(r"C:\BackUp\Facultad\Labo 7\env_labo7\26.11.11 resolucion y contraste\resultados")

# Un diccionario por sistema. De cada uno:
#   foto_globulos, csv_globulos, px_por_unidad_csv: la foto, el CSV de ImageJ con los círculos y sus unidades
#       (1.0 si el CSV está en píxeles; 96.0 si es de un TIFF de 96 dpi, que ImageJ mide en pulgadas).
#   foto_grilla: foto de la grilla sacada con el sistema en la MISMA configuración que la de glóbulos (None si no hay).
#   um_entre_marcas, tolerancia_grilla_um: paso de la grilla y su tolerancia (None/0 si no se conoce).
#   um_por_px_manual, error_rel_um_por_px_manual: escala dada a mano (se usa solo si no hay foto de grilla).
SISTEMAS = {
    "mesa": dict(
        foto_globulos=CARPETA_FOTOS / "abajo_izq_ref1_4P_002 micro mesa.tiff",
        csv_globulos=CARPETA_FOTOS / "circulos generados en ImagJ de los globulos rojos aproximados_muestra_microscopio_de_mesa.csv",
        px_por_unidad_csv=96.0,
        foto_grilla=CARPETA_FOTOS / "Grilla_40X.tiff", um_entre_marcas=10.0, tolerancia_grilla_um=0.0,
        um_por_px_manual=None, error_rel_um_por_px_manual=0.0),
    "construido": dict(
        foto_globulos=CARPETA_FOTOS / "116684 (147.7875, 139.3625, 27.58) 2026-10-29_15-07-58 micro const.jpg",
        csv_globulos=CARPETA_FOTOS / "circulos generados en ImagJ de los globulos rojos aproximados_muestra_microscopio_construido.csv",
        px_por_unidad_csv=1.0,
        foto_grilla=CARPETA_FOTOS / "2026-11-17_12-06-33 (148.3625, 149.2, 27.475).jpg", um_entre_marcas=10.0, tolerancia_grilla_um=0.0,
        um_por_px_manual=None, error_rel_um_por_px_manual=0.0),
}
SISTEMA_REFERENCIA = "mesa"          # el de campo más grande: en su foto está marcado el rectángulo
SISTEMA_COMPARADO = "construido"     # el de campo chico, que está dentro del anterior

# Rectángulo (ImageJ) que marca el campo del comparado dentro de la foto de la referencia, y sus unidades.
RUTA_CSV_CAMPO = CARPETA_FOTOS / "region del micro const dentro del campo visual del micro de mesa.csv"
PX_POR_UNIDAD_CSV_CAMPO = 96.0

CANALES_A_MEDIR = ("gris", "G", "R")       # opciones: ver resolucion_contraste.CANALES
CANALES_CON_GRAFICO = ("gris", "R")        # figura de diagnóstico por glóbulo para estos canales
CANALES_CON_COMPARACION = ("gris", "R")    # figura de comparación entre sistemas para estos canales
CONFIG_PERFILES = ConfigPerfiles(n_rayos=72)    # n_rayos = 2 * (cantidad de líneas por el centro)
CONFIG_GRILLA = ConfigGrilla()

# Fuentes de la escala (se imprimen y quedan en escalas.csv).
FUENTE_GRILLA = "grilla"
FUENTE_MANUAL = "manual"
FUENTE_CRUZADA = "calibración cruzada (campo común)"
FUENTE_NINGUNA = "sin escala (solo px)"


# ============================================================
# PROCESAMIENTO
# ============================================================

def _leer_imagen(ruta):
    """Lee una foto en color; levanta FileNotFoundError con la ruta si no se puede."""
    imagen = cv2.imread(str(ruta), cv2.IMREAD_COLOR)
    if imagen is None:
        raise FileNotFoundError(f"no se pudo leer la imagen: {ruta}")
    return imagen


def _centros_xy_px(circulos):
    """Array (n, 2) con (x, y) de los centros en coordenadas de borde de píxel (ImageJ), a partir del índice de numpy."""
    return np.array([[c.centro_col_px + 0.5, c.centro_fila_px + 0.5] for c in circulos])


def medir_escalas(sistemas, carpeta_salida, config_grilla=CONFIG_GRILLA):
    """Escala de cada sistema que tiene foto de grilla o valor manual. Devuelve {nombre: (um_por_px, error_rel, fuente)}."""
    escalas = {}
    grillas = [{"sistema": nombre, "ruta": datos["foto_grilla"], "um_entre_marcas": datos["um_entre_marcas"],
                "tolerancia_um": datos["tolerancia_grilla_um"] or 0.0}
               for nombre, datos in sistemas.items() if datos.get("foto_grilla")]
    if grillas:
        resultados = procesar_grillas(grillas, Path(carpeta_salida) / "escalas", config_grilla)
        for nombre, resultado in resultados.items():
            escalas[nombre] = (resultado.um_por_px, resultado.error_rel, FUENTE_GRILLA)
    for nombre, datos in sistemas.items():
        if nombre not in escalas and datos.get("um_por_px_manual"):
            escalas[nombre] = (datos["um_por_px_manual"], datos.get("error_rel_um_por_px_manual") or 0.0, FUENTE_MANUAL)
    return escalas


def emparejar_sistemas(sistemas, referencia, comparado, ruta_csv_campo, px_por_unidad_csv_campo):
    """Empareja los glóbulos de las dos fotos. Devuelve (emparejamiento, circulos_referencia, circulos_comparado)."""
    circulos = {nombre: leer_circulos_imagej(sistemas[nombre]["csv_globulos"], sistemas[nombre]["px_por_unidad_csv"])
                for nombre in (referencia, comparado)}
    rectangulo = leer_rectangulo_imagej(ruta_csv_campo, px_por_unidad_csv_campo)
    imagen_comparado = _leer_imagen(sistemas[comparado]["foto_globulos"])
    alto, ancho = imagen_comparado.shape[:2]
    emparejamiento = emparejar_globulos(_centros_xy_px(circulos[referencia]), _centros_xy_px(circulos[comparado]),
                                        rectangulo, (ancho, alto))
    return emparejamiento, circulos[referencia], circulos[comparado]


def _imprimir_emparejamiento(emparejamiento, circulos_ref, circulos_comp, referencia, comparado):
    """Imprime los pares y avisa si el orden de los CSV no coincide con el emparejamiento por posición."""
    print(f"\nGlóbulos emparejados por posición ({referencia} -> {comparado}):")
    for (i, j), residuo in zip(emparejamiento.pares, emparejamiento.residuos_b_px):
        print(f"    {referencia} {circulos_ref[i].indice}  <->  {comparado} {circulos_comp[j].indice}   (residuo {residuo:.1f} px)")
    print(f"  los {comparado} miden {emparejamiento.escala_b_por_a:.3f} px por cada px de {referencia} "
          f"(± {emparejamiento.error_escala_b_por_a:.3f}) y están girados {emparejamiento.rotacion_grados:.2f} grados")
    distintos = [(circulos_ref[i].indice, circulos_comp[j].indice) for i, j in emparejamiento.pares
                 if circulos_ref[i].indice != circulos_comp[j].indice]
    if distintos:
        print(f"  ! el orden de los CSV NO coincide con las posiciones en: {distintos} (se usan las posiciones)")
    for indice in emparejamiento.sin_par_a:
        print(f"  ! el glóbulo {circulos_ref[indice].indice} de {referencia} no tiene par en {comparado}")
    for indice in emparejamiento.sin_par_b:
        print(f"  ! el glóbulo {circulos_comp[indice].indice} de {comparado} no tiene par en {referencia}")
    for aviso in emparejamiento.advertencias:
        print(f"  ! {aviso}")


def _escribir_csv(ruta, columnas, filas):
    """Escribe una lista de diccionarios como CSV con esas columnas."""
    with open(ruta, "w", newline="", encoding="utf-8") as f:
        escritor = csv.DictWriter(f, fieldnames=columnas, extrasaction="ignore")
        escritor.writeheader()
        escritor.writerows(filas)


def ejecutar(sistemas=SISTEMAS, referencia=SISTEMA_REFERENCIA, comparado=SISTEMA_COMPARADO, carpeta_salida=CARPETA_SALIDA,
             ruta_csv_campo=RUTA_CSV_CAMPO, px_por_unidad_csv_campo=PX_POR_UNIDAD_CSV_CAMPO, canales=CANALES_A_MEDIR,
             canales_con_grafico=CANALES_CON_GRAFICO, canales_con_comparacion=CANALES_CON_COMPARACION,
             config_perfiles=CONFIG_PERFILES, config_grilla=CONFIG_GRILLA):
    """Corre todo el flujo y devuelve un dict con las escalas, el emparejamiento, las filas de cada sistema y la comparación."""
    carpeta_salida = Path(carpeta_salida)
    carpeta_salida.mkdir(parents=True, exist_ok=True)

    # --- 1. escalas de las grillas y manuales ---
    escalas = medir_escalas(sistemas, carpeta_salida, config_grilla)

    # --- 2. emparejamiento de glóbulos (también da la escala cruzada) ---
    emparejamiento, circulos_ref, circulos_comp = emparejar_sistemas(sistemas, referencia, comparado, ruta_csv_campo,
                                                                    px_por_unidad_csv_campo)
    _imprimir_emparejamiento(emparejamiento, circulos_ref, circulos_comp, referencia, comparado)

    # --- 3. escala del comparado por calibración cruzada si no tiene grilla ni valor manual ---
    if comparado not in escalas and referencia in escalas:
        if np.isfinite(emparejamiento.error_escala_b_por_a):
            um_referencia, error_rel_referencia, _ = escalas[referencia]
            error_rel_cruzado = emparejamiento.error_escala_b_por_a / emparejamiento.escala_b_por_a
            escalas[comparado] = (um_referencia / emparejamiento.escala_b_por_a,
                                  float(np.hypot(error_rel_referencia, error_rel_cruzado)), FUENTE_CRUZADA)
        else:
            print(f"  ! con menos de 4 pares no se calcula la escala de {comparado} por calibración cruzada.")
    # chequeo: si el comparado tiene escala propia (grilla o manual), compararla con la cruzada
    if comparado in escalas and escalas[comparado][2] != FUENTE_CRUZADA and referencia in escalas:
        um_cruzado = escalas[referencia][0] / emparejamiento.escala_b_por_a
        um_propio = escalas[comparado][0]
        print(f"\nEscala de {comparado}: {um_propio:.5f} um/px ({escalas[comparado][2]}); por calibración cruzada daría "
              f"{um_cruzado:.5f} ({100 * (um_cruzado / um_propio - 1):+.1f} %)")

    filas_escalas = []
    print("\nEscalas usadas:")
    for nombre in (referencia, comparado):
        if nombre in escalas:
            um_por_px, error_rel, fuente = escalas[nombre]
            print(f"    {nombre}: {um_por_px:.5f} ± {um_por_px * error_rel:.5f} um/px ({100 * error_rel:.2f} %)  [{fuente}]")
            filas_escalas.append({"sistema": nombre, "um_por_px": um_por_px, "error_um_por_px": um_por_px * error_rel,
                                  "error_rel": error_rel, "fuente": fuente})
        else:
            print(f"    {nombre}: {FUENTE_NINGUNA}")
            filas_escalas.append({"sistema": nombre, "um_por_px": "", "error_um_por_px": "", "error_rel": "", "fuente": FUENTE_NINGUNA})
    _escribir_csv(carpeta_salida / "escalas.csv", ["sistema", "um_por_px", "error_um_por_px", "error_rel", "fuente"], filas_escalas)

    # --- 4. resolución y contraste de cada glóbulo en cada sistema ---
    filas = {}
    for nombre in (referencia, comparado):
        datos = sistemas[nombre]
        print(f"\n=== {nombre} ===")
        filas[nombre] = procesar_imagen(datos["foto_globulos"], datos["csv_globulos"], carpeta_salida / nombre, canales,
                                        canales_con_grafico, config_perfiles, escalas[nombre][0] if nombre in escalas else None,
                                        datos["px_por_unidad_csv"])

    # --- 5. comparación sobre los mismos glóbulos ---
    if referencia not in escalas or comparado not in escalas:
        print("\nSin escala en alguno de los dos sistemas no se compara en micrómetros: ver los resultados en px de cada uno.")
        return {"escalas": escalas, "emparejamiento": emparejamiento, "filas": filas, "pares": [], "resumen": []}
    pares_de_indices = [(circulos_ref[i].indice, circulos_comp[j].indice) for i, j in emparejamiento.pares]
    pares = comparar_pares(filas[referencia], filas[comparado], pares_de_indices, canales,
                           escalas[referencia][1], escalas[comparado][1])
    resumen = resumir_por_canal(pares, canales, escalas[referencia][1], escalas[comparado][1])
    _escribir_csv(carpeta_salida / "comparacion_pares.csv", COLUMNAS_PARES, pares)
    _escribir_csv(carpeta_salida / "comparacion_resumen.csv", COLUMNAS_RESUMEN, resumen)
    print(f"\n=== {comparado} contra {referencia}, mismos glóbulos (cociente = {comparado} / {referencia}) ===")
    for fila in resumen:
        print(f"  canal {fila['canal']:>4}: sigma {fila['razon_sigma_media']:.2f} ± {fila['error_razon_sigma_total']:.2f} "
              f"(entre {fila['razon_sigma_minima']:.2f} y {fila['razon_sigma_maxima']:.2f}, {fila['n_pares']} pares); "
              f"MTF50 {fila['razon_mtf50_media']:.2f}; contraste (Weber) {fila['razon_weber_media']:.2f}")
        if fila["canal"] in canales_con_comparacion:
            graficar_comparacion(pares, fila, fila["canal"], referencia, comparado, carpeta_salida / f"comparacion_{fila['canal']}.png")
    print(f"\nResultados en: {carpeta_salida}")
    return {"escalas": escalas, "emparejamiento": emparejamiento, "filas": filas, "pares": pares, "resumen": resumen}


# %%

if __name__ == "__main__":
    ejecutar()


# %%
