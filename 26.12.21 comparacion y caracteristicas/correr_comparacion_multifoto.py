# %%

"""
Comparación del micro construido con el de mesa sobre los mismos 16 glóbulos, con varias fotos de cada sistema.
Carpeta: 26.12.21 comparacion y caracteristicas          Inicio: 2026-12-21
    (la comparación multifoto se escribió desde 2026-12-15 en 26.11.11 resolucion y contraste; acá está la copia con lo que usa)
Objetivo: obtener el coeficiente construido / mesa de resolución y de contraste con las fotos de cada sistema (2 del
    construido, con parámetros de cámara distintos a propósito, y 3 de la mesa del mismo campo), con una tabla lista
    para el informe, los campos con los glóbulos numerados y la figura de los rayos de un glóbulo.
Enfoque (qué se propone para resolverlo):
    1. Los glóbulos de todas las fotos se numeran como los de la foto de referencia (se emparejan por posición, no por
       el orden de los CSV); un círculo de diámetro absurdo (mal marcado en ImageJ) se descarta y se avisa.
    2. Por glóbulo y por foto, cada rayo se ajusta con una erf: resolución = raíz(2) * sigma, contraste = Michelson |B| / A.
       El valor del glóbulo en esa foto es la mediana de los rayos válidos (la dispersión entre rayos queda como
       diagnóstico del valor absoluto; no entra al coeficiente). La resolución se pasa a um con la escala de CADA foto.
    3. Por glóbulo, el cociente construido / mesa de las 2 x 3 combinaciones de fotos: su media es el valor del glóbulo y
       su desvío (ddof=1) la sensibilidad a la foto elegida. Global: media de los 16 valores, con el desvío entre
       glóbulos y el mínimo y el máximo.
    4. Aparte se informa el coeficiente que sale de CADA combinación de fotos (coeficientes_por_combinacion.csv) y
       su dispersión: lo que cambia de una foto a otra afecta a todos los glóbulos juntos y no aparece en el desvío entre
       glóbulos. resumen_por_foto.csv da el valor medio de cada foto para ver cuál se aparta.
    Detalle de qué significa cada incertidumbre: encabezado de comparacion_multifoto.py.
Módulos base que usa: ninguno. Todo es imagen pura (los módulos de esta carpeta no importan nada del proyecto).
Propuestas para la base (si hay): la escala (um/px) de cada sistema, que hoy no está en la base (ver el bloque
    "PROPUESTAS PARA LA BASE" más abajo, y REGLAS_CODIGO.txt sección 4).
Estado: EN PRUEBA        Resultado: probado con glóbulos sintéticos (test_comparacion_multifoto.py) y corrido sobre las fotos
    del 2026-12 en la nube; falta correrlo en el equipo.

Archivos de esta carpeta que usa esta aplicación:
    correr_comparacion_multifoto.py   ESTE: configuración y flujo completo
    comparacion_multifoto.py          numeración común, medición por glóbulo, cocientes y tablas
    graficos_multifoto.py             campos numerados con escala y figura de los rayos
    perfiles_de_borde.py, resolucion_contraste.py, campo_comun.py, circulos_imagej.py   (copiados sin cambios de 26.11.11 resolucion y contraste)
    test_comparacion_multifoto.py     pruebas con datos sintéticos
"""

import csv
from pathlib import Path

import cv2
import numpy as np

from campo_comun import leer_rectangulo_imagej
from circulos_imagej import leer_circulos_imagej
from comparacion_multifoto import (
    COLUMNAS_COCIENTES_INDIVIDUALES,
    COLUMNAS_COEFICIENTES_POR_COMBINACION,
    COLUMNAS_RESUMEN_POR_FOTO,
    COLUMNAS_TABLA_INFORME,
    COLUMNAS_VALORES_POR_FOTO,
    FACTOR_RESOLUCION,
    MIN_RAYOS_VALIDOS,
    comparar_canal,
    error_relativo_escala,
    filas_cocientes_individuales,
    filas_coeficientes_por_combinacion,
    filas_por_globulo,
    filas_resumen_por_foto,
    filas_tabla_informe,
    filas_valores_por_foto,
    medir_foto,
    numerar_en_comun,
    texto_tabla_informe,
)
from graficos_multifoto import graficar_campo, graficar_rayos
from perfiles_de_borde import ConfigPerfiles


# ============================================================
# CONFIGURACIÓN (lo que se toca)
# ============================================================

CARPETA_FOTOS = Path(r"C:\BackUp\Facultad\Labo 7\env_labo7\26.12.21 comparacion y caracteristicas\Fotos")
CARPETA_SALIDA = Path(r"C:\BackUp\Facultad\Labo 7\env_labo7\26.12.21 comparacion y caracteristicas\resultados\comparacion_multifoto")

# Las fotos. Clave = nombre corto de la foto (sale en las tablas y en los nombres de archivo). De cada una:
#   sistema: "construido" o "mesa".
#   foto, csv_globulos: archivos (dentro de CARPETA_FOTOS) y px_por_unidad_csv: 1.0 si el CSV está en píxeles; 96.0 si es de un
#       TIFF de 96 dpi (ImageJ mide en pulgadas).
#   csv_campo: CSV del rectángulo que marca, dentro de ESTA foto, el campo de la foto de referencia (solo hace falta en las de
#       la mesa; para el otro construido se supone que ve casi lo mismo que la referencia) y px_por_unidad_csv_campo.
FOTOS = {
    "micro_const_1": dict(
        sistema="construido", foto="micro const 1.jpg", px_por_unidad_csv=1.0,
        csv_globulos="circulos generados en ImagJ de los globulos rojos aproximados_muestra_microscopio_construido_1.csv",
        csv_campo=None, px_por_unidad_csv_campo=96.0),
    "micro_const_2": dict(
        sistema="construido", foto="micro const 2.jpg", px_por_unidad_csv=1.0,
        csv_globulos="circulos generados en ImagJ de los globulos rojos aproximados_muestra_microscopio_construido_2.csv",
        csv_campo=None, px_por_unidad_csv_campo=96.0),
    "micro_mesa_1": dict(
        sistema="mesa", foto="micro mesa 1.tiff", px_por_unidad_csv=96.0,
        csv_globulos="circulos generados en ImagJ de los globulos rojos aproximados_muestra_microscopio_de_mesa_1.csv",
        csv_campo="region del micro const 1 dentro del campo visual del micro de mesa 1.csv", px_por_unidad_csv_campo=96.0),
    "micro_mesa_2": dict(
        sistema="mesa", foto="micro mesa 2.tiff", px_por_unidad_csv=96.0,
        csv_globulos="circulos generados en ImagJ de los globulos rojos aproximados_muestra_microscopio_de_mesa_2.csv",
        csv_campo="region del micro const 1 dentro del campo visual del micro de mesa 2.csv", px_por_unidad_csv_campo=96.0),
    "micro_mesa_3": dict(
        sistema="mesa", foto="micro mesa 3.tiff", px_por_unidad_csv=96.0,
        csv_globulos="circulos generados en ImagJ de los globulos rojos aproximados_muestra_microscopio_de_mesa_3.csv",
        csv_campo="region del micro const 1 dentro del campo visual del micro de mesa 3.csv", px_por_unidad_csv_campo=96.0),
}
FOTO_REFERENCIA = "micro_const_1"     # los números de los glóbulos son los de su CSV

# PROPUESTAS PARA LA BASE (REGLAS_CODIGO.txt, sección 4): la base no tiene la escala de cada sistema.
#   ESCALA_UM_PX: um por píxel de cada sistema, de la foto de su grilla de marcas cada 10 um (correr_escala_grilla.py de 26.11.11 resolucion y contraste,
#       corrida del 2026-12-15 con las fotos Grilla_40X.tiff y 2026-11-17_12-06-33 (148.3625, 149.2, 27.475).jpg); coincide con BITACORA.txt.
#   ERROR_REL_ESCALA: error relativo de esa escala. Mesa: el de la grilla (34 marcas, 0.20 %). Construido: la grilla da 0.065 % pero con
#       solo 7 marcas ese error no es confiable; se usa 0.2 %, que es la diferencia entre la escala de la grilla y la de la
#       calibración cruzada con la mesa (0.04295 um/px, BITACORA.txt).
ESCALA_UM_PX = {"mesa": 0.092361, "construido": 0.042867}
ERROR_REL_ESCALA = {"mesa": 0.0020, "construido": 0.0020}

# Barra de escala grabada en las fotos de la mesa (arriba a la derecha): (x0, y0, x1, y1) en píxeles. Se tapa en las figuras y se
# dibuja la barra de 10 um con la escala de la grilla (la grabada dice 10 um = 221 px, la grilla da 108 px). Hay un chequeo de que la
# caja sea realmente gris uniforme.
CAJA_BARRA_GRABADA_PX = {"mesa": (2030, 66, 2112, 304)}

CANALES = ("gris", "G", "R")              # opciones: ver resolucion_contraste.CANALES
CANAL_PRINCIPAL = "gris"                  # el de la tabla principal; los otros salen en las demás filas
CONFIG_PERFILES = ConfigPerfiles(n_rayos=72)    # n_rayos = 2 * (cantidad de líneas por el centro)

# Figuras de los rayos: lista de (foto, glóbulo); canal de esas figuras.
FIGURAS_DE_RAYOS = [("micro_const_1", 1, "Microscopio construido, globulo 1"), ("micro_mesa_1", 1, "Microscopio de mesa, globulo 1")]
CANAL_FIGURAS_DE_RAYOS = "gris"
# Campos numerados: dibujar el círculo que se midió ("refinado", ajustado al borde) o el que se marcó en ImageJ ("imagej").
CIRCULO_EN_CAMPOS = "refinado"
TITULO_EN_CAMPOS = False                   # nombre de la foto abajo a la izquierda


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


def _verificar_caja_gris(imagen, caja, nombre_foto):
    """Avisa si la caja a tapar no es el rectángulo gris uniforme de la barra grabada (si las fotos cambiaron de tamaño o de lugar)."""
    x0, y0, x1, y1 = caja
    if y1 > imagen.shape[0] or x1 > imagen.shape[1]:
        print(f"  ! {nombre_foto}: la caja a tapar {caja} se sale de la foto: revisar CAJA_BARRA_GRABADA_PX.")
        return
    zona = imagen[y0:y1, x0:x1].astype(int)
    uniforme = np.mean((zona.min(axis=2) > 235) & ((zona.max(axis=2) - zona.min(axis=2)) < 8))
    if uniforme < 0.85:
        print(f"  ! {nombre_foto}: solo el {100 * uniforme:.0f} % de la caja a tapar es gris claro: puede no ser la barra grabada "
              "(revisar CAJA_BARRA_GRABADA_PX).")


def ejecutar(fotos=FOTOS, foto_referencia=FOTO_REFERENCIA, carpeta_fotos=CARPETA_FOTOS, carpeta_salida=CARPETA_SALIDA,
             escala_um_px=ESCALA_UM_PX, error_rel_escala=ERROR_REL_ESCALA, canales=CANALES, canal_principal=CANAL_PRINCIPAL,
             config_perfiles=CONFIG_PERFILES, figuras_de_rayos=FIGURAS_DE_RAYOS, canal_figuras_de_rayos=CANAL_FIGURAS_DE_RAYOS,
             cajas_grabadas=CAJA_BARRA_GRABADA_PX, circulo_en_campos=CIRCULO_EN_CAMPOS, titulo_en_campos=TITULO_EN_CAMPOS,
             min_rayos_validos=MIN_RAYOS_VALIDOS):
    """Corre todo el flujo: numeración común, mediciones, cocientes, tablas y figuras. Devuelve un dict con lo calculado.

    Claves: "numeracion", "mediciones" ({canal: {foto: {numero: MedicionGlobulo}}}), "comparaciones" ({canal: {magnitud: ...}}),
    "tabla_informe" (lista de diccionarios, la tabla para el informe) y "texto_tabla"."""
    carpeta_fotos, carpeta_salida = Path(carpeta_fotos), Path(carpeta_salida)
    carpeta_salida.mkdir(parents=True, exist_ok=True)
    fotos_construido = [f for f, d in fotos.items() if d["sistema"] == "construido"]
    fotos_mesa = [f for f, d in fotos.items() if d["sistema"] == "mesa"]
    sistema_de_foto = {f: d["sistema"] for f, d in fotos.items()}
    print(f"Fotos del construido: {fotos_construido}; de la mesa: {fotos_mesa}; numeración de {foto_referencia}.")
    print(f"Escalas (um/px): {escala_um_px}; resolución = {FACTOR_RESOLUCION:.4f} * sigma de la erf.")

    # --- 1. fotos y círculos, numeración común ---
    imagenes = {f: _leer_foto(carpeta_fotos / d["foto"]) for f, d in fotos.items()}
    circulos = {f: leer_circulos_imagej(carpeta_fotos / d["csv_globulos"], d["px_por_unidad_csv"]) for f, d in fotos.items()}
    formas = {f: (im.shape[1], im.shape[0]) for f, im in imagenes.items()}
    rectangulos = {f: leer_rectangulo_imagej(carpeta_fotos / d["csv_campo"], d["px_por_unidad_csv_campo"])
                   for f, d in fotos.items() if d.get("csv_campo")}
    numeracion = numerar_en_comun(circulos, foto_referencia, rectangulos, formas)
    print("\nNumeración común de los glóbulos:")
    for aviso in numeracion.avisos:
        print(f"  ! {aviso}")
    if not numeracion.avisos:
        print("  todos los círculos de todas las fotos tienen par.")
    _escribir_csv(carpeta_salida / "emparejamiento_globulos.csv", ("foto", "globulo", "indice_en_csv", "residuo_px", "estado"), numeracion.filas)
    globulos = sorted(numeracion.circulos[foto_referencia])

    # --- 2. mediciones por canal, foto y glóbulo ---
    mediciones = {}
    for canal in canales:
        mediciones[canal] = {}
        for foto, datos in fotos.items():
            um_por_px = escala_um_px[datos["sistema"]]
            mediciones[canal][foto] = medir_foto(imagenes[foto], numeracion.circulos[foto], canal, config_perfiles, um_por_px, min_rayos_validos)
            malas = [n for n, m in mediciones[canal][foto].items() if not m.valida]
            print(f"  canal {canal:>4}, {foto}: {len(mediciones[canal][foto]) - len(malas)} glóbulos medidos"
                  + (f"; sin valor: {malas}" if malas else ""))
    _escribir_csv(carpeta_salida / "valores_por_foto.csv", COLUMNAS_VALORES_POR_FOTO, filas_valores_por_foto(mediciones, sistema_de_foto))

    # --- 3. cocientes y tabla ---
    error_rel_resolucion = error_relativo_escala(error_rel_escala["construido"], error_rel_escala["mesa"])
    comparaciones, filas_individuales, filas_globulo, filas_informe_por_canal = {}, [], [], {}
    filas_combinacion = []
    columnas_globulo = None
    for canal in canales:
        comparaciones[canal] = comparar_canal(mediciones[canal], fotos_construido, fotos_mesa, globulos)
        filas_individuales += filas_cocientes_individuales(canal, comparaciones[canal])
        filas_combinacion += filas_coeficientes_por_combinacion(canal, comparaciones[canal])
        columnas_globulo, filas = filas_por_globulo(canal, comparaciones[canal], fotos_construido, fotos_mesa)
        filas_globulo += filas
        filas_informe_por_canal[canal] = filas_tabla_informe(canal, comparaciones[canal], error_rel_resolucion)
    _escribir_csv(carpeta_salida / "cocientes_individuales.csv", COLUMNAS_COCIENTES_INDIVIDUALES, filas_individuales)
    _escribir_csv(carpeta_salida / "cocientes_por_globulo.csv", columnas_globulo, filas_globulo)
    _escribir_csv(carpeta_salida / "coeficientes_por_combinacion.csv", COLUMNAS_COEFICIENTES_POR_COMBINACION, filas_combinacion)
    _escribir_csv(carpeta_salida / "resumen_por_foto.csv", COLUMNAS_RESUMEN_POR_FOTO, filas_resumen_por_foto(mediciones, sistema_de_foto))
    tabla_informe = [fila for canal in canales for fila in filas_informe_por_canal[canal]]
    _escribir_csv(carpeta_salida / "tabla_informe.csv", COLUMNAS_TABLA_INFORME, tabla_informe)
    texto_tabla = texto_tabla_informe(filas_informe_por_canal, canal_principal, comparaciones)
    encabezado = (f"Comparación construido / mesa, {len(globulos)} glóbulos, fotos del construido {fotos_construido} y de la mesa {fotos_mesa}.\n"
                  f"Resolución = raíz(2) * sigma de la erf por rayo, mediana de los rayos válidos, en um con la escala de cada foto "
                  f"({escala_um_px}); contraste = Michelson |B| / A.\n"
                  "Cociente > 1 en resolución: el construido tiene el borde más ancho (resuelve peor); < 1 en contraste: el construido tiene menos contraste.\n\n")
    avisos = ("Avisos de la numeración:\n" + "\n".join(f"  ! {a}" for a in numeracion.avisos) + "\n") if numeracion.avisos else ""
    (carpeta_salida / "resumen.txt").write_text(encabezado + texto_tabla + "\n" + avisos, encoding="utf-8")
    print("\n" + encabezado + texto_tabla)

    # --- 4. figuras: los cinco campos y los rayos ---
    print("Figuras:")
    for foto, datos in fotos.items():
        sistema = datos["sistema"]
        medicion_gris = mediciones[canal_principal][foto]
        a_dibujar = []
        for numero, medicion in sorted(medicion_gris.items()):
            if circulo_en_campos == "refinado" and medicion.resultado is not None:
                c = medicion.resultado.circulo
                a_dibujar.append((numero, c.centro_fila_px, c.centro_col_px, c.radio_px))
            else:
                c = numeracion.circulos[foto][numero]
                a_dibujar.append((numero, c.centro_fila_px, c.centro_col_px, c.diametro_px / 2.0))
        sin_medir = [(n, f, c, d / 2.0) for n, (f, c, d) in sorted(numeracion.predichos.get(foto, {}).items())]
        caja = cajas_grabadas.get(sistema)
        if caja is not None:
            _verificar_caja_gris(imagenes[foto], caja, foto)
        ruta = carpeta_salida / f"campo_{foto}.png"
        graficar_campo(imagenes[foto], a_dibujar, escala_um_px[sistema], ruta, titulo=foto if titulo_en_campos else None,
                       caja_a_tapar_px=caja, circulos_sin_medir=sin_medir)
        print(f"  {ruta.name}")
    for foto, numero, texto_titulo in figuras_de_rayos:
        medicion = mediciones[canal_figuras_de_rayos][foto].get(numero)
        if medicion is None or medicion.resultado is None:
            print(f"  ! no hay medición del glóbulo {numero} en {foto}: no se hace su figura de rayos.")
            continue
        ruta = carpeta_salida / f"rayos_{foto}_globulo_{numero}_{canal_figuras_de_rayos}.png"
        # graficar_rayos(imagenes[foto], medicion, canal_figuras_de_rayos, ruta, titulo=f"{foto}, glóbulo {numero} ({canal_figuras_de_rayos})")
        graficar_rayos(imagenes[foto], medicion, canal_figuras_de_rayos, ruta, titulo=f"{texto_titulo}")
        print(f"  {ruta.name}")

    print(f"\nResultados en: {carpeta_salida}")
    return {"numeracion": numeracion, "mediciones": mediciones, "comparaciones": comparaciones, "tabla_informe": tabla_informe,
            "texto_tabla": texto_tabla}


# %%

if __name__ == "__main__":
    ejecutar()


# %%
