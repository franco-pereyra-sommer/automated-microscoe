# %%

"""
Escala (um/px) de un microscopio a partir de la foto de una grilla de marcas equiespaciadas.
Carpeta: 26.11.11 resolucion y contraste          Inicio: 2026-11-15
Objetivo: obtener la escala de cada sistema (micro de mesa y micro construido) con su error, usando todas las
    marcas de la grilla que se vean en la foto, para pasar a micrómetros los anchos y las MTF de glóbulos.
Enfoque (qué se propone para resolverlo): se promedian franjas finas de la imagen a perfiles 1D, se halla el
    centro sub-píxel de cada marca, se las sigue entre franjas (aguanta una grilla inclinada) y la pendiente de
    posición contra número de marca es el paso en píxeles. El error sale de un bootstrap sobre las marcas, de la
    variación del paso entre la mitad izquierda y la derecha del campo, y de la tolerancia de la grilla.
    Detalle en escala_grilla.py.
Módulos base que usa: ninguno. Todo es imagen pura (los módulos de esta carpeta no importan nada del proyecto).
Propuestas para la base (si hay): ninguna por ahora (Franco, 2026-11-11: no agregar nada a la base todavía).
    escala_grilla.py es candidato a la base (sección 4 de REGLAS_CODIGO.txt) cuando Franco lo pida.
Estado: EN PRUEBA        Resultado: probado con grillas sintéticas (test_escala_grilla.py) y con la foto
    Grilla_40X.tiff del micro de mesa; falta la foto de la grilla del micro construido.

Archivos de esta carpeta (los de glóbulos están descriptos en correr_resolucion_construido.py):
    escala_grilla.py          medir_escala_grilla(): paso en px, um/px y error de una foto de grilla
    graficos_escala.py        figura de diagnóstico de 4 paneles
    test_escala_grilla.py     pruebas con grillas sintéticas
"""

import csv
from pathlib import Path

import cv2

from escala_grilla import ConfigGrilla, medir_escala_grilla
from graficos_escala import graficar_escala


# ============================================================
# CONFIGURACIÓN (lo que se toca)
# ============================================================

# CARPETA_FOTOS = Path(r"C:\BackUp\Facultad\Labo 7\Fotos\26.11.11 en busca de sacar resolucion y contraste")
# CARPETA_FOTOS = Path(r"C:\BackUp\Facultad\Labo 7\Fotos\26.11.17 medicion de aumentos y parametros de camara\muestra grilla 10 micrones xy 148.3625_149.2 - pasada 4\Pixformat RGB565 - resolucion 4K - Exposure 50000 - Gain 25 - Whitebal 66.2224-61.4303-60.206")

CARPETA_FOTOS = Path(r"C:\BackUp\Facultad\Labo 7\Fotos\26.11.17 medicion de aumentos y parametros de camara\muestra grilla 10 micrones xy 148.3625_149.2 - pasada 4\Pixformat RGB565 - resolucion 4K - Exposure 50000 - Gain 25 - Whitebal auto")


# CARPETA_SALIDA = Path(r"C:\BackUp\Facultad\Labo 7\env_labo7\26.11.11 resolucion y contraste\resultados")
CARPETA_SALIDA = CARPETA_FOTOS

# Una entrada por sistema óptico: nombre, foto de la grilla, distancia entre marcas vecinas de la familia más
# densa [um] y tolerancia de ese paso [um] (dato del fabricante de la grilla; 0 si no se conoce).
# La foto de la grilla se saca con el sistema en la MISMA configuración que las fotos de glóbulos.
# GRILLAS = [
#     {"sistema": "const", "ruta": CARPETA_FOTOS / "2026-11-17_12-08-59 (148.3625, 149.2, 27.4775).jpg", "um_entre_marcas": 10.0, "tolerancia_um": 0.0},
# ]

GRILLAS = [
    {"sistema": "const", "ruta": CARPETA_FOTOS / "2026-11-17_12-06-33 (148.3625, 149.2, 27.475).jpg", "um_entre_marcas": 10.0, "tolerancia_um": 0.0},
    # {"sistema": "construido", "ruta": CARPETA_FOTOS / "grilla_construido.jpg", "um_entre_marcas": 10.0, "tolerancia_um": 0.0},
]



CONFIG = ConfigGrilla()
CANAL = "gris"


# ============================================================
# PROCESAMIENTO
# ============================================================

COLUMNAS_CSV = [
    "sistema", "um_entre_marcas", "paso_px", "um_por_px", "error_um_por_px", "error_rel",
    "error_estadistico_rel", "no_linealidad_rel", "error_nominal_rel", "px_por_um",
    "n_marcas", "n_marcas_detectadas", "inclinacion_grados", "marcas_por_marca_larga",
    "paso_izquierda_px", "paso_derecha_px", "paso_local_min_px", "paso_local_max_px", "advertencias",
]


def _fila_resumen(sistema, resultado):
    """Una fila del CSV de escalas con lo medido en una grilla."""
    return {
        "sistema": sistema, "um_entre_marcas": resultado.um_entre_marcas, "paso_px": resultado.paso_px,
        "um_por_px": resultado.um_por_px, "error_um_por_px": resultado.error_um_por_px, "error_rel": resultado.error_rel,
        "error_estadistico_rel": resultado.error_estadistico_rel, "no_linealidad_rel": resultado.no_linealidad_rel,
        "error_nominal_rel": resultado.error_nominal_rel, "px_por_um": resultado.px_por_um,
        "n_marcas": resultado.n_marcas, "n_marcas_detectadas": resultado.n_marcas_detectadas,
        "inclinacion_grados": resultado.inclinacion_grados, "marcas_por_marca_larga": resultado.marcas_por_marca_larga,
        "paso_izquierda_px": resultado.paso_izquierda_px, "paso_derecha_px": resultado.paso_derecha_px,
        "paso_local_min_px": resultado.paso_local_min_px, "paso_local_max_px": resultado.paso_local_max_px,
        "advertencias": " | ".join(resultado.advertencias),
    }


def procesar_grillas(grillas=GRILLAS, carpeta_salida=CARPETA_SALIDA, config=CONFIG, canal=CANAL):
    """Mide la escala de cada grilla de la lista, guarda una figura por sistema y un CSV, imprime el resumen.

    Devuelve un dict {sistema: ResultadoEscala}."""
    carpeta_salida = Path(carpeta_salida)
    carpeta_salida.mkdir(parents=True, exist_ok=True)
    resultados, filas = {}, []
    for grilla in grillas:
        imagen = cv2.imread(str(grilla["ruta"]), cv2.IMREAD_COLOR)
        if imagen is None:
            raise FileNotFoundError(f"no se pudo leer la foto de la grilla de {grilla['sistema']}: {grilla['ruta']}")
        resultado = medir_escala_grilla(imagen, grilla["um_entre_marcas"], config=config, canal=canal,
                                        incertidumbre_nominal_um=grilla.get("tolerancia_um", 0.0))
        resultados[grilla["sistema"]] = resultado
        filas.append(_fila_resumen(grilla["sistema"], resultado))
        graficar_escala(imagen, resultado, carpeta_salida / f"escala_{grilla['sistema']}.png",
                        titulo=f"Escala del sistema '{grilla['sistema']}'  ({Path(grilla['ruta']).name})")
        print(f"{grilla['sistema']}: {resultado.um_por_px:.5f} ± {resultado.error_um_por_px:.5f} um/px "
              f"({100 * resultado.error_rel:.2f} %)  = {resultado.px_por_um:.3f} px/um; paso {resultado.paso_px:.3f} px "
              f"entre marcas de {resultado.um_entre_marcas:g} um")
        print(f"    {resultado.n_marcas} marcas, inclinación {resultado.inclinacion_grados:.2f} grados; error: "
              f"estadístico {100 * resultado.error_estadistico_rel:.3f} %, no linealidad {100 * resultado.no_linealidad_rel:.3f} %, "
              f"nominal {100 * resultado.error_nominal_rel:.3f} %")
        if resultado.paso_local_min_px == resultado.paso_local_min_px:
            print(f"    el paso varía en el campo entre {resultado.paso_local_min_px:.2f} y {resultado.paso_local_max_px:.2f} px")
        if resultado.marcas_por_marca_larga == resultado.marcas_por_marca_larga:
            print(f"    hay una marca larga cada {resultado.marcas_por_marca_larga:g} marcas "
                  f"(= {resultado.marcas_por_marca_larga * resultado.um_entre_marcas:g} um si el paso nominal es el correcto)")
        for aviso in resultado.advertencias:
            print(f"    ! {aviso}")

    ruta_resumen = carpeta_salida / "escalas_grilla.csv"
    with open(ruta_resumen, "w", newline="", encoding="utf-8") as f:
        escritor = csv.DictWriter(f, fieldnames=COLUMNAS_CSV)
        escritor.writeheader()
        escritor.writerows(filas)
    print(f"\nResumen: {ruta_resumen}")
    return resultados


# %%

if __name__ == "__main__":
    procesar_grillas()


# %%
