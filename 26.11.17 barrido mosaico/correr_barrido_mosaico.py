#%%
"""
Corre el barrido del mosaico (foco inicial con buscar_foco_en_xy + espiral con autofoco en cada tile).
Carpeta: 26.11.17 barrido mosaico          Inicio: 2026-11-17
Objetivo: sacar las fotos 4K del mosaico. La reconstrucción (Fiji) va aparte.
Módulos base que usa: ver barrido_mosaico.py.
Propuestas para la base: ver barrido_mosaico.py.
Estado: NO PROBADO        Resultado: (completar después de medir)

Se corre celda por celda. La celda 1 (conexión) una sola vez.
"""

import os
import sys
from datetime import datetime

RAIZ = r"C:\BackUp\Facultad\Labo 7\env_labo7"
CARPETA_CODIGO = RAIZ + r"\26.11.17 barrido mosaico"

os.environ["PYTHONPATH"] = RAIZ
for ruta in (RAIZ, CARPETA_CODIGO):
    if ruta not in sys.path:
        sys.path.insert(0, ruta)

from camara_openmv import OpenMVCamera
from impresora_cosmos import TrimakerCOSMOS

from busqueda_muestra import buscar_foco_en_xy

from barrido_mosaico import barrido_mosaico, AUMENTO_DETECCION


#%% 1) CONEXIÓN

grua = TrimakerCOSMOS("COM11")
grua.home()

cam = OpenMVCamera("COM7")
cam.conectar()
cam.mostrar(cam.capturar()) # Para probar si funciona


#%% 2) PARÁMETROS

CARPETA_BASE = r"C:\BackUp\Facultad\Labo 7\Fotos\26.11.25 barrido mosaico"
MUESTRA = "muestra"

# X_INI, Y_INI = 150, 150

# (np.float64(149.05), np.float64(145.875), np.float64(27.48)) zona caracteristica de la muestra

# (np.float64(149.05), np.float64(146.875), np.float64(27.48))

X_INI, Y_INI = 144.275 , 146.7875
Z_ARRIBA_SEGURO = 27.9
Z_MIN_SEGURIDAD = 27.4

PASOS_RADIALES_MAXIMO = 5        # (2n+1)^2 tiles
SOLAPE = 0.2                     # fracción del campo visual que se solapa entre tiles vecinos

# None = automático (a propósito). Misma óptica para la búsqueda y para la foto.
# DICT_BUSQUEDA = {"pixformat": "GRAYSCALE", "resolucion": "QVGA", "exposure_us": None, "gain_db": None, "whitebal": None}
# DICT_FOTO = {"pixformat": "RGB565", "resolucion": "WQXGA2", "exposure_us": None, "gain_db": None, "whitebal": None}

DICT_BUSQUEDA = {"pixformat": "GRAYSCALE", "resolucion": "QVGA", "exposure_us": 50000, "gain_db": 25, "whitebal": (66.22236, 61.43028, 60.206)}
DICT_FOTO = {"pixformat": "RGB565", "resolucion": "WQXGA2", "exposure_us": 50000, "gain_db": 25, "whitebal": (66.22236, 61.43028, 60.206)}


#%% 3) BARRIDO

carpeta = f"{CARPETA_BASE}\\{MUESTRA} {datetime.now():%Y-%m-%d_%H-%M-%S}"

resultado = barrido_mosaico(
    cam, grua, X_INI, Y_INI, Z_ARRIBA_SEGURO, Z_MIN_SEGURIDAD, carpeta,
    dict_params_busqueda=DICT_BUSQUEDA, dict_params_foto=DICT_FOTO,
    aumento_deteccion=AUMENTO_DETECCION,          # {"laplacian": 0.15, "tenengrad": 0.5, "varianza": 6}
    pasos_radiales_maximo=PASOS_RADIALES_MAXIMO, solape=SOLAPE,
)
print(f"Listo: {len(resultado['tiles'])} tiles en {resultado['carpeta_salida']}")

# %%

AUMENTO_DETECCION = {"laplacian": 0.15, "tenengrad": 0.4, "varianza": 5}
buscar_foco_en_xy(
    cam,
    grua,
    X_INI,
    Y_INI,
    Z_ARRIBA_SEGURO,
    Z_MIN_SEGURIDAD,
    DICT_BUSQUEDA,
    AUMENTO_DETECCION,
    z_seguro_xy=35.0,
    pasos_linea_base=5,
    fotos_seguidas_para_detectar=2,
    paso_grueso=0.005,
    paso_fino=0.0025,
    margen_confirmacion=0.15,
    pasos_confirmacion=6,
    vecinos_para_confirmar=3,
    pasos_extension_maxima=3,
    feedrate_xy=3000,
    espera_movimiento=0.5,
    devolveme_la_respuesta=False,
)
# %%


#%% 4) EXTENDER UN BARRIDO YA HECHO (r = 4, 5...) sin repetir los tiles que ya están

from barrido_mosaico import extender_barrido_mosaico

CARPETA_A_EXTENDER = r"C:\BackUp\Facultad\Labo 7\Fotos\26.11.17 barrido mosaico\muestra 2026-11-17_15-52-40"
PASOS_RADIALES_NUEVO = 5         # hasta qué anillo (r = 4 y 5 si el barrido llegó a 3)

# Centro, pasos, métrica, diccionarios de cámara y límites de Z salen de parametros_barrido.json de esa carpeta
# (se pueden pisar pasando z_arriba_seguro=..., z_min_seguridad=..., etc.). Los tiles hechos salen de tiles.csv.
resultado = extender_barrido_mosaico(cam, grua, CARPETA_A_EXTENDER, PASOS_RADIALES_NUEVO)
print(f"Listo: {len(resultado['tiles_nuevos'])} tiles nuevos, {len(resultado['tiles'])} en total")


#%%

# Estoy midiendo el ruido de la camara. Sacando fotos en campos visuales oscuros e iluminados

CARPETA_RUIDO = r"C:\BackUp\Facultad\Labo 7\Fotos\26.11.25 ruido campo en blanco"

DICT_QVGA = {"pixformat": "RGB565", "resolucion": "QVGA", "exposure_us": 50000, "gain_db": 25, "whitebal": (66.22236, 61.43028, 60.206)}
DICT_WQXGA2 = {"pixformat": "RGB565", "resolucion": "WQXGA2", "exposure_us": 50000, "gain_db": 25, "whitebal": (66.22236, 61.43028, 60.206)}

for nombre, dict_lol in zip(["QVGA", "4K"], [DICT_QVGA, DICT_WQXGA2]):

    cam.config_de_una(dict_lol)

    for i in range(50):

        img = cam.capturar()

        hora = datetime.now().strftime(
                "%Y-%m-%d_%H-%M-%S"
            )

        cam.guardar_imagen(
            img,
            CARPETA_RUIDO + fr"\{nombre}",
            nombre=f"{i} {hora}"
        )


# %%
