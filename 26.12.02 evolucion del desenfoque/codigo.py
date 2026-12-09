#%%


import os
import sys
from pathlib import Path

RAIZ = r"C:\BackUp\Facultad\Labo 7\env_labo7"
CARPETA_CODIGO = RAIZ + r"\26.11.09 medicion de aumentos y parametros de camara"

os.environ["PYTHONPATH"] = RAIZ
for ruta in (RAIZ, CARPETA_CODIGO):
    if ruta not in sys.path:
        sys.path.insert(0, ruta)

from camara_openmv import OpenMVCamera, validar_dict_params_camara
from impresora_cosmos import TrimakerCOSMOS
from busqueda_muestra import buscar_foco_en_xy

# from barrido_con_fotos import barrido_con_fotos, nombre_de_carpeta_de_parametros


#%% 1) CONEXIÓN

grua = TrimakerCOSMOS("COM11")
grua.home()

cam = OpenMVCamera("COM7")
cam.conectar()
cam.mostrar(cam.capturar())

#%%



cam.config_de_una({
                "pixformat": "RGB565",            # o "RGB565" / "JPEG" (o PixFormat.<...>)
                "resolucion": "4K",                # o "WQXGA2" / "4K" / ... (o Framesize.<...>)
                "exposure_us": 50000,                # o None = exposición automática
                "gain_db": 25,                       # o None = ganancia automática
                "whitebal": (66.22236, 61.43028, 60.206),   # (rojo, verde, azul) o None = automático
            })

carpeta = r"C:\BackUp\Facultad\Labo 7\Fotos\26.12.02 evolucion del desenfoque\prueba 4K"

for i in range(15):

    imagen = cam.capturar()

    cam.guardar_imagen(
            imagen,
            carpeta,
            mostrar=False,
            nombre=f"{i}"
        )