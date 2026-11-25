# %%

"""
Barrido en espiral para el mosaico: busca el foco en (x_ini, y_ini) y recorre la muestra sacando una foto 4K por tile.
Carpeta: 26.11.17 barrido mosaico          Inicio: 2026-11-17
Objetivo: juntar fotos 4K que se solapan, enfocadas una por una, para reconstruir el mosaico después (Fiji).
Enfoque: home -> buscar_foco_en_xy() en (x_ini, y_ini) con los coeficientes de detección -> por cada tile de la
    espiral: moverse_a_xy(), autofocus() con la métrica que confirmó el foco, foto 4K. El foco se pierde rápido,
    así que se enfoca en TODOS los tiles. Las fotos de cada autofoco se guardan en una subcarpeta del tile.
Extensión: extender_barrido_mosaico() agrega anillos (r = 4, 5...) a un barrido ya hecho, leyendo tiles.csv y
    parametros_barrido.json de su carpeta; no repite los tiles que ya están.
Módulos base que usa: busqueda_muestra (buscar_foco_en_xy, autofocus, MuestraNoEncontrada, PicoNoConfirmado,
    RiesgoDeColision), impresora_cosmos (moverse_a_xy), metricas_imagen (FUNCIONES_METRICA), camara_openmv
    (validar_dict_params_camara).
Propuestas para la base: el campo visual del 4K (WQXGA2) no está medido en la base; acá se pasa como parámetro.
    Convendría una constante medida (la de 2026-10-29 da 0.04295 µm/px, ver BITACORA pendiente 2).
Estado: NO PROBADO en el equipo (probado con simuladores)        Resultado: (completar después de medir)
"""

import csv
import json
from datetime import datetime
from pathlib import Path

import numpy as np

from busqueda_muestra import (
    MuestraNoEncontrada,
    PicoNoConfirmado,
    RiesgoDeColision,
    autofocus,
    buscar_foco_en_xy,
)
from camara_openmv import validar_dict_params_camara
from impresora_cosmos import moverse_a_xy
from metricas_imagen import FUNCIONES_METRICA

from espiral import generar_offsets_espiral, paso_entre_tiles

AUMENTO_DETECCION = {"laplacian": 0.15, "tenengrad": 0.4, "varianza": 5}

# Escala del 4K medida el 2026-10-29 (µm/px) y tamaño de la foto (filas x columnas). x de la impresora = filas.
UM_POR_PX_4K = 0.04295
FILAS_4K, COLUMNAS_4K = 1944, 2592


def campo_visual_4k_mm(um_por_px=UM_POR_PX_4K, filas=FILAS_4K, columnas=COLUMNAS_4K):
    """(campo en x, campo en y) en mm: filas de la imagen = x, columnas = y."""

    return filas * um_por_px / 1000.0, columnas * um_por_px / 1000.0


def _pasos_abajo_posibles(impresora, z_min_seguridad, pasos_abajo, paso_z):
    disponible = float(impresora.posicion_z) - z_min_seguridad

    return max(min(pasos_abajo, int(disponible // paso_z)), 0)


def _pasos_arriba_posibles(impresora, z_arriba_seguro, pasos_arriba, paso_z):
    disponible = z_arriba_seguro - float(impresora.posicion_z)

    return max(min(pasos_arriba, int(disponible // paso_z)), 0)


def barrido_mosaico(
    camara,
    impresora,
    x_ini,
    y_ini,
    z_arriba_seguro,
    z_min_seguridad,
    carpeta_salida,
    dict_params_busqueda,
    dict_params_foto,
    aumento_deteccion=None,
    pasos_radiales_maximo=3,
    paso_x_mm=None,
    paso_y_mm=None,
    solape=0.5,
    pasos_arriba_autofoco=3,
    pasos_abajo_autofoco=3,
    paso_z_autofoco=0.0025,
    max_tiles_seguidos_sin_foco=3,
    subir_al_terminar=True,
    z_seguro_xy=40.0,
    feedrate_xy=3000,
    espera_movimiento=0.5,
    kwargs_buscar_foco=None,
):
    """
    Secuencia: home (lo hace el que llama) -> buscar_foco_en_xy() en (x_ini, y_ini) -> espiral de tiles.

    dict_params_busqueda: parámetros de cámara de la búsqueda y de los autofocos (5 claves, ver camara_openmv).
    dict_params_foto: los de la foto 4K de cada tile. Los dos se validan ANTES de mover nada.
    paso_x_mm / paso_y_mm: paso entre tiles. Si son None se calculan del campo visual del 4K y de 'solape'.
    Todos se llevan a la grilla de la impresora (resolucion_x / resolucion_y).

    En cada tile: moverse_a_xy() (si fue un viaje largo la platina quedó arriba y se vuelve a buscar el foco con
    buscar_foco_en_xy()), autofocus() con la métrica que confirmó el foco inicial, foto 4K. Si un autofoco no
    confirma el pico (PicoNoConfirmado) la platina vuelve a donde estaba, la foto se saca igual y el tile queda
    marcado con foco_confirmado=False; con 'max_tiles_seguidos_sin_foco' seguidos se corta el barrido.

    Guarda en 'carpeta_salida': las fotos 'NNNN iI_jJ (x, y, z) - fecha.jpg' (el (x, y, z) es el que lee la
    reconstrucción), una subcarpeta por tile con las fotos del autofoco, tiles.csv y parametros_barrido.json.
    Devuelve {"foco_inicial": ..., "tiles": [...], "carpeta_salida": Path, "cortado": bool}.
    """

    if aumento_deteccion is None:
        aumento_deteccion = AUMENTO_DETECCION

    if not z_min_seguridad < z_arriba_seguro:
        raise ValueError("Tiene que cumplirse z_min_seguridad < z_arriba_seguro (mayor Z = más lejos de la muestra)")

    validar_dict_params_camara(dict_params_busqueda)
    validar_dict_params_camara(dict_params_foto)

    res_x, res_y = float(impresora.resolucion_x), float(impresora.resolucion_y)

    if paso_x_mm is None or paso_y_mm is None:
        campo_x, campo_y = campo_visual_4k_mm()
        paso_x_mm = paso_entre_tiles(campo_x, solape, res_x) if paso_x_mm is None else paso_x_mm
        paso_y_mm = paso_entre_tiles(campo_y, solape, res_y) if paso_y_mm is None else paso_y_mm

    paso_x_mm = paso_entre_tiles(paso_x_mm, 0.0, res_x)
    paso_y_mm = paso_entre_tiles(paso_y_mm, 0.0, res_y)

    offsets = generar_offsets_espiral(pasos_radiales_maximo)

    carpeta_salida = Path(carpeta_salida)
    carpeta_salida.mkdir(parents=True, exist_ok=True)

    # ---- 1) foco inicial ------------------------------------------------
    foco = buscar_foco_en_xy(
        camara, impresora, x_ini, y_ini, z_arriba_seguro, z_min_seguridad,
        dict_params_busqueda, aumento_deteccion,
        z_seguro_xy=z_seguro_xy, feedrate_xy=feedrate_xy, espera_movimiento=espera_movimiento,
        **(kwargs_buscar_foco or {}),
    )

    nombre_metrica = foco["metrica_confirmada"]
    metrica = FUNCIONES_METRICA[nombre_metrica]
    x_centro, y_centro = float(foco["x"]), float(foco["y"])

    print(f"Foco inicial: Z = {foco['z_confirmado']:.4f} mm con '{nombre_metrica}'. "
          f"{len(offsets)} tiles, paso x = {paso_x_mm} mm, y = {paso_y_mm} mm.")

    parametros = {
        "x_ini": x_centro, "y_ini": y_centro, "z_foco_inicial": foco["z_confirmado"],
        "metrica_autofoco": nombre_metrica, "aumento_deteccion": aumento_deteccion,
        "pasos_radiales_maximo": pasos_radiales_maximo, "paso_x_mm": paso_x_mm, "paso_y_mm": paso_y_mm,
        "solape": solape, "pasos_arriba_autofoco": pasos_arriba_autofoco,
        "pasos_abajo_autofoco": pasos_abajo_autofoco, "paso_z_autofoco": paso_z_autofoco,
        "z_arriba_seguro": z_arriba_seguro, "z_min_seguridad": z_min_seguridad,
        "dict_params_busqueda": dict_params_busqueda, "dict_params_foto": dict_params_foto,
        "fecha": datetime.now().isoformat(timespec="seconds"),
    }
    (carpeta_salida / "parametros_barrido.json").write_text(
        json.dumps(parametros, indent=2, default=str), encoding="utf-8")

    # ---- 2) espiral -----------------------------------------------------
    tiles = []

    def guardar_manifiesto():
        _escribir_tiles_csv(carpeta_salida, tiles)

    cortado = _recorrer_tiles(
        camara, impresora, offsets, 0, x_centro, y_centro, paso_x_mm, paso_y_mm, metrica, nombre_metrica,
        z_arriba_seguro, z_min_seguridad, carpeta_salida, dict_params_busqueda, dict_params_foto, aumento_deteccion,
        pasos_arriba_autofoco, pasos_abajo_autofoco, paso_z_autofoco, max_tiles_seguidos_sin_foco, z_seguro_xy,
        feedrate_xy, espera_movimiento, kwargs_buscar_foco, tiles, guardar_manifiesto,
        el_primero_ya_esta_enfocado=True,
    )

    if subir_al_terminar:
        _subir(impresora, z_seguro_xy)

    return {"foco_inicial": foco, "tiles": tiles, "carpeta_salida": carpeta_salida, "cortado": cortado}


def _subir(impresora, z_seguro_xy):
    impresora.desp_lin_000(float(impresora.posicion_x), float(impresora.posicion_y), z_seguro_xy)


CAMPOS_TILES_CSV = ["indice", "i", "j", "x", "y", "z", "foco_confirmado", "archivo"]


def _escribir_tiles_csv(carpeta_salida, tiles):
    """Reescribe tiles.csv entero (después de cada tile: si se corta el barrido queda lo hecho hasta ahí)."""

    with open(Path(carpeta_salida) / "tiles.csv", "w", newline="", encoding="utf-8") as f:
        escritor = csv.DictWriter(f, fieldnames=CAMPOS_TILES_CSV)
        escritor.writeheader()
        escritor.writerows(tiles)


def leer_tiles_csv(carpeta_salida):
    """Los tiles de tiles.csv como diccionarios con tipos (indice, i, j int; x, y, z float; foco_confirmado bool)."""

    with open(Path(carpeta_salida) / "tiles.csv", newline="", encoding="utf-8") as f:
        filas = list(csv.DictReader(f))

    return [
        {"indice": int(fila["indice"]), "i": int(fila["i"]), "j": int(fila["j"]),
         "x": float(fila["x"]), "y": float(fila["y"]), "z": float(fila["z"]),
         "foco_confirmado": fila["foco_confirmado"] == "True", "archivo": fila["archivo"]}
        for fila in filas
    ]


def _recorrer_tiles(
    camara, impresora, offsets, indice_inicial, x_centro, y_centro, paso_x_mm, paso_y_mm, metrica, nombre_metrica,
    z_arriba_seguro, z_min_seguridad, carpeta_salida, dict_params_busqueda, dict_params_foto, aumento_deteccion,
    pasos_arriba_autofoco, pasos_abajo_autofoco, paso_z_autofoco, max_tiles_seguidos_sin_foco, z_seguro_xy,
    feedrate_xy, espera_movimiento, kwargs_buscar_foco, tiles, guardar_manifiesto,
    el_primero_ya_esta_enfocado,
):
    """
    Recorre 'offsets' (lista de (i, j)): en cada tile, moverse_a_xy + autofocus + foto 4K. Agrega cada tile a
    'tiles' y llama a guardar_manifiesto() después de cada uno. Devuelve True si cortó por tiles seguidos sin foco.
    El primer offset no se mueve si 'el_primero_ya_esta_enfocado' (la platina ya está ahí, en el foco).
    """

    total = len(offsets)
    seguidos_sin_foco = 0

    for orden, (i, j) in enumerate(offsets):
        indice = indice_inicial + orden
        x = x_centro + i * paso_x_mm
        y = y_centro + j * paso_y_mm

        if orden == 0 and el_primero_ya_esta_enfocado:
            largo = False
        else:
            largo = moverse_a_xy(impresora, x, y, z_seguro_xy, feedrate_xy=feedrate_xy,
                                 espera_movimiento=espera_movimiento)

        if largo:
            # la platina quedó arriba y desenfocada: se vuelve a buscar el foco acá
            foco_tile = buscar_foco_en_xy(
                camara, impresora, x, y, z_arriba_seguro, z_min_seguridad, dict_params_busqueda,
                aumento_deteccion, z_seguro_xy=z_seguro_xy, feedrate_xy=feedrate_xy,
                espera_movimiento=espera_movimiento, **(kwargs_buscar_foco or {}))
            metrica_tile = FUNCIONES_METRICA[foco_tile["metrica_confirmada"]]
        else:
            metrica_tile = metrica

        camara.config_de_una(dict_params_busqueda)
        carpeta_autofoco = carpeta_salida / f"{indice:04d} i{i}_j{j}"

        foco_confirmado = True
        try:
            autofocus(
                camara, impresora, metrica_tile,
                pasos_arriba=_pasos_arriba_posibles(impresora, z_arriba_seguro, pasos_arriba_autofoco, paso_z_autofoco),
                pasos_abajo=_pasos_abajo_posibles(impresora, z_min_seguridad, pasos_abajo_autofoco, paso_z_autofoco),
                paso_z=paso_z_autofoco, espera_movimiento=0.3,
                graficamos=False, guardamos=True, carpeta_guardado=carpeta_autofoco,
                z_min_seguridad=z_min_seguridad, z_max_seguro=z_arriba_seguro,
            )
        except PicoNoConfirmado as error:
            foco_confirmado = False
            print(f"[AVISO] Tile {indice} (i={i}, j={j}): pico no confirmado ({error}). Foto con el Z anterior.")

        seguidos_sin_foco = 0 if foco_confirmado else seguidos_sin_foco + 1

        camara.config_de_una(dict_params_foto)
        image_data = camara.capturar()

        nombre = (f"{indice:04d} i{i}_j{j} ({impresora.posicion_x}, {impresora.posicion_y}, "
                  f"{impresora.posicion_z}) - {datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}")
        archivo = camara.guardar_imagen(image_data=image_data, carpeta=carpeta_salida, nombre=nombre, mostrar=False)

        print(f"[{orden + 1}/{total}] (i={i}, j={j}) -> "
              f"({impresora.posicion_x}, {impresora.posicion_y}, {impresora.posicion_z})"
              f"{'' if foco_confirmado else '  SIN FOCO CONFIRMADO'}")

        tiles.append({
            "indice": indice, "i": i, "j": j,
            "x": float(impresora.posicion_x), "y": float(impresora.posicion_y), "z": float(impresora.posicion_z),
            "foco_confirmado": foco_confirmado, "archivo": str(archivo),
        })
        guardar_manifiesto()

        if seguidos_sin_foco >= max_tiles_seguidos_sin_foco:
            print(f"[CORTE] {seguidos_sin_foco} tiles seguidos sin foco confirmado: se corta el barrido.")
            return True

    return False


def extender_barrido_mosaico(
    camara,
    impresora,
    carpeta_salida,
    pasos_radiales_maximo,
    z_arriba_seguro=None,
    z_min_seguridad=None,
    dict_params_busqueda=None,
    dict_params_foto=None,
    aumento_deteccion=None,
    margen_bajada_mm=0.05,
    max_tiles_seguidos_sin_foco=3,
    subir_al_terminar=True,
    z_seguro_xy=40.0,
    feedrate_xy=3000,
    espera_movimiento=0.5,
    kwargs_buscar_foco=None,
):
    """
    Agrega a un barrido ya hecho los tiles que faltan hasta 'pasos_radiales_maximo' (r = 4 y 5, por ejemplo),
    SIN volver a sacar los que ya están. Lee de 'carpeta_salida' el centro, los pasos, la métrica del autofoco,
    los diccionarios de cámara y los límites de Z (parametros_barrido.json) y los tiles hechos (tiles.csv), así
    la grilla es EXACTAMENTE la misma. Los parámetros que se pasen (límites de Z, diccionarios, aumentos) pisan
    a los del JSON.

    Cómo arranca: va (viaje largo, a z_seguro_xy) al primer tile que falta y baja a 'margen_bajada_mm' por encima
    del Z del tile ya hecho más cercano; ahí hace un autofoco ancho (cubre ese margen). Si no confirma el pico,
    cae a buscar_foco_en_xy() completo en ese tile. Así no hay que bajar desde z_arriba_seguro de nuevo.
    Después sigue como el barrido: autofocus() + foto 4K en cada tile. Los tiles nuevos siguen la numeración
    (índice) y se agregan a tiles.csv; parametros_barrido.json suma una entrada en "extensiones".

    Devuelve {"tiles_nuevos": [...], "tiles": [todos], "carpeta_salida": Path, "cortado": bool}.
    """

    carpeta_salida = Path(carpeta_salida)
    parametros = json.loads((carpeta_salida / "parametros_barrido.json").read_text(encoding="utf-8"))
    previos = leer_tiles_csv(carpeta_salida)

    def _tupla_whitebal(d):
        return {**d, "whitebal": tuple(d["whitebal"]) if d["whitebal"] is not None else None}

    dict_params_busqueda = dict_params_busqueda or _tupla_whitebal(parametros["dict_params_busqueda"])
    dict_params_foto = dict_params_foto or _tupla_whitebal(parametros["dict_params_foto"])
    aumento_deteccion = aumento_deteccion or parametros["aumento_deteccion"]
    z_arriba_seguro = parametros["z_arriba_seguro"] if z_arriba_seguro is None else z_arriba_seguro
    z_min_seguridad = parametros["z_min_seguridad"] if z_min_seguridad is None else z_min_seguridad

    if not z_min_seguridad < z_arriba_seguro:
        raise ValueError("Tiene que cumplirse z_min_seguridad < z_arriba_seguro (mayor Z = más lejos de la muestra)")

    validar_dict_params_camara(dict_params_busqueda)
    validar_dict_params_camara(dict_params_foto)

    nombre_metrica = parametros["metrica_autofoco"]
    metrica = FUNCIONES_METRICA[nombre_metrica]
    x_centro, y_centro = parametros["x_ini"], parametros["y_ini"]
    paso_x_mm, paso_y_mm = parametros["paso_x_mm"], parametros["paso_y_mm"]
    pasos_arriba = parametros["pasos_arriba_autofoco"]
    pasos_abajo = parametros["pasos_abajo_autofoco"]
    paso_z = parametros["paso_z_autofoco"]

    hechos = {(t["i"], t["j"]) for t in previos}
    offsets = [celda for celda in generar_offsets_espiral(pasos_radiales_maximo) if celda not in hechos]

    if not offsets:
        raise ValueError(f"Con pasos_radiales_maximo = {pasos_radiales_maximo} no falta ningún tile: ya están todos.")

    referencias = [t for t in previos if t["foco_confirmado"]] or previos
    i0, j0 = offsets[0]
    referencia = min(referencias, key=lambda t: (t["i"] - i0) ** 2 + (t["j"] - j0) ** 2)
    x0, y0 = x_centro + i0 * paso_x_mm, y_centro + j0 * paso_y_mm

    z_bajada = min(referencia["z"] + margen_bajada_mm, z_arriba_seguro)

    if z_bajada < z_min_seguridad:
        raise RiesgoDeColision(f"El Z de partida ({z_bajada}) está por debajo de z_min_seguridad ({z_min_seguridad}).")

    print(f"Extensión: {len(offsets)} tiles nuevos (ya había {len(previos)}). Empieza en (i={i0}, j={j0}), "
          f"cerca del tile {referencia['indice']} (Z = {referencia['z']}).")

    # ---- primer tile: ir, bajar al Z del vecino + margen y autofoco ancho ----
    moverse_a_xy(impresora, x0, y0, z_seguro_xy, feedrate_xy=feedrate_xy, espera_movimiento=espera_movimiento)

    if float(impresora.posicion_z) > z_bajada:
        impresora.desp_lin_000(float(impresora.posicion_x), float(impresora.posicion_y), z_bajada)

    pasos_anchos = int(np.ceil(margen_bajada_mm / paso_z)) + 3
    camara.config_de_una(dict_params_busqueda)

    try:
        autofocus(
            camara, impresora, metrica,
            pasos_arriba=_pasos_arriba_posibles(impresora, z_arriba_seguro, pasos_anchos, paso_z),
            pasos_abajo=_pasos_abajo_posibles(impresora, z_min_seguridad, pasos_anchos, paso_z),
            paso_z=paso_z, espera_movimiento=0.3, graficamos=False, guardamos=False,
            z_min_seguridad=z_min_seguridad, z_max_seguro=z_arriba_seguro,
        )
    except PicoNoConfirmado as error:
        print(f"[AVISO] El autofoco ancho no confirmó el pico ({error}). Se hace buscar_foco_en_xy() en este tile.")
        buscar_foco_en_xy(
            camara, impresora, x0, y0, z_arriba_seguro, z_min_seguridad, dict_params_busqueda, aumento_deteccion,
            z_seguro_xy=z_seguro_xy, feedrate_xy=feedrate_xy, espera_movimiento=espera_movimiento,
            **(kwargs_buscar_foco or {}))

    # ---- el resto ----
    tiles = list(previos)
    primer_indice = max(t["indice"] for t in previos) + 1

    def guardar_manifiesto():
        _escribir_tiles_csv(carpeta_salida, tiles)

    cortado = _recorrer_tiles(
        camara, impresora, offsets, primer_indice, x_centro, y_centro, paso_x_mm, paso_y_mm, metrica, nombre_metrica,
        z_arriba_seguro, z_min_seguridad, carpeta_salida, dict_params_busqueda, dict_params_foto, aumento_deteccion,
        pasos_arriba, pasos_abajo, paso_z, max_tiles_seguidos_sin_foco, z_seguro_xy, feedrate_xy, espera_movimiento,
        kwargs_buscar_foco, tiles, guardar_manifiesto, el_primero_ya_esta_enfocado=True,
    )

    parametros.setdefault("extensiones", []).append({
        "fecha": datetime.now().isoformat(timespec="seconds"),
        "pasos_radiales_maximo": pasos_radiales_maximo,
        "tiles_nuevos": len(tiles) - len(previos),
        "z_arriba_seguro": z_arriba_seguro, "z_min_seguridad": z_min_seguridad,
    })
    (carpeta_salida / "parametros_barrido.json").write_text(
        json.dumps(parametros, indent=2, default=str), encoding="utf-8")

    if subir_al_terminar:
        _subir(impresora, z_seguro_xy)

    return {"tiles_nuevos": tiles[len(previos):], "tiles": tiles, "carpeta_salida": carpeta_salida, "cortado": cortado}
