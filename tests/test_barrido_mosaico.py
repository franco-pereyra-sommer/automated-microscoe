# %%

"""
Pruebas de la app 26.11.17 barrido mosaico (espiral.py y barrido_mosaico.py) con impresora sobre serie simulado y
cámara falsa de plano de foco inclinado. NO prueban el equipo real ni los números de las métricas.

Creado el 2026-11-17.
"""

import contextlib
import io
import json
import sys
import tempfile
from pathlib import Path

from simuladores import RAIZ, CamaraFalsa, CamaraFalsaPlanoInclinado, crear_impresora_falsa, sin_esperas

CARPETA_APP = Path(RAIZ) / "26.11.17 barrido mosaico"
sys.path.insert(0, str(CARPETA_APP))

import barrido_mosaico  # noqa: E402
import espiral  # noqa: E402

X, Y = 100.0, 100.0
Z_FOCO = 27.7
Z_ARRIBA, Z_MIN = 27.9, 27.5
DICT_BUSQ = {"pixformat": "GRAYSCALE", "resolucion": "QVGA", "exposure_us": 50000, "gain_db": 25,
             "whitebal": (66.22236, 61.43028, 60.206)}
DICT_FOTO = {**DICT_BUSQ, "pixformat": "RGB565", "resolucion": "WQXGA2"}
AUMENTO = {"varianza": 5.0}


def test_espiral_cubre_la_grilla_sin_repetir():
    for n in range(0, 5):
        offsets = espiral.generar_offsets_espiral(n)
        assert len(offsets) == len(set(offsets)) == (2 * n + 1) ** 2
        assert offsets[0] == (0, 0)
        assert all(max(abs(i), abs(j)) <= n for i, j in offsets)


def test_pasos_en_la_grilla_de_la_impresora():
    assert espiral.paso_entre_tiles(0.0835, 0.5, 0.0125) == 0.0375
    assert espiral.paso_entre_tiles(0.0001, 0.0, 0.0125) == 0.0125


def _correr(z_inicial=Z_ARRIBA, pendiente_x=0.0, pendiente_y=0.0, **kwargs):
    impresora = crear_impresora_falsa()
    impresora.desp_lin_000(X, Y, z_inicial)
    camara = CamaraFalsaPlanoInclinado(impresora, Z_FOCO, pendiente_x=pendiente_x, pendiente_y=pendiente_y)
    carpeta = tempfile.mkdtemp()
    kwargs.setdefault("paso_x_mm", 0.0375)
    kwargs.setdefault("paso_y_mm", 0.05)
    kwargs.setdefault("pasos_radiales_maximo", 1)
    with sin_esperas(), contextlib.redirect_stdout(io.StringIO()):
        res = barrido_mosaico.barrido_mosaico(
            camara, impresora, X, Y, Z_ARRIBA, Z_MIN, carpeta, DICT_BUSQ, DICT_FOTO, aumento_deteccion=AUMENTO, **kwargs)
    return impresora, camara, res, Path(carpeta)


def test_barrido_saca_una_foto_por_tile_enfocada_y_deja_manifiesto():
    impresora, camara, res, carpeta = _correr(pendiente_x=0.01)

    assert len(res["tiles"]) == 9 and not res["cortado"]
    assert len(list(carpeta.glob("*.jpg"))) == 9
    assert (carpeta / "tiles.csv").exists()
    assert json.loads((carpeta / "parametros_barrido.json").read_text(encoding="utf-8"))["metrica_autofoco"]
    assert all(t["foco_confirmado"] for t in res["tiles"])
    # el foco se mueve con el plano inclinado: cada tile quedó cerca de su Z de foco
    for t in res["tiles"]:
        esperado = Z_FOCO + 0.01 * (t["x"] - X)
        assert abs(t["z"] - esperado) <= 0.0025 + 1e-9, t
    # el tile central usa el foco de buscar_foco_en_xy y hay subcarpetas de autofoco
    assert len([p for p in carpeta.iterdir() if p.is_dir()]) == 9


def test_las_fotos_van_en_4k_y_el_autofoco_en_qvga():
    _, camara, _, _ = _correr()
    resoluciones = [d["resolucion"] for d in camara.llamadas_config_de_una]
    assert resoluciones[0] == "QVGA" and "WQXGA2" in resoluciones


def test_no_se_mueve_nada_si_un_diccionario_es_malo():
    impresora = crear_impresora_falsa()
    impresora.desp_lin_000(X, Y, Z_ARRIBA)
    impresora.ser.escrituras.clear()
    camara = CamaraFalsa(impresora, Z_FOCO)
    malo = {k: v for k, v in DICT_FOTO.items() if k != "gain_db"}
    try:
        barrido_mosaico.barrido_mosaico(camara, impresora, X, Y, Z_ARRIBA, Z_MIN, tempfile.mkdtemp(), DICT_BUSQ, malo)
    except (ValueError, TypeError):
        pass
    else:
        raise AssertionError("tenía que fallar")
    assert impresora.ser.escrituras == []


def test_los_pasos_se_llevan_a_la_grilla_de_la_impresora():
    _, _, res, _ = _correr(paso_x_mm=0.04, paso_y_mm=0.07)      # 0.04 -> 0.04 (3.2 pasos) ; 0.07 -> 0.0700 (5.6 pasos)
    xs = sorted({round(t["x"], 4) for t in res["tiles"]})
    pasos = [round((b - a) / 0.0125, 6) for a, b in zip(xs, xs[1:])]
    assert all(abs(p - round(p)) < 1e-6 for p in pasos), pasos


def _barrido_y_extension(pendiente_x=0.01, radio_inicial=1, radio_nuevo=2):
    impresora = crear_impresora_falsa()
    impresora.desp_lin_000(X, Y, Z_ARRIBA)
    camara = CamaraFalsaPlanoInclinado(impresora, Z_FOCO, pendiente_x=pendiente_x)
    carpeta = Path(tempfile.mkdtemp())
    with sin_esperas(), contextlib.redirect_stdout(io.StringIO()):
        barrido_mosaico.barrido_mosaico(
            camara, impresora, X, Y, Z_ARRIBA, Z_MIN, carpeta, DICT_BUSQ, DICT_FOTO, aumento_deteccion=AUMENTO,
            pasos_radiales_maximo=radio_inicial, paso_x_mm=0.0375, paso_y_mm=0.05)
        fotos_antes = sorted(p.name for p in carpeta.glob("*.jpg"))

        llamadas = []
        original = barrido_mosaico.buscar_foco_en_xy
        barrido_mosaico.buscar_foco_en_xy = lambda *a, **k: llamadas.append(1) or original(*a, **k)
        try:
            res = barrido_mosaico.extender_barrido_mosaico(camara, impresora, carpeta, radio_nuevo)
        finally:
            barrido_mosaico.buscar_foco_en_xy = original
    return impresora, camara, carpeta, res, fotos_antes, llamadas


def test_extender_agrega_solo_los_tiles_que_faltan_sin_repetir_los_hechos():
    impresora, camara, carpeta, res, fotos_antes, llamadas = _barrido_y_extension()

    assert len(res["tiles_nuevos"]) == 25 - 9 and not res["cortado"]
    assert all(max(abs(t["i"]), abs(t["j"])) == 2 for t in res["tiles_nuevos"])
    assert len({(t["i"], t["j"]) for t in res["tiles"]}) == 25
    assert [t["indice"] for t in res["tiles"]] == list(range(25))
    # las fotos viejas siguen y no se tocaron; hay una nueva por tile nuevo
    fotos_ahora = sorted(p.name for p in carpeta.glob("*.jpg"))
    assert set(fotos_antes) <= set(fotos_ahora) and len(fotos_ahora) == 25
    # tiles.csv tiene los 25 y el JSON anota la extensión
    assert len(barrido_mosaico.leer_tiles_csv(carpeta)) == 25
    assert json.loads((carpeta / "parametros_barrido.json").read_text(encoding="utf-8"))["extensiones"][0]["tiles_nuevos"] == 16
    # no hizo la búsqueda completa: arrancó del Z del tile vecino
    assert llamadas == []
    # y quedó enfocado en cada tile nuevo
    for t in res["tiles_nuevos"]:
        assert t["foco_confirmado"] and abs(t["z"] - (Z_FOCO + 0.01 * (t["x"] - X))) <= 0.0025 + 1e-9, t


def test_extender_pide_algo_que_no_falta_y_falla_sin_mover():
    impresora, camara, carpeta, res, _, _ = _barrido_y_extension()
    impresora.ser.escrituras.clear()
    try:
        with sin_esperas(), contextlib.redirect_stdout(io.StringIO()):
            barrido_mosaico.extender_barrido_mosaico(camara, impresora, carpeta, 2)
    except ValueError:
        pass
    else:
        raise AssertionError("tenía que fallar")
    assert impresora.ser.escrituras == []
