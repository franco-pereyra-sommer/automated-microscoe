# %%

"""
Pruebas de comparacion_multifoto.py y graficos_multifoto.py con glóbulos y puntos sintéticos (sin hardware, sin fotos).

Correr:  python test_comparacion_multifoto.py     (desde esta carpeta, o con pixi run python ...)
Que pase no reemplaza mirar las fotos reales: la imagen sintética no tiene halos, aberraciones, suciedad ni JPEG, y
estas pruebas no corren correr_comparacion_multifoto.ejecutar() con archivos (eso se prueba con las fotos).
"""

import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import numpy as np

from campo_comun import RectanguloImageJ
from circulos_imagej import CirculoImageJ
from comparacion_multifoto import (
    FACTOR_RESOLUCION,
    MAGNITUDES,
    RESOLUCION,
    CONTRASTE,
    cocientes_de_un_globulo,
    comparar_canal,
    comparar_magnitud,
    circulos_con_diametro_raro,
    error_relativo_escala,
    extremos_porcentaje_peor,
    porcentaje_peor,
    COLUMNAS_TABLA_INFORME,
    filas_coeficientes_por_combinacion,
    filas_resumen_por_foto,
    filas_tabla_informe,
    medir_foto,
    medir_un_globulo,
    numerar_en_comun,
    resumir_globulos,
    texto_tabla_informe,
    valores_por_rayo,
)
from graficos_multifoto import graficar_campo, graficar_rayos
from resolucion_contraste import canal_de_trabajo
from test_perfiles_de_borde import globulo_sintetico


def _circulo(indice, fila=160.0, col=160.0, diametro=100.0):
    return CirculoImageJ(indice=indice, centro_fila_px=fila, centro_col_px=col, diametro_px=diametro)


def prueba_factor_resolucion():
    sigma = 4.0
    imagen = globulo_sintetico(sigma=sigma)
    medicion = medir_foto(imagen, {1: _circulo(1)}, "gris", um_por_px=0.05)[1]
    esperado = np.sqrt(2.0) * sigma
    print(f"  sigma {sigma} px -> resolución {medicion.resolucion_px:.3f} px (esperado raíz(2)*sigma = {esperado:.3f}), "
          f"{medicion.resolucion_um:.4f} um, {medicion.n_validos}/{medicion.n_rayos} rayos")
    assert abs(FACTOR_RESOLUCION - np.sqrt(2.0)) < 1e-15
    assert abs(medicion.resolucion_px - esperado) / esperado < 0.06
    assert abs(medicion.resolucion_px / FACTOR_RESOLUCION - medicion.resultado.sigma_mediana_px) < 1e-9
    assert abs(medicion.resolucion_um - medicion.resolucion_px * 0.05) < 1e-12


def prueba_contraste_y_dispersion_de_rayos():
    imagen = globulo_sintetico(sigma=4.0, fondo=200.0, celula=100.0)
    medicion = medir_foto(imagen, {1: _circulo(1)}, "gris")[1]
    esperado = 100.0 / 300.0                                   # Michelson (F - C) / (F + C)
    resolucion, michelson = valores_por_rayo(medicion.resultado)
    print(f"  Michelson {medicion.contraste:.4f} (esperado {esperado:.4f}); dispersión entre rayos: resolución {medicion.disp_resolucion_px:.3f} px, "
          f"contraste {medicion.disp_contraste:.4f}")
    assert abs(medicion.contraste - esperado) < 0.01
    assert abs(medicion.disp_resolucion_px - np.std(resolucion, ddof=1)) < 1e-12
    assert abs(medicion.disp_contraste - np.std(michelson, ddof=1)) < 1e-12
    assert abs(medicion.resolucion_px - np.median(resolucion)) < 1e-12 and abs(medicion.contraste - np.median(michelson)) < 1e-12
    assert medicion.resolucion_px > 0 and np.isnan(medicion.resolucion_um)     # sin escala no hay um


def prueba_sin_globulo_no_inventa_valores():
    imagen = np.full((200, 200), 150.0) + np.random.default_rng(1).normal(0.0, 1.5, (200, 200))
    medicion = medir_foto(imagen, {5: _circulo(5, 100.0, 100.0, 80.0)}, "gris")[5]
    print(f"  imagen sin glóbulo -> {medicion.n_validos}/{medicion.n_rayos} rayos, válida: {medicion.valida}, aviso: {medicion.advertencia[:60]}")
    assert not medicion.valida and np.isnan(medicion.resolucion_px) and medicion.advertencia


def prueba_cocientes_a_mano():
    valores = {"c1": {1: 2.0}, "c2": {1: 4.0}, "m1": {1: 1.0}, "m2": {1: 2.0}, "m3": {1: 4.0}}
    cocientes = cocientes_de_un_globulo({f: valores[f][1] for f in ("c1", "c2")}, {f: valores[f][1] for f in ("m1", "m2", "m3")})
    esperados = {("c1", "m1"): 2.0, ("c1", "m2"): 1.0, ("c1", "m3"): 0.5, ("c2", "m1"): 4.0, ("c2", "m2"): 2.0, ("c2", "m3"): 1.0}
    assert cocientes == esperados
    comparacion = comparar_magnitud(valores, ["c1", "c2"], ["m1", "m2", "m3"], [1], RESOLUCION)
    g = comparacion.por_globulo[0]
    print(f"  glóbulo 1: media {g.media:.4f} (a mano 1.75), desvío {g.desvio:.4f} (a mano 1.2550), n {g.n}")
    assert g.n == 6 and abs(g.media - 1.75) < 1e-12 and abs(g.desvio - np.sqrt(7.875 / 5.0)) < 1e-12
    assert abs(g.desvio - np.std(list(esperados.values()), ddof=1)) < 1e-12


def prueba_resumen_global():
    por_globulo = {n: v for n, v in zip(range(1, 17), np.linspace(1.0, 2.5, 16))}
    por_globulo[7] = 0.8
    por_globulo[12] = 3.1
    resumen = resumir_globulos(por_globulo)
    valores = np.array(list(por_globulo.values()))
    print(f"  media {resumen.media:.4f}, desvío {resumen.desvio:.4f}, rango {resumen.minimo} (glóbulo {resumen.globulo_minimo}) a "
          f"{resumen.maximo} (glóbulo {resumen.globulo_maximo}), SD/raíz(n) {resumen.error_estandar:.4f}")
    assert resumen.n == 16 and abs(resumen.media - valores.mean()) < 1e-12
    assert abs(resumen.desvio - valores.std(ddof=1)) < 1e-12
    assert (resumen.minimo, resumen.globulo_minimo, resumen.maximo, resumen.globulo_maximo) == (0.8, 7, 3.1, 12)
    assert abs(resumen.error_estandar - valores.std(ddof=1) / 4.0) < 1e-12
    assert abs(resumen.media_geometrica - np.exp(np.log(valores).mean())) < 1e-12
    assert abs(resumen.mediana - np.median(valores)) < 1e-12
    por_globulo[3] = np.nan
    assert resumir_globulos(por_globulo).n == 15, "un glóbulo sin valor no entra"


def prueba_falta_una_foto():
    # el glóbulo 2 no tiene valor en la foto c2 (círculo mal marcado): usa las 3 combinaciones con c1; el 3 no tiene ninguna
    nan = np.nan
    valores = {"c1": {1: 2.0, 2: 3.0, 3: 5.0}, "c2": {1: 2.2, 2: nan, 3: nan},
               "m1": {1: 1.0, 2: 1.5, 3: nan}, "m2": {1: 1.1, 2: 1.5, 3: nan}, "m3": {1: 0.9, 2: 1.5, 3: nan}}
    comparacion = comparar_magnitud(valores, ["c1", "c2"], ["m1", "m2", "m3"], [1, 2, 3], RESOLUCION)
    n = {c.numero: c.n for c in comparacion.por_globulo}
    print(f"  combinaciones por glóbulo {n}; glóbulos en el resumen global: {comparacion.global_.n}")
    assert n == {1: 6, 2: 3, 3: 0}
    sin_c2 = comparacion.por_globulo[1]                      # los tres cocientes valen 2.0: media 2.0 y desvío 0 (con 3 combinaciones sí hay desvío)
    assert abs(sin_c2.media - 2.0) < 1e-12 and sin_c2.desvio == 0.0
    assert np.isnan(comparacion.por_globulo[2].media) and np.isnan(comparacion.por_globulo[2].desvio)
    assert comparacion.global_.n == 2


def prueba_escalas_distintas():
    # construido: sigma 6 px a 0.04 um/px (0.24 um) y contraste (200, 100); mesa: sigma 3 px a 0.09 um/px (0.27 um) y contraste (200, 150).
    # En píxeles el construido parece el DOBLE de ancho; en micrómetros es 0.889 veces: el cociente tiene que usar las escalas.
    imagenes = {"c1": globulo_sintetico(sigma=6.0, fondo=200.0, celula=100.0), "m1": globulo_sintetico(sigma=3.0, fondo=200.0, celula=150.0)}
    escalas = {"c1": 0.04, "m1": 0.09}
    mediciones = {f: medir_foto(imagen, {1: _circulo(1)}, "gris", um_por_px=escalas[f]) for f, imagen in imagenes.items()}
    comparaciones = comparar_canal(mediciones, ["c1"], ["m1"], [1])
    resolucion = comparaciones[RESOLUCION].global_.media
    contraste = comparaciones[CONTRASTE].global_.media
    en_px = mediciones["c1"][1].resolucion_px / mediciones["m1"][1].resolucion_px
    print(f"  resolución const/mesa {resolucion:.3f} (esperado {0.24 / 0.27:.3f}; en píxeles daría {en_px:.2f}); contraste {contraste:.3f} (esperado {(1 / 3) / (50 / 350):.3f})")
    assert abs(resolucion - 0.24 / 0.27) / (0.24 / 0.27) < 0.08
    assert abs(en_px - 2.0) / 2.0 < 0.08
    assert abs(contraste - (1 / 3) / (50 / 350)) / ((1 / 3) / (50 / 350)) < 0.03
    assert set(comparaciones) == set(MAGNITUDES)


def prueba_error_de_escala():
    assert abs(error_relativo_escala(0.003, 0.004) - 0.005) < 1e-15


def _puntos_separados(n, ancho, alto, separacion, semilla):
    azar = np.random.default_rng(semilla)
    puntos = []
    while len(puntos) < n:
        p = azar.uniform([60, 60], [ancho - 60, alto - 60])
        if all(np.hypot(*(p - q)) > separacion for q in puntos):
            puntos.append(p)
    return np.array(puntos)


def _circulo_en_xy(indice, x, y, diametro):
    """CirculoImageJ con el centro dado en coordenadas de borde de píxel de ImageJ (x, y)."""
    return CirculoImageJ(indice=indice, centro_fila_px=float(y) - 0.5, centro_col_px=float(x) - 0.5, diametro_px=float(diametro))


def prueba_numeracion_en_comun():
    # referencia: 12 glóbulos en una foto de 800 x 600. "otra": ve el mismo campo a la mitad de escala, dentro de una foto de 600 x 400,
    # con el campo en el rectángulo (100, 50, 400, 300); sus círculos están desordenados, hay 3 de glóbulos que la referencia no
    # tiene (fuera del campo) y el círculo del glóbulo 4 quedó mal marcado (diámetro 10 veces el normal).
    puntos = _puntos_separados(12, 800, 600, 110, semilla=3)
    referencia = [_circulo_en_xy(i + 1, x, y, 50.0) for i, (x, y) in enumerate(puntos)]
    en_otra = 0.5 * puntos + np.array([100.0, 50.0])
    orden = np.random.default_rng(7).permutation(12)
    otros = [(int(k), en_otra[k]) for k in orden]
    circulos_otra = []
    for posicion, (k, (x, y)) in enumerate(otros, start=1):
        circulos_otra.append(_circulo_en_xy(posicion, x, y, 250.0 if k == 3 else 25.0))
    for extra, (x, y) in enumerate([(20, 20), (580, 30), (30, 380)], start=13):
        circulos_otra.append(_circulo_en_xy(extra, x, y, 25.0))
    numeracion = numerar_en_comun({"ref": referencia, "otra": circulos_otra}, "ref", {"otra": RectanguloImageJ(100.0, 50.0, 400.0, 300.0)},
                                  {"ref": (800, 600), "otra": (600, 400)})
    comunes = numeracion.circulos["otra"]
    print(f"  glóbulos con círculo en 'otra': {sorted(comunes)}; avisos: {len(numeracion.avisos)}")
    for aviso in numeracion.avisos:
        print(f"    ! {aviso}")
    assert sorted(comunes) == [n for n in range(1, 13) if n != 4]
    for numero, circulo in comunes.items():
        esperado = en_otra[numero - 1]
        assert abs(circulo.centro_col_px + 0.5 - esperado[0]) < 1e-9 and abs(circulo.centro_fila_px + 0.5 - esperado[1]) < 1e-9
    assert 4 in numeracion.predichos["otra"]
    fila, col, diametro = numeracion.predichos["otra"][4]
    assert abs(col + 0.5 - en_otra[3][0]) < 1.0 and abs(fila + 0.5 - en_otra[3][1]) < 1.0 and abs(diametro - 25.0) < 1.5
    assert any("no se usa" in a for a in numeracion.avisos) and any("glóbulo 4 no tiene" in a for a in numeracion.avisos)
    assert any(f["foto"] == "otra" and f["globulo"] == 4 and f["estado"].startswith("sin círculo") for f in numeracion.filas)
    assert len([f for f in numeracion.filas if f["foto"] == "otra" and f["estado"] == "ok"]) == 11


def prueba_circulos_raros():
    circulos = [_circulo(i, diametro=d) for i, d in enumerate([100, 105, 98, 110, 95, 480, 30], start=1)]
    raros = circulos_con_diametro_raro(circulos)
    print(f"  círculos de diámetro raro: {sorted(raros)}")
    assert sorted(raros) == [6, 7]
    assert circulos_con_diametro_raro([]) == {}


def prueba_coeficiente_por_combinacion():
    # Todos los glóbulos valen lo mismo en cada foto, pero las fotos difieren entre sí: el desvío ENTRE GLÓBULOS es 0 y sin embargo el
    # coeficiente depende mucho de qué fotos se comparan. Eso es lo que tiene que mostrar entre_combinaciones.
    globulos = [1, 2, 3, 4]
    valores = {"c1": {n: 2.0 for n in globulos}, "c2": {n: 3.0 for n in globulos},
               "m1": {n: 1.0 for n in globulos}, "m2": {n: 2.0 for n in globulos}, "m3": {n: 4.0 for n in globulos}}
    comparacion = comparar_magnitud(valores, ["c1", "c2"], ["m1", "m2", "m3"], globulos, RESOLUCION)
    por_combinacion = {(c.foto_construido, c.foto_mesa): c for c in comparacion.por_combinacion}
    esperado = {("c1", "m1"): 2.0, ("c1", "m2"): 1.0, ("c1", "m3"): 0.5, ("c2", "m1"): 3.0, ("c2", "m2"): 1.5, ("c2", "m3"): 0.75}
    resumen = comparacion.entre_combinaciones
    print(f"  coeficiente global {comparacion.global_.media:.4f} ± {comparacion.global_.desvio:.4f} entre glóbulos; según la combinación de fotos "
          f"va de {resumen.minimo:.2f} {resumen.combinacion_minima} a {resumen.maximo:.2f} {resumen.combinacion_maxima}, desvío {resumen.desvio:.4f}")
    assert set(por_combinacion) == set(esperado)
    for clave, valor in esperado.items():
        assert abs(por_combinacion[clave].media - valor) < 1e-12 and por_combinacion[clave].n == 4 and por_combinacion[clave].desvio == 0.0
    media = sum(esperado.values()) / 6.0
    assert abs(comparacion.global_.media - media) < 1e-12 and comparacion.global_.desvio == 0.0
    assert abs(resumen.media - media) < 1e-12 and resumen.n == 6
    assert resumen.minimo == 0.5 and resumen.combinacion_minima == ("c1", "m3") and resumen.maximo == 3.0 and resumen.combinacion_maxima == ("c2", "m1")
    assert abs(resumen.desvio - float(np.std(list(esperado.values()), ddof=1))) < 1e-12
    assert abs(comparacion.media_por_foto["c2"] - 3.0) < 1e-12 and abs(comparacion.media_por_foto["m3"] - 4.0) < 1e-12
    # una foto sin valor en un glóbulo: esa combinación cuenta con un glóbulo menos
    valores["m3"][2] = float("nan")
    de_nuevo = comparar_magnitud(valores, ["c1", "c2"], ["m1", "m2", "m3"], globulos, RESOLUCION)
    cantidades = {(c.foto_construido, c.foto_mesa): c.n for c in de_nuevo.por_combinacion}
    assert cantidades[("c1", "m3")] == 3 and cantidades[("c1", "m1")] == 4


def prueba_tabla_del_informe():
    valores = {"c1": {n: 0.30 + 0.01 * n for n in range(1, 5)}, "c2": {n: 0.32 + 0.01 * n for n in range(1, 5)},
               "m1": {n: 0.20 for n in range(1, 5)}, "m2": {n: 0.21 for n in range(1, 5)}, "m3": {n: 0.22 for n in range(1, 5)}}
    comparacion = {RESOLUCION: comparar_magnitud(valores, ["c1", "c2"], ["m1", "m2", "m3"], [1, 2, 3, 4], RESOLUCION),
                   CONTRASTE: comparar_magnitud(valores, ["c1", "c2"], ["m1", "m2", "m3"], [1, 2, 3, 4], CONTRASTE)}
    filas = filas_tabla_informe("gris", comparacion, 0.0028)
    texto = texto_tabla_informe({"gris": filas}, "gris", {"gris": comparacion})
    print(texto)
    assert [f["magnitud"] for f in filas] == list(MAGNITUDES)
    assert filas[0]["error_sistematico_escala_rel"] == 0.0028 and filas[1]["error_sistematico_escala_rel"] == 0.0
    assert filas[0]["n_globulos"] == 4 and np.isfinite(filas[0]["desvio_entre_globulos"])
    assert "cociente construido / mesa" in texto and "Canal gris" in texto
    assert "según la combinación de fotos" in texto and "valor medio por foto" in texto
    for columna in ("coef_combinacion_minimo", "coef_combinacion_maximo", "desvio_entre_combinaciones_de_fotos"):
        assert np.isfinite(filas[0][columna])
    assert filas[0]["combinacion_minima"] == "c1 / m3" and filas[0]["combinacion_maxima"] == "c2 / m1"
    combinaciones = filas_coeficientes_por_combinacion("gris", comparacion)
    assert len(combinaciones) == 2 * 6 and {f["magnitud"] for f in combinaciones} == set(MAGNITUDES)
    assert all(f["n_globulos"] == 4 for f in combinaciones)
    # porcentaje de "peor": en estos datos el construido tiene el valor mayor en las dos magnitudes, así que es peor en
    # resolución (borde más ancho) y mejor en contraste (porcentaje negativo)
    for fila in filas:
        assert fila["peor_minimo_pct"] <= fila["peor_promedio_pct"] <= fila["peor_maximo_pct"]
        assert fila["peor_combinacion_minimo_pct"] <= fila["peor_combinacion_maximo_pct"]
        assert abs(fila["peor_desvio_entre_globulos_pct"] - 100.0 * fila["desvio_entre_globulos"]) < 1e-9
    assert filas[0]["peor_promedio_pct"] > 0 and filas[1]["peor_promedio_pct"] < 0
    assert abs(filas[0]["peor_promedio_pct"] - 100.0 * (filas[0]["coeficiente_construido_sobre_mesa"] - 1.0)) < 1e-9
    assert abs(filas[1]["peor_promedio_pct"] - 100.0 * (1.0 - filas[1]["coeficiente_construido_sobre_mesa"])) < 1e-9
    assert "es PEOR que la mesa en" in texto and "rango entre glóbulos" in texto
    columnas_nuevas = {"peor_promedio_pct", "peor_minimo_pct", "peor_maximo_pct", "peor_desvio_entre_globulos_pct"}
    assert columnas_nuevas <= set(COLUMNAS_TABLA_INFORME) and set(COLUMNAS_TABLA_INFORME) == set(filas[0])


def prueba_porcentaje_peor():
    # a mano: cociente de resolución 1.55 -> 55 % más ancho; cociente de contraste 0.74 -> 26 % menos contraste
    assert abs(porcentaje_peor(RESOLUCION, 1.55) - 55.0) < 1e-9
    assert abs(porcentaje_peor(CONTRASTE, 0.74) - 26.0) < 1e-9
    assert porcentaje_peor(RESOLUCION, 1.0) == 0.0 and porcentaje_peor(CONTRASTE, 1.0) == 0.0
    assert porcentaje_peor(RESOLUCION, 0.9) < 0 and porcentaje_peor(CONTRASTE, 1.2) < 0      # el construido es mejor
    # en resolución el mínimo del porcentaje sale del cociente mínimo; en contraste, del cociente máximo (con su glóbulo)
    assert extremos_porcentaje_peor(RESOLUCION, 1.42, 4, 1.73, 11) == (porcentaje_peor(RESOLUCION, 1.42), 4, porcentaje_peor(RESOLUCION, 1.73), 11)
    pct_min, glob_min, pct_max, glob_max = extremos_porcentaje_peor(CONTRASTE, 0.685, 16, 0.797, 2)
    assert abs(pct_min - 20.3) < 1e-9 and glob_min == 2 and abs(pct_max - 31.5) < 1e-9 and glob_max == 16
    try:
        porcentaje_peor("otra", 1.0)
    except ValueError:
        pass
    else:
        raise AssertionError("una magnitud desconocida debe levantar ValueError")


def prueba_resumen_por_foto():
    imagen_a, imagen_b = globulo_sintetico(sigma=3.0), globulo_sintetico(sigma=6.0)
    mediciones = {"gris": {"f1": medir_foto(imagen_a, {1: _circulo(1)}, "gris", um_por_px=0.05), "f2": medir_foto(imagen_b, {1: _circulo(1)}, "gris", um_por_px=0.05)}}
    filas = filas_resumen_por_foto(mediciones, {"f1": "construido", "f2": "mesa"})
    print("  " + "; ".join(f"{f['foto']} {f['magnitud']} {f['media_entre_globulos']:.4f}" for f in filas))
    assert len(filas) == 2 * len(MAGNITUDES)
    resolucion = {f["foto"]: f["media_entre_globulos"] for f in filas if f["magnitud"] == RESOLUCION}
    assert resolucion["f2"] > 1.7 * resolucion["f1"]                        # sigma doble -> resolución casi doble
    assert all(f["n_globulos"] == 1 and f["min_rayos_validos"] >= 8 for f in filas)


def prueba_figuras():
    imagen_gris = globulo_sintetico(sigma=4.0, vecinos=[(160.0, 262.0, 50.0)])
    imagen = np.dstack([imagen_gris, imagen_gris * 0.9, imagen_gris * 0.8]).astype(np.uint8)
    medicion = medir_un_globulo(canal_de_trabajo(imagen, "gris"), _circulo(1), 1, um_por_px=0.05)
    assert medicion.valida and 0 < medicion.n_validos < medicion.n_rayos
    with tempfile.TemporaryDirectory() as carpeta:
        ruta_campo, ruta_rayos = Path(carpeta) / "campo.png", Path(carpeta) / "rayos.png"
        c = medicion.resultado.circulo
        graficar_campo(imagen, [(1, c.centro_fila_px, c.centro_col_px, c.radio_px)], 0.05, ruta_campo, titulo="prueba",
                       caja_a_tapar_px=(230, 10, 310, 120), circulos_sin_medir=[(2, 60.0, 60.0, 25.0)])
        graficar_rayos(imagen, medicion, "gris", ruta_rayos)
        tamanos = (ruta_campo.stat().st_size, ruta_rayos.stat().st_size)
    print(f"  PNG de campo {tamanos[0]} bytes, PNG de rayos {tamanos[1]} bytes")
    assert min(tamanos) > 5000


PRUEBAS = [prueba_factor_resolucion, prueba_contraste_y_dispersion_de_rayos, prueba_sin_globulo_no_inventa_valores, prueba_cocientes_a_mano,
           prueba_resumen_global, prueba_falta_una_foto, prueba_escalas_distintas, prueba_error_de_escala, prueba_numeracion_en_comun,
           prueba_circulos_raros, prueba_coeficiente_por_combinacion, prueba_tabla_del_informe, prueba_porcentaje_peor, prueba_resumen_por_foto, prueba_figuras]


if __name__ == "__main__":
    fallaron = []
    for prueba in PRUEBAS:
        print(prueba.__name__)
        try:
            prueba()
            print("  OK")
        except Exception as error:      # se sigue con las demás para ver todas las fallas juntas
            print(f"  FALLÓ: {type(error).__name__}: {error}")
            fallaron.append(prueba.__name__)
    print()
    print("TODO OK" if not fallaron else f"FALLARON: {fallaron}")


# %%
