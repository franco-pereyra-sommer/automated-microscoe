# %%

"""
Pruebas de campo_comun.py y comparacion_sistemas.py con datos sintéticos (sin hardware, sin fotos).

Correr:  python test_campo_comun.py     (desde esta carpeta, o con pixi run python ...)
"""

import tempfile
from pathlib import Path

import numpy as np

from campo_comun import emparejar_globulos, leer_rectangulo_imagej, RectanguloImageJ
from comparacion_sistemas import comparar_pares, resumir_por_canal


# Forma de la foto B y del campo de B dentro de la foto A (como en el micro de mesa y el construido)
FORMA_B = (2592, 1944)
RECTANGULO_VERDADERO = RectanguloImageJ(10.0, 1532.0, 1208.0, 888.0)


def escenario(semilla=0, n=7, escala=2.15, rotacion_grados=2.1, ruido_px=6.0, error_rectangulo_rel=0.04):
    """Glóbulos de A dentro de un rectángulo, llevados a B con escala/rotación/traslación conocidas y marcados con ruido.

    Devuelve (centros_a, centros_b_en_orden_de_a, rectangulo_marcado). El rectángulo que ve el código está desplazado y
    estirado un poco respecto del verdadero, como uno dibujado a mano."""
    generador = np.random.default_rng(semilla)
    r = RECTANGULO_VERDADERO
    centros_a = np.c_[r.x0_px + generador.uniform(0.05, 0.95, n) * r.ancho_px, r.y0_px + generador.uniform(0.05, 0.95, n) * r.alto_px]
    a = escala * np.exp(1j * np.radians(rotacion_grados))
    centro_a = complex(*r.centro_px)
    z_b = (centros_a @ [1, 1j] - centro_a) * a + complex(FORMA_B[0] / 2.0, FORMA_B[1] / 2.0)
    centros_b = np.c_[z_b.real, z_b.imag] + generador.normal(0.0, ruido_px, (n, 2))
    desplazamiento = error_rectangulo_rel * np.array([r.ancho_px, r.alto_px]) * generador.uniform(-1, 1, 2)
    marcado = RectanguloImageJ(r.x0_px + desplazamiento[0], r.y0_px + desplazamiento[1],
                               r.ancho_px * (1 + error_rectangulo_rel), r.alto_px * (1 - error_rectangulo_rel))
    return centros_a, centros_b, marcado


def prueba_empareja_en_cualquier_orden():
    centros_a, centros_b, marcado = escenario()
    orden = np.array([2, 0, 1, 6, 4, 5, 3])          # B se marcó en otro orden
    emparejamiento = emparejar_globulos(centros_a, centros_b[orden], marcado, FORMA_B)
    esperado = sorted((i, int(np.where(orden == i)[0][0])) for i in range(7))
    print(f"  pares {sorted(emparejamiento.pares)}")
    print(f"  escala {emparejamiento.escala_b_por_a:.4f} ± {emparejamiento.error_escala_b_por_a:.4f} (verdadera 2.15); "
          f"rotación {emparejamiento.rotacion_grados:.2f} (verdadera 2.1); residuo máx {emparejamiento.residuos_b_px.max():.1f} px")
    assert sorted(emparejamiento.pares) == esperado
    assert abs(emparejamiento.escala_b_por_a - 2.15) / 2.15 < 0.01
    assert abs(emparejamiento.rotacion_grados - 2.1) < 0.5
    assert not emparejamiento.advertencias


def prueba_globulo_fuera_del_campo():
    # un glóbulo de A que no está en B (cae fuera del campo del construido) queda sin par
    centros_a, centros_b, marcado = escenario(semilla=1)
    centros_a = np.vstack([centros_a, [400.0, 3000.0]])
    emparejamiento = emparejar_globulos(centros_a, centros_b, marcado, FORMA_B)
    print(f"  sin par en A: {emparejamiento.sin_par_a}; pares {len(emparejamiento.pares)}")
    assert emparejamiento.sin_par_a == [7] and len(emparejamiento.pares) == 7


def prueba_foto_espejada_avisa():
    centros_a, centros_b, marcado = escenario(semilla=2)
    espejada = centros_b.copy()
    espejada[:, 0] = FORMA_B[0] - espejada[:, 0]
    try:
        emparejamiento = emparejar_globulos(centros_a, espejada, marcado, FORMA_B)
    except ValueError as error:
        print(f"  espejada -> ValueError: {str(error)[:60]}...")
        return
    print(f"  espejada -> advertencias: {emparejamiento.advertencias}; residuo máx {emparejamiento.residuos_b_px.max():.0f}")
    assert emparejamiento.advertencias or len(emparejamiento.pares) < 7


def prueba_error_de_escala_calibrado():
    # el error por jackknife tiene que ser del orden del desvío real de la escala con distintos ruidos de marcado
    escalas, errores = [], []
    for semilla in range(30):
        centros_a, centros_b, marcado = escenario(semilla=semilla, ruido_px=8.0)
        emparejamiento = emparejar_globulos(centros_a, centros_b, marcado, FORMA_B)
        escalas.append(emparejamiento.escala_b_por_a)
        errores.append(emparejamiento.error_escala_b_por_a)
    desvio_real, error_informado = float(np.std(escalas, ddof=1)), float(np.mean(errores))
    print(f"  desvío real de la escala {desvio_real:.4f}; error por jackknife (promedio) {error_informado:.4f}; "
          f"cociente {desvio_real / error_informado:.2f}")
    assert 0.5 < desvio_real / error_informado < 2.0


def prueba_lector_del_rectangulo():
    texto = (" ,Area,Mean,Min,Max,X,Y,Feret,FeretX,FeretY,FeretAngle,MinFeret\n"
             "1,116.396,100.179,34,178,6.396,20.583,15.617,10,1532,143.680,9.250\n")
    with tempfile.TemporaryDirectory() as carpeta:
        ruta = Path(carpeta) / "rectangulo.csv"
        ruta.write_text(texto, encoding="utf-8")
        rectangulo = leer_rectangulo_imagej(ruta, px_por_unidad=96.0)
        print(f"  {rectangulo}")
        assert abs(rectangulo.x0_px - 10.0) < 0.1 and abs(rectangulo.y0_px - 1532.0) < 0.1
        assert abs(rectangulo.ancho_px - 1208.0) < 0.1 and abs(rectangulo.alto_px - 888.0) < 0.1
        ruta.write_text(texto.replace("15.617", "30.0"), encoding="utf-8")
        try:
            leer_rectangulo_imagej(ruta, px_por_unidad=96.0)
        except ValueError:
            print("  CSV que no es de un rectángulo -> ValueError")
        else:
            raise AssertionError("un CSV con la diagonal que no cierra debería levantar ValueError")


def _fila(globulo, canal, sigma_px, um_por_px, weber, error_sigma_px=0.2):
    return {"globulo": globulo, "canal": canal, "sigma_px": sigma_px, "sigma_error_mediana_px": error_sigma_px,
            "sigma_um": sigma_px * um_por_px, "mtf50_ciclos_um": 0.1874 / (sigma_px * um_por_px),
            "weber_borde": weber, "michelson": weber / 2.0}


def prueba_comparacion_por_pares():
    # el comparado ve el borde 1.4 veces más ancho (en um) y con 0.7 del contraste, en cada glóbulo
    um_ref, um_comp = 0.092, 0.043
    filas_ref = [_fila(i, "gris", 5.0 + 0.3 * i, um_ref, 0.6) for i in (1, 2, 3, 4)]
    filas_comp = [_fila(j, "gris", (5.0 + 0.3 * i) * um_ref * 1.4 / um_comp, um_comp, 0.42) for i, j in ((1, 3), (2, 2), (3, 1), (4, 4))]
    pares = comparar_pares(filas_ref, filas_comp, [(1, 3), (2, 2), (3, 1), (4, 4)], ("gris",), 0.002, 0.004)
    resumen = resumir_por_canal(pares, ("gris",), 0.002, 0.004)[0]
    print(f"  cociente de sigma {resumen['razon_sigma_media']:.3f} ± {resumen['error_razon_sigma_total']:.3f}; "
          f"Weber {resumen['razon_weber_media']:.2f}; MTF50 {resumen['razon_mtf50_media']:.3f}")
    assert len(pares) == 4 and resumen["n_pares"] == 4
    assert abs(resumen["razon_sigma_media"] - 1.4) < 1e-9 and abs(resumen["razon_weber_media"] - 0.7) < 1e-9
    assert abs(resumen["razon_mtf50_media"] - 1 / 1.4) < 1e-9
    # sin dispersión entre glóbulos, el error total sale de las dos escalas
    assert abs(resumen["error_razon_sigma_total"] / 1.4 - np.hypot(0.002, 0.004)) < 1e-9


def prueba_comparacion_sin_escala_se_saltea():
    filas_ref = [_fila(1, "gris", 5.0, 0.092, 0.6)]
    filas_comp = [{**_fila(1, "gris", 12.0, 0.043, 0.4), "sigma_um": None}]
    pares = comparar_pares(filas_ref, filas_comp, [(1, 1)], ("gris",))
    print(f"  sin escala -> {len(pares)} pares")
    assert pares == []


PRUEBAS = [prueba_empareja_en_cualquier_orden, prueba_globulo_fuera_del_campo, prueba_foto_espejada_avisa,
           prueba_error_de_escala_calibrado, prueba_lector_del_rectangulo, prueba_comparacion_por_pares,
           prueba_comparacion_sin_escala_se_saltea]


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
