# %%

"""
Pruebas de contraste_alternativo.py con imágenes sintéticas (sin hardware, sin fotos).

Correr:  python test_contraste_alternativo.py     (desde esta carpeta, o con pixi run python ...)
"""

import numpy as np
from scipy.ndimage import gaussian_filter

from contraste_alternativo import ConfigContraste, medir_contraste_alternativo, medir_contraste_sectores
from perfiles_de_borde import ConfigPerfiles, medir_rayos


RADIO = 60.0
CENTRO = (200.0, 220.0)
FORMA = (400, 440)


def imagen_con_globulo(fondo=200.0, relativo_interior=0.5, desvio_borde_px=0.0, gradiente=0.0, ruido=0.0, vecino=None, semilla=0):
    """Fondo `fondo` (con un gradiente multiplicativo horizontal de ±`gradiente`), un disco de nivel
    relativo_interior * fondo y, si se pide, un vecino idéntico en `vecino` = (fila, col)."""
    filas, cols = np.mgrid[0:FORMA[0], 0:FORMA[1]]
    disco = np.hypot(filas - CENTRO[0], cols - CENTRO[1]) <= RADIO
    if vecino is not None:
        disco |= np.hypot(filas - vecino[0], cols - vecino[1]) <= RADIO
    relativo = np.where(disco, relativo_interior, 1.0)
    if desvio_borde_px > 0:
        relativo = gaussian_filter(relativo, desvio_borde_px)
    iluminacion = 1.0 + gradiente * (cols - FORMA[1] / 2.0) / (FORMA[1] / 2.0)
    imagen = fondo * iluminacion * relativo
    if ruido > 0:
        imagen = imagen + np.random.default_rng(semilla).normal(0.0, ruido, imagen.shape)
    return imagen


def rms_teorico(w, fraccion_glóbulo):
    """RMS de un ROI donde la fracción p vale (1 - w) y el resto 1: w sqrt(p (1 - p)) / (1 - p w)."""
    p = fraccion_glóbulo
    return w * np.sqrt(p * (1 - p)) / (1.0 - p * w)


def prueba_rms_coincide_con_la_formula():
    """Con un disco nítido y un ROI de 1.5 radios, p = 1 / 1.5^2 del ROI es glóbulo."""
    config = ConfigContraste()
    resultado = medir_contraste_alternativo(imagen_con_globulo(), CENTRO[0], CENTRO[1], RADIO, config=config)
    esperado = rms_teorico(0.5, 1.0 / config.factor_roi ** 2)
    assert abs(resultado.rms_plano - esperado) < 0.01 * esperado, (resultado.rms_plano, esperado)
    assert abs(resultado.rms_clasico - esperado) < 0.01 * esperado
    assert abs(resultado.michelson_pct - 1.0 / 3.0) < 0.01, resultado.michelson_pct   # (1 - 0.5) / (1 + 0.5)
    assert resultado.ruido_fondo < 1e-6
    assert abs(resultado.rms_neto - resultado.rms_plano) < 1e-6
    print(f"ok  RMS {resultado.rms_plano:.4f} (fórmula {esperado:.4f}), Michelson por percentiles {resultado.michelson_pct:.4f}")


def prueba_el_gradiente_no_mueve_rms_plano():
    """Un gradiente de iluminación fuerte (el fondo varía ±35 % dentro del ROI) cambia rms_clasico pero casi nada rms_plano."""
    sin = medir_contraste_alternativo(imagen_con_globulo(), CENTRO[0], CENTRO[1], RADIO)
    con = medir_contraste_alternativo(imagen_con_globulo(gradiente=0.85), CENTRO[0], CENTRO[1], RADIO)
    assert abs(con.rms_plano - sin.rms_plano) < 0.03 * sin.rms_plano, (con.rms_plano, sin.rms_plano)
    assert abs(con.rms_clasico - sin.rms_clasico) > 0.05 * sin.rms_clasico, "el gradiente debería notarse en el RMS clásico"
    print(f"ok  con gradiente: rms_plano {con.rms_plano:.4f} (sin {sin.rms_plano:.4f}); rms_clasico {con.rms_clasico:.4f} (sin {sin.rms_clasico:.4f})")


def prueba_un_vecino_enmascarado_no_cambia_el_resultado():
    """Un vecino pegado al glóbulo se enmascara si se lo informa (y cambia el resultado si no)."""
    vecino = (CENTRO[0], CENTRO[1] + 2.3 * RADIO)
    imagen = imagen_con_globulo(vecino=vecino)
    solo = medir_contraste_alternativo(imagen_con_globulo(), CENTRO[0], CENTRO[1], RADIO)
    enmascarado = medir_contraste_alternativo(imagen, CENTRO[0], CENTRO[1], RADIO, otros_circulos=[(vecino[0], vecino[1], RADIO)])
    ignorado = medir_contraste_alternativo(imagen, CENTRO[0], CENTRO[1], RADIO)
    assert abs(enmascarado.rms_plano - solo.rms_plano) < 0.02 * solo.rms_plano, (enmascarado.rms_plano, solo.rms_plano)
    assert abs(ignorado.rms_plano - solo.rms_plano) > 0.02 * solo.rms_plano, "sin enmascarar, el vecino debería entrar al ROI o al fondo"
    print(f"ok  con vecino: enmascarado {enmascarado.rms_plano:.4f}, sin enmascarar {ignorado.rms_plano:.4f}, solo {solo.rms_plano:.4f}")


def prueba_el_ruido_sube_el_piso_y_rms_neto_lo_descuenta():
    """Ruido gaussiano de 6 niveles sobre un fondo de 200: el piso es ~3 % y rms_neto vuelve a ~ el RMS sin ruido."""
    sin = medir_contraste_alternativo(imagen_con_globulo(), CENTRO[0], CENTRO[1], RADIO)
    con = medir_contraste_alternativo(imagen_con_globulo(ruido=6.0), CENTRO[0], CENTRO[1], RADIO)
    assert abs(con.ruido_fondo - 6.0 / 200.0) < 0.002, con.ruido_fondo
    assert con.rms_plano > sin.rms_plano
    assert abs(con.rms_neto - sin.rms_plano) < 0.03 * sin.rms_plano, (con.rms_neto, sin.rms_plano)
    assert con.michelson_crudo > sin.michelson_crudo + 0.05, "el Michelson con máximos y mínimos crudos debería inflarse con el ruido"
    print(f"ok  ruido 3 %: piso {con.ruido_fondo:.4f}, rms_plano {con.rms_plano:.4f}, rms_neto {con.rms_neto:.4f} (sin ruido {sin.rms_plano:.4f}); "
          f"Michelson crudo {con.michelson_crudo:.3f} contra {sin.michelson_crudo:.3f} sin ruido")


def prueba_el_desenfoque_baja_el_rms():
    """El mismo glóbulo desenfocado (sigma 15 px) tiene menos RMS que nítido."""
    nitido = medir_contraste_alternativo(imagen_con_globulo(), CENTRO[0], CENTRO[1], RADIO)
    borroso = medir_contraste_alternativo(imagen_con_globulo(desvio_borde_px=15.0), CENTRO[0], CENTRO[1], RADIO)
    assert borroso.rms_plano < nitido.rms_plano
    print(f"ok  desenfoque: rms_plano {borroso.rms_plano:.4f} contra {nitido.rms_plano:.4f} nítido")


def prueba_sin_fondo_suficiente_avisa():
    """Un glóbulo pegado al borde de la foto no se mide."""
    resultado = medir_contraste_alternativo(imagen_con_globulo(), 20.0, 20.0, RADIO)
    assert np.isnan(resultado.rms_plano) and resultado.advertencias, resultado
    print(f"ok  glóbulo en la esquina: {resultado.advertencias[0]}")


def _sectores_validos(imagen, config=ConfigPerfiles()):
    rayos = medir_rayos(imagen, CENTRO[0], CENTRO[1], RADIO, +1, config)       # exterior más claro que el interior: polaridad +1
    return [r.angulo_rad for r in rayos if r.valido], config.n_rayos


def prueba_sectores_ignoran_vecino_sin_marcar_y_coinciden_con_el_aislado():
    """Un vecino pegado que NO se informa: el disco entero se contamina; los sectores válidos dan casi lo mismo que el glóbulo aislado."""
    for desvio in (3.0, 12.0):
        aislado = imagen_con_globulo(desvio_borde_px=desvio, ruido=1.0)
        con_vecino = imagen_con_globulo(desvio_borde_px=desvio, ruido=1.0, vecino=(CENTRO[0], CENTRO[1] + 1.9 * RADIO))
        ang_a, n = _sectores_validos(aislado)
        ang_v, _ = _sectores_validos(con_vecino)
        de_aislado = medir_contraste_sectores(aislado, CENTRO[0], CENTRO[1], RADIO, ang_a, n)
        de_vecino = medir_contraste_sectores(con_vecino, CENTRO[0], CENTRO[1], RADIO, ang_v, n)
        disco_con_vecino = medir_contraste_alternativo(con_vecino, CENTRO[0], CENTRO[1], RADIO)
        assert len(ang_v) < len(ang_a), "los rayos hacia el vecino deberían descartarse"
        assert abs(de_vecino.rms - de_aislado.rms) < 0.03 * de_aislado.rms, (desvio, de_vecino.rms, de_aislado.rms)
        assert abs(de_vecino.michelson_pct - de_aislado.michelson_pct) < 0.03 * de_aislado.michelson_pct
        assert abs(disco_con_vecino.rms_clasico - de_aislado.rms) > 0.04 * de_aislado.rms, "el disco entero debería contaminarse con el vecino"
        print(f"ok  sigma {desvio:g} px: sectores {len(ang_v)}/{n} válidos; RMS sectores {de_vecino.rms:.4f} (aislado {de_aislado.rms:.4f}); "
              f"disco entero con vecino {disco_con_vecino.rms_clasico:.4f}")


def prueba_sectores_pocos_validos_avisa():
    resultado = medir_contraste_sectores(imagen_con_globulo(), CENTRO[0], CENTRO[1], RADIO, [0.0, 1.0], 72)
    assert np.isnan(resultado.rms) and resultado.advertencias
    print(f"ok  pocos sectores: {resultado.advertencias[0]}")


if __name__ == "__main__":
    pruebas = [prueba_rms_coincide_con_la_formula, prueba_el_gradiente_no_mueve_rms_plano, prueba_un_vecino_enmascarado_no_cambia_el_resultado,
               prueba_el_ruido_sube_el_piso_y_rms_neto_lo_descuenta, prueba_el_desenfoque_baja_el_rms, prueba_sin_fondo_suficiente_avisa,
               prueba_sectores_ignoran_vecino_sin_marcar_y_coinciden_con_el_aislado, prueba_sectores_pocos_validos_avisa]
    for prueba in pruebas:
        prueba()
    print(f"\n{len(pruebas)} pruebas OK")

# %%
