# %%

"""
Figura de diagnóstico de la escala medida con una grilla (ver escala_grilla.py).

Cuatro paneles: (1) la foto con los centros de marca detectados; (2) el perfil de la franja de referencia con
las marcas; (3) cuánto se aparta la posición de cada marca de una recta perfecta; (4) el paso entre marcas
vecinas a lo largo del campo, que muestra si el paso cambia de un borde al otro.
Sin cámara ni impresora ni módulos del proyecto (categoría "imagen pura" de REGLAS_CODIGO.txt).
"""

from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

LADO_MAXIMO_PANEL_PX = 1400


def _imagen_para_mostrar(imagen_bgr, traspuesta):
    """Imagen RGB reducida (y traspuesta si el módulo la trasladó) y el factor de reducción."""
    imagen = imagen_bgr if imagen_bgr.ndim == 3 else cv2.cvtColor(imagen_bgr, cv2.COLOR_GRAY2BGR)
    if traspuesta:
        imagen = np.ascontiguousarray(imagen.transpose(1, 0, 2))
    factor = min(1.0, LADO_MAXIMO_PANEL_PX / max(imagen.shape[:2]))
    reducida = cv2.resize(imagen, None, fx=factor, fy=factor, interpolation=cv2.INTER_AREA) if factor < 1.0 else imagen
    return cv2.cvtColor(reducida, cv2.COLOR_BGR2RGB), factor


def graficar_escala(imagen_bgr, resultado, ruta_salida=None, titulo="", mostrar=False):
    """Guarda (y/o muestra) la figura de diagnóstico de un ResultadoEscala. Devuelve la figura de matplotlib."""
    figura, ejes = plt.subplots(2, 2, figsize=(15, 9.5))
    eje_imagen, eje_perfil, eje_residuos, eje_paso = ejes.ravel()

    # --- 1. foto con los centros detectados ---
    imagen, factor = _imagen_para_mostrar(imagen_bgr, resultado.imagen_traspuesta)
    eje_imagen.imshow(imagen)
    for y_px, centros in zip(resultado.franjas_y_px, resultado.centros_por_franja):
        eje_imagen.plot(np.asarray(centros) * factor, np.full(len(centros), y_px * factor), ".", ms=2.5, color="#ff7f0e")
    eje_imagen.set_title("Centros de marca detectados (puntos naranja, una fila por franja)")
    eje_imagen.set_xticks([])
    eje_imagen.set_yticks([])

    # --- 2. perfil de la franja de referencia ---
    perfil = resultado.perfil_referencia
    eje_perfil.plot(perfil, lw=1, color="0.25")
    for centro in resultado.centros_referencia_px:
        eje_perfil.axvline(centro, color="#ff7f0e", lw=0.8, alpha=0.8)
    eje_perfil.set_xlabel("posición a lo ancho [px]")
    eje_perfil.set_ylabel("nivel de gris (promedio de la franja)")
    eje_perfil.set_title(f"Franja de referencia (número {resultado.franja_referencia}): {len(resultado.centros_referencia_px)} marcas")

    # --- 3. residuos de la posición contra una recta ---
    k, residuos, usada = resultado.indices_k, resultado.residuos_px, resultado.usada
    eje_residuos.axhline(0.0, color="0.5", lw=0.8)
    eje_residuos.plot(k[usada], residuos[usada], "o", color="#1f77b4", label="usadas")
    if (~usada).any():
        eje_residuos.plot(k[~usada], residuos[~usada], "x", color="#d62728", label="descartadas")
    rms = float(np.sqrt(np.mean(residuos[usada] ** 2)))
    eje_residuos.set_xlabel("número de marca k")
    eje_residuos.set_ylabel("posición - recta [px]")
    eje_residuos.set_title(f"Apartamiento de la recta (rms {rms:.2f} px); una curva suave indica distorsión")
    eje_residuos.legend(frameon=False)

    # --- 4. paso entre marcas vecinas contra la posición ---
    x, k_ordenado = resultado.posiciones_px[usada], resultado.indices_k[usada]
    vecinas = np.flatnonzero(np.diff(k_ordenado) == 1)
    if len(vecinas):
        paso_local = (x[vecinas + 1] - x[vecinas]) * (resultado.paso_px / _paso_horizontal(resultado))
        posicion_local = 0.5 * (x[vecinas + 1] + x[vecinas])
        eje_paso.plot(posicion_local, paso_local, "o", color="#2ca02c")
    eje_paso.axhline(resultado.paso_px, color="0.3", lw=1, label=f"paso ajustado {resultado.paso_px:.2f} px")
    if np.isfinite(resultado.paso_local_min_px):
        eje_paso.axhspan(resultado.paso_local_min_px, resultado.paso_local_max_px, color="#9467bd", alpha=0.12,
                         label=f"rango del ajuste polinómico {resultado.paso_local_min_px:.2f}-{resultado.paso_local_max_px:.2f}")
    eje_paso.set_xlabel("posición a lo ancho [px]")
    eje_paso.set_ylabel("paso entre marcas vecinas [px]")
    eje_paso.set_title(f"Paso local a lo largo del campo (variación típica {100 * resultado.no_linealidad_rel:.2f} %)")
    eje_paso.legend(frameon=False, fontsize=8)

    resumen = (f"escala = {resultado.um_por_px:.5f} ± {resultado.error_um_por_px:.5f} um/px  ({100 * resultado.error_rel:.2f} %)   "
               f"[{resultado.px_por_um:.3f} px/um]   {resultado.n_marcas} marcas, inclinación {resultado.inclinacion_grados:.2f} grados")
    figura.suptitle((titulo + "\n" if titulo else "") + resumen, fontsize=11)
    figura.tight_layout(rect=(0, 0, 1, 0.94))
    if ruta_salida is not None:
        Path(ruta_salida).parent.mkdir(parents=True, exist_ok=True)
        figura.savefig(ruta_salida, dpi=110)
    if mostrar:
        plt.show()
    else:
        plt.close(figura)
    return figura


def _paso_horizontal(resultado):
    """Paso medido a lo largo de la fila (antes de pasar al perpendicular): es el paso ajustado a las posiciones."""
    k, x, usada = resultado.indices_k, resultado.posiciones_px, resultado.usada
    return float(np.polyfit(k[usada], x[usada], 1)[0])


# %%
