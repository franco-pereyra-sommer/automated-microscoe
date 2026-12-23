# %%

"""
Figuras de la caracterización (ver correr_caracteristicas.py). Mismo estilo que las de la comparación (graficos_multifoto.py):
mismos colores (celeste y naranja para los datos, gris para los puntos, negro para lo ajustado), mismas marcas en los ejes,
leyenda debajo del gráfico y barra de escala de 10 um sobre las fotos.

  graficar_mapa_de_resolucion(): la foto de la grilla con sus líneas pintadas con la resolución lateral de cada una.
  graficar_rois_sobre_foto(): la foto de la grilla con las ROIs del barrido en z marcadas y nombradas "[fila,columna]".
  graficar_contraste_vs_z_de_roi(): C(z) de una ROI con la parábola ajustada, el piso (mediana de las fotos lejos del vértice) y el
    ancho a la mitad entre el piso y el vértice marcados.
  graficar_contrastes_englobador(): C(z) de todas las ROIs juntas, con el piso de cada una en rayas (izquierda), y normalizadas entre el
    piso (0) y el vértice (1) de su parábola (derecha).
  graficar_repetibilidad(): las dos fotos con el objeto de referencia y el campo visual de cada una sobre la muestra.

Los estilos van en ESTILO_FIGURAS (de graficos_multifoto), aplicado solo adentro de estas funciones (con plt.rc_context): no cambian
la configuración global de matplotlib. Sin cámara ni impresora ni módulos del proyecto (categoría "imagen pura" de REGLAS_CODIGO.txt).
"""

import textwrap
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import patheffects
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Rectangle
from matplotlib.ticker import FuncFormatter

from graficos_multifoto import (
    COLOR_CIRCULO,
    COLOR_RAYO_DESCARTADO,
    COLOR_RAYO_USADO,
    ESTILO_FIGURAS,
    dibujar_barra_de_escala,
)
from resolucion_axial_roi import UM_POR_MM


PX_POR_PULGADA_FOTO = 360         # píxeles de la foto por pulgada de figura (define el tamaño en papel)
DPI_FOTO = 250                    # resolución del PNG guardado
ANCHO_RELATIVO_BARRA_DE_COLOR = 0.035
MAPA_DE_COLOR_RESOLUCION = "viridis"
PERCENTILES_COLOR = (2, 98)       # el rango de colores va entre estos percentiles de los valores (los extremos aislados no lo estiran)
DPI_GRAFICO = 200                 # resolución de los PNG de gráficos (no de fotos)
COLOR_DATOS = "0.55"              # puntos medidos
COLOR_REFERENCIA = "0.8"          # líneas finas de referencia
COLOR_PISO = "0.25"               # el piso de C(z): su línea y el borde de las fotos con que se midió
FRACCION_TEXTO_ROI = 0.2          # el nombre de cada ROI mide como mucho esta fracción del alto de la ROI
TEXTO_ROI_MAX_PT = 12
TEXTO_ROI_MIN_PT = 3
PUNTOS_DE_LA_PARABOLA = 300
MARGEN_EJES = 0.04
ANCHO_TEXTO_SIN_AJUSTE = 42
ANCHO_TEXTO_LEYENDA = 34                # el texto del ancho en la leyenda se parte en renglones de este largo (si no, la leyenda ensancha la figura y aprieta los ejes)
HOLGURA_SUPERIOR = 1.08                # el eje y de C(z) llega a esta fracción más que el máximo dibujado
HOLGURA_SUPERIOR_CON_TEXTO = 1.3       # lo mismo cuando arriba va el texto de "sin ajuste válido"
MAPA_DE_COLOR_Z_VERTICE = "viridis"


def _con_borde(color_borde="black", ancho=2.0):
    return [patheffects.withStroke(linewidth=ancho, foreground=color_borde)]


def _guardar(figura, ruta_salida, dpi):
    if ruta_salida is not None:
        Path(ruta_salida).parent.mkdir(parents=True, exist_ok=True)
        figura.savefig(ruta_salida, dpi=dpi, bbox_inches="tight")


def graficar_mapa_de_resolucion(imagen_bgr, mapa_um, um_por_px, resumen, ruta_salida=None, mapa_de_color=MAPA_DE_COLOR_RESOLUCION,
                                percentiles=PERCENTILES_COLOR, px_por_pulgada=PX_POR_PULGADA_FOTO, dpi=DPI_FOTO, cerrar=True):
    """Foto de la grilla con las líneas pintadas con la resolución lateral (um) de cada una. Guarda un PNG y devuelve la figura.

    mapa_um: imagen (alto, ancho) con la resolución sobre las líneas y NaN en el resto (resolucion_lateral.mapa_de_resolucion_um).
    resumen: texto corto que va debajo de la barra de colores (media, desvío y cantidad de líneas medidas)."""
    alto, ancho = imagen_bgr.shape[:2]
    vmin, vmax = np.nanpercentile(mapa_um, percentiles)
    with plt.rc_context(ESTILO_FIGURAS):
        figura, (eje, eje_barra) = plt.subplots(1, 2, figsize=(ancho * (1 + ANCHO_RELATIVO_BARRA_DE_COLOR) / px_por_pulgada, alto / px_por_pulgada),
                                                gridspec_kw={"width_ratios": [1, ANCHO_RELATIVO_BARRA_DE_COLOR], "wspace": 0.03})
        eje.imshow(cv2.cvtColor(imagen_bgr, cv2.COLOR_BGR2RGB), interpolation="antialiased")
        pintura = eje.imshow(np.ma.masked_invalid(mapa_um), cmap=mapa_de_color, vmin=vmin, vmax=vmax, interpolation="nearest")
        eje.set_axis_off()
        dibujar_barra_de_escala(eje, ancho, alto, um_por_px)
        eje.set_xlim(-0.5, ancho - 0.5)
        eje.set_ylim(alto - 0.5, -0.5)
        barra = figura.colorbar(pintura, cax=eje_barra)
        barra.set_label("Resolución lateral √2·σ [µm]")
        eje_barra.text(0.5, -0.03, resumen, transform=eje_barra.transAxes, ha="center", va="top", fontsize=ESTILO_FIGURAS["legend.fontsize"])
        _guardar(figura, ruta_salida, dpi)
    if cerrar:
        plt.close(figura)
    return figura


def _formato_z_mm(eje_x, z_min_mm, z_max_mm):
    """Marcas de z en mm sin notación con corrimiento, con los decimales que hacen falta para distinguirlas."""
    decimales = 3 if (z_max_mm - z_min_mm) > 0.02 else 4
    eje_x.set_major_formatter(FuncFormatter(lambda valor, _: f"{valor:.{decimales}f}"))


def graficar_rois_sobre_foto(imagen_bgr, rois, validas, um_por_px, ruta_salida=None, px_por_pulgada=PX_POR_PULGADA_FOTO, dpi=DPI_FOTO, cerrar=True):
    """La foto con las ROIs usadas marcadas con líneas de puntos blancas semitransparentes y su nombre "[fila,columna]" arriba a la izquierda.

    rois: {nombre: (slice de filas, slice de columnas)} de todas las ROIs; validas: los nombres de las que se usan. Las que no tienen
    línea (no se usan) van con rayas naranjas. Guarda un PNG y devuelve la figura."""
    alto, ancho = imagen_bgr.shape[:2]
    segmentos_usados, segmentos_descartados = set(), set()
    for nombre, (filas, cols) in rois.items():
        x0, x1, y0, y1 = cols.start, cols.stop, filas.start, filas.stop
        destino = segmentos_usados if nombre in validas else segmentos_descartados
        destino.update([((x0, y0), (x1, y0)), ((x0, y1), (x1, y1)), ((x0, y0), (x0, y1)), ((x1, y0), (x1, y1))])       # los lados compartidos entran una sola vez
    with plt.rc_context(ESTILO_FIGURAS):
        figura = plt.figure(figsize=(ancho / px_por_pulgada, alto / px_por_pulgada))
        eje = figura.add_axes([0, 0, 1, 1])
        eje.imshow(cv2.cvtColor(imagen_bgr, cv2.COLOR_BGR2RGB), interpolation="antialiased")
        eje.set_axis_off()
        for (x0, y0), (x1, y1) in segmentos_descartados - segmentos_usados:
            eje.plot([x0, x1], [y0, y1], color=COLOR_RAYO_DESCARTADO, lw=1.6, linestyle=(0, (3, 3)), alpha=0.9, zorder=3,
                     path_effects=[patheffects.withStroke(linewidth=3.0, foreground=(0, 0, 0, 0.35)), patheffects.Normal()])
        for (x0, y0), (x1, y1) in segmentos_usados:
            eje.plot([x0, x1], [y0, y1], color="white", lw=2.0, linestyle=(0, (1, 3)), alpha=0.9, zorder=4,
                     path_effects=[patheffects.withStroke(linewidth=3.8, foreground=(0, 0, 0, 0.35)), patheffects.Normal()])
        for nombre, (filas, cols) in rois.items():
            alto_roi_pulgadas = (filas.stop - filas.start) / px_por_pulgada
            tamano_pt = float(np.clip(FRACCION_TEXTO_ROI * alto_roi_pulgadas * 72.0, TEXTO_ROI_MIN_PT, TEXTO_ROI_MAX_PT))
            eje.text(cols.start + 0.12 * tamano_pt * px_por_pulgada / 72.0, filas.start + 0.12 * tamano_pt * px_por_pulgada / 72.0, nombre, ha="left", va="top",
                     fontsize=tamano_pt, fontweight="bold", color="white" if nombre in validas else COLOR_RAYO_DESCARTADO,
                     path_effects=_con_borde(), zorder=6)
        dibujar_barra_de_escala(eje, ancho, alto, um_por_px)
        if len(validas) < len(rois):
            eje.text(0.012, 0.012, "naranja: ROI sin líneas (no se usa)", transform=eje.transAxes, ha="left", va="bottom", fontsize=9,
                     color=COLOR_RAYO_DESCARTADO, fontweight="bold", path_effects=_con_borde(), zorder=6)
        eje.set_xlim(-0.5, ancho - 0.5)
        eje.set_ylim(alto - 0.5, -0.5)
        if ruta_salida is not None:
            Path(ruta_salida).parent.mkdir(parents=True, exist_ok=True)
            figura.savefig(ruta_salida, dpi=dpi)
    if cerrar:
        plt.close(figura)
    return figura


def graficar_contraste_vs_z_de_roi(resultado, nombre, ruta_salida=None, dpi=DPI_GRAFICO, cerrar=True):
    """C(z) de una ROI con la parábola ajustada, el piso y el ancho a la mitad entre el piso y el vértice marcados. Guarda un PNG y devuelve la figura.

    resultado: ResultadoAxial (resolucion_axial_roi); nombre: el de la ROI, como "[2,3]". El piso es la línea gris de rayas largas y las
    fotos con que se midió van con borde negro. Si no hay ajuste válido se dibujan solo los datos (y el piso, si se pudo medir) y el motivo.
    La parábola es continua en los puntos con que se ajustó y de rayas donde está extrapolada."""
    z_mm, contraste, ajuste = resultado.z_mm, resultado.contraste[nombre], resultado.ajustes[nombre]
    con_piso = len(ajuste.indices_piso) > 0 and not np.isnan(ajuste.piso)
    with plt.rc_context(ESTILO_FIGURAS):
        figura, eje = plt.subplots(figsize=(7.2, 4.8))
        marcas = [Line2D([0], [0], marker="o", color="none", markerfacecolor=COLOR_DATOS, markeredgecolor=COLOR_DATOS, markersize=6)]
        textos = ["contraste medido"]
        x_min, x_max = float(z_mm.min()), float(z_mm.max())
        eje.plot(z_mm, contraste, "o", color=COLOR_DATOS, ms=6, zorder=3)
        if con_piso:
            lejos = list(ajuste.indices_piso)
            eje.axhline(ajuste.piso, color=COLOR_PISO, lw=1.3, linestyle=(0, (5, 3)), zorder=1)
            eje.plot(z_mm[lejos], contraste[lejos], "o", color=COLOR_DATOS, ms=6, markeredgecolor=COLOR_PISO, markeredgewidth=1.4, zorder=4)
        if ajuste.valido:
            usados = slice(ajuste.primero, ajuste.ultimo + 1)
            eje.plot(z_mm[usados], contraste[usados], "o", color=COLOR_RAYO_USADO, ms=6, markeredgecolor=COLOR_DATOS, markeredgewidth=0.6, zorder=4)
            marcas.append(Line2D([0], [0], marker="o", color="none", markerfacecolor=COLOR_RAYO_USADO, markeredgecolor=COLOR_DATOS, markersize=6))
            textos.append("usado en el ajuste")
            x_min, x_max = min(x_min, ajuste.z_izquierda_mm), max(x_max, ajuste.z_derecha_mm)
            relleno = 0.04 * (x_max - x_min)
            x_min, x_max = x_min - relleno, x_max + relleno
            z_curva = np.linspace(x_min, x_max, PUNTOS_DE_LA_PARABOLA)
            dentro = (z_curva >= z_mm[ajuste.primero] - 1e-12) & (z_curva <= z_mm[ajuste.ultimo] + 1e-12)
            eje.plot(z_curva, ajuste.evaluar(z_curva), color="black", lw=1.5, linestyle=(0, (2, 2)), zorder=2)
            eje.plot(z_curva[dentro], ajuste.evaluar(z_curva[dentro]), color="black", lw=1.8, zorder=2)
            marcas.append(Line2D([0], [0], color="black", lw=1.8))
            textos.append("parábola ajustada")
        else:
            eje.text(0.02, 0.97, textwrap.fill(f"sin ajuste válido: {ajuste.motivo}", ANCHO_TEXTO_SIN_AJUSTE), transform=eje.transAxes, ha="left", va="top",
                     color=COLOR_RAYO_DESCARTADO)
            relleno = 0.04 * (x_max - x_min)
            x_min, x_max = x_min - relleno, x_max + relleno
        if con_piso:
            marcas.append(Line2D([0], [0], marker="o", color="none", markerfacecolor=COLOR_DATOS, markeredgecolor=COLOR_PISO, markeredgewidth=1.4, markersize=6))
            textos.append("usado para el piso")
            marcas.append(Line2D([0], [0], color=COLOR_PISO, lw=1.3, linestyle=(0, (5, 3))))
            textos.append(f"piso: {ajuste.piso:.3f} (mediana de {ajuste.n_puntos_piso} fotos)")
        if ajuste.valido:
            nivel = float(ajuste.evaluar(ajuste.z_izquierda_mm))                    # piso + NIVEL_DEL_ANCHO * (y_v - piso)
            eje.axhline(ajuste.y_vertice, color=COLOR_REFERENCIA, lw=0.6, zorder=1)
            for z_borde in (ajuste.z_izquierda_mm, ajuste.z_derecha_mm):
                eje.plot([z_borde, z_borde], [0, nivel], color=COLOR_RAYO_DESCARTADO, lw=0.9, linestyle=(0, (1, 2)), zorder=1)
            eje.annotate("", xy=(ajuste.z_izquierda_mm, nivel), xytext=(ajuste.z_derecha_mm, nivel),
                         arrowprops=dict(arrowstyle="<->", color=COLOR_RAYO_DESCARTADO, lw=2.0, shrinkA=0, shrinkB=0), zorder=5)
            marcas.append(Line2D([0], [0], color=COLOR_RAYO_DESCARTADO, lw=2.0))
            textos.append(textwrap.fill(f"ancho a la mitad entre el piso y el vértice: {ajuste.ancho_um:.1f} µm" + ("" if ajuste.dentro_del_barrido else " (extrapolado)"), ANCHO_TEXTO_LEYENDA))
        eje.set_xlim(x_min, x_max)
        eje.set_ylim(0, (HOLGURA_SUPERIOR if ajuste.valido else HOLGURA_SUPERIOR_CON_TEXTO) * max(float(contraste.max()), ajuste.y_vertice if ajuste.valido else 0.0))
        _formato_z_mm(eje.xaxis, x_min, x_max)
        eje.set_xlabel("z [mm]")
        eje.set_ylabel("Contraste de Michelson")
        eje.legend(marcas, textos, loc="upper left", bbox_to_anchor=(0.0, -0.14), ncol=2, frameon=False, fontsize=ESTILO_FIGURAS["legend.fontsize"], handlelength=1.6)
        figura.tight_layout()
        _guardar(figura, ruta_salida, dpi)
    if cerrar:
        plt.close(figura)
    return figura


def graficar_contrastes_englobador(resultado, ruta_salida=None, mapa_de_color=MAPA_DE_COLOR_Z_VERTICE, dpi=DPI_GRAFICO, cerrar=True):
    """C(z) de todas las ROIs con línea juntas: a la izquierda tal cual (con el piso de cada ROI en rayas), a la derecha normalizadas entre el piso y el vértice de su parábola. Devuelve la figura.

    El color es la z del vértice de cada ROI (las que no tienen ajuste válido van en gris y solo a la izquierda). A la derecha el piso vale 0 y el
    vértice 1; la curva negra es la parábola con la curvatura media de las ROIs válidas y su ancho a 0.5 es el que se mide. Si ninguna ROI tiene
    ajuste válido se dibuja solo el panel de la izquierda."""
    z_mm = resultado.z_mm
    validas = [n for n in resultado.validas if resultado.ajustes[n].valido]
    sin_ajuste = [n for n in resultado.validas if not resultado.ajustes[n].valido]
    z_vertices = np.array([resultado.ajustes[n].z_vertice_mm for n in validas])
    minimo, maximo = (float(z_vertices.min()), float(z_vertices.max())) if validas else (float(z_mm.min()), float(z_mm.max()))
    norma = Normalize(minimo, maximo if maximo > minimo else minimo + 1e-4)
    colores = plt.get_cmap(mapa_de_color)
    with plt.rc_context(ESTILO_FIGURAS):
        if validas:
            figura, (eje_c, eje_n) = plt.subplots(1, 2, figsize=(13.5, 4.9), constrained_layout=True)
        else:
            figura, eje_c = plt.subplots(figsize=(7.2, 4.9), constrained_layout=True)
        for nombre in sin_ajuste:
            eje_c.plot(z_mm, resultado.contraste[nombre], color="0.7", lw=0.8, marker="o", ms=2.5, zorder=1)
        for nombre in validas:
            ajuste = resultado.ajustes[nombre]
            color = colores(norma(ajuste.z_vertice_mm))
            eje_c.plot(z_mm, resultado.contraste[nombre], color=color, lw=1.1, marker="o", ms=2.5, zorder=2)
            eje_c.axhline(ajuste.piso, color=color, lw=0.8, linestyle=(0, (5, 3)), alpha=0.7, zorder=1)
            eje_n.plot((z_mm - ajuste.z_vertice_mm) * UM_POR_MM, (resultado.contraste[nombre] - ajuste.piso) / (ajuste.y_vertice - ajuste.piso), color=color, lw=1.1, marker="o", ms=2.5, zorder=2)
        eje_c.set_xlabel("z [mm]")
        eje_c.set_ylabel("Contraste de Michelson")
        _formato_z_mm(eje_c.xaxis, float(z_mm.min()), float(z_mm.max()))
        eje_c.set_ylim(bottom=0)
        marcas_c, textos_c = [], []
        if validas:
            marcas_c.append(Line2D([0], [0], color="0.4", lw=0.8, linestyle=(0, (5, 3))))
            textos_c.append("piso de cada ROI")
        if sin_ajuste:
            marcas_c.append(Line2D([0], [0], color="0.7", lw=1.6))
            textos_c.append(f"sin ajuste válido ({len(sin_ajuste)})")
        if marcas_c:
            eje_c.legend(marcas_c, textos_c, loc="upper left", bbox_to_anchor=(0.0, -0.14), ncol=2, frameon=False, fontsize=ESTILO_FIGURAS["legend.fontsize"], handlelength=1.6)
        if validas:
            curvatura_relativa = float(np.mean([resultado.ajustes[n].curvatura_por_um2 / (resultado.ajustes[n].y_vertice - resultado.ajustes[n].piso) for n in validas]))
            x_um = np.linspace(float((z_mm.min() - z_vertices.max()) * UM_POR_MM), float((z_mm.max() - z_vertices.min()) * UM_POR_MM), PUNTOS_DE_LA_PARABOLA)
            eje_n.plot(x_um, 1.0 - curvatura_relativa * x_um ** 2, color="black", lw=1.8, zorder=3)
            for nivel in (0.0, 0.5, 1.0):
                eje_n.axhline(nivel, color=COLOR_REFERENCIA, lw=0.6, zorder=1)
            eje_n.axvline(0.0, color=COLOR_REFERENCIA, lw=0.6, zorder=1)
            normalizadas = np.concatenate([(resultado.contraste[n] - resultado.ajustes[n].piso) / (resultado.ajustes[n].y_vertice - resultado.ajustes[n].piso) for n in validas])
            ancho_x = float(x_um[-1] - x_um[0])
            inferior, superior = min(0.0, float(normalizadas.min())), max(1.0, float(normalizadas.max()))
            eje_n.set_ylim(inferior - MARGEN_EJES * (superior - inferior), superior + MARGEN_EJES * (superior - inferior))
            eje_n.set_xlim(float(x_um[0]) - MARGEN_EJES * ancho_x, float(x_um[-1]) + MARGEN_EJES * ancho_x)
            eje_n.set_xlabel("z − z del vértice [µm]")
            eje_n.set_ylabel("(C − piso) / (y del vértice − piso)")
            eje_n.legend([Line2D([0], [0], color=COLOR_DATOS, lw=1.6), Line2D([0], [0], color="black", lw=1.8)], ["de cada ROI", "parábola con la curvatura media"],
                         loc="upper left", bbox_to_anchor=(0.0, -0.14), ncol=2, frameon=False, fontsize=ESTILO_FIGURAS["legend.fontsize"], handlelength=1.6)
            barra = figura.colorbar(ScalarMappable(norm=norma, cmap=colores), ax=[eje_c, eje_n], pad=0.015, fraction=0.03)
            barra.set_label("z del vértice [mm]")
            barra.ax.yaxis.set_major_formatter(FuncFormatter(lambda valor, _: f"{valor:.4f}"))
        _guardar(figura, ruta_salida, dpi)
    if cerrar:
        plt.close(figura)
    return figura


def _recuadro_de_campo(forma, objeto_px):
    """Campo visual de una foto en px respecto del objeto (columna, fila) visto en ella: (izquierda, derecha, arriba, abajo, centro_x, centro_y)."""
    alto, ancho = forma
    col, fila = objeto_px
    return (-0.5 - col, ancho - 0.5 - col, -0.5 - fila, alto - 0.5 - fila, (ancho - 1) / 2.0 - col, (alto - 1) / 2.0 - fila)


def graficar_repetibilidad(foto_a_bgr, foto_b_bgr, resultado, etiqueta_a, etiqueta_b, ruta_salida=None, dpi=DPI_GRAFICO, cerrar=True):
    """Dos fotos de la misma posición pedida con el objeto de referencia y el centro de la imagen, y el campo visual de cada una sobre la muestra.

    resultado: ResultadoRepetibilidad. etiqueta_a, etiqueta_b: texto de cada foto (se dibuja arriba a la izquierda). Los ejes del
    tercer panel son los de la impresora: x hacia abajo (filas de la foto), y hacia la derecha (columnas); el origen es el objeto."""
    alto, ancho = foto_a_bgr.shape[:2]
    um = resultado.um_por_px
    objeto_a = (resultado.circulo_a.centro_col_px, resultado.circulo_a.centro_fila_px)
    objeto_b = resultado.objeto_en_b_px
    radio_px = resultado.circulo_a.radio_px
    centro = ((ancho - 1) / 2.0, (alto - 1) / 2.0)
    with plt.rc_context(ESTILO_FIGURAS):
        figura, (eje_a, eje_b, eje_campo) = plt.subplots(1, 3, figsize=(17.0, 5.0), gridspec_kw={"width_ratios": [1, 1, 1.1]})
        for eje, foto, objeto, etiqueta in ((eje_a, foto_a_bgr, objeto_a, etiqueta_a), (eje_b, foto_b_bgr, objeto_b, etiqueta_b)):
            eje.imshow(cv2.cvtColor(foto, cv2.COLOR_BGR2RGB), interpolation="antialiased")
            eje.add_patch(Circle(objeto, radio_px, fill=False, edgecolor=COLOR_CIRCULO, lw=2.2, zorder=3))
            eje.plot([centro[0], objeto[0]], [centro[1], objeto[1]], color="white", lw=1.4, linestyle=(0, (4, 3)), zorder=3,
                     path_effects=[patheffects.withStroke(linewidth=3.0, foreground=(0, 0, 0, 0.5)), patheffects.Normal()])
            eje.plot(*centro, marker="+", color="white", markersize=26, markeredgewidth=2.4, zorder=4,
                     path_effects=[patheffects.withStroke(linewidth=4.4, foreground="black"), patheffects.Normal()])
            eje.text(0.012, 0.99, etiqueta, transform=eje.transAxes, ha="left", va="top", fontsize=11, color="white", fontweight="bold",
                     path_effects=_con_borde(), zorder=6)
            dibujar_barra_de_escala(eje, ancho, alto, um)
            eje.set_axis_off()
            eje.set_xlim(-0.5, ancho - 0.5)
            eje.set_ylim(alto - 0.5, -0.5)
        izq_a, der_a, arr_a, aba_a, cx_a, cy_a = (v * um for v in _recuadro_de_campo((alto, ancho), objeto_a))
        izq_b, der_b, arr_b, aba_b, cx_b, cy_b = (v * um for v in _recuadro_de_campo((alto, ancho), objeto_b))
        for (izq, der, arr, aba), color in (((izq_a, der_a, arr_a, aba_a), COLOR_RAYO_USADO), (((izq_b, der_b, arr_b, aba_b)), COLOR_RAYO_DESCARTADO)):
            eje_campo.add_patch(Rectangle((izq, arr), der - izq, aba - arr, facecolor=color, alpha=0.10, edgecolor="none", zorder=1))
            eje_campo.add_patch(Rectangle((izq, arr), der - izq, aba - arr, fill=False, edgecolor=color, lw=2.0, zorder=2))
        eje_campo.plot([cx_a], [cy_a], marker="+", color=COLOR_RAYO_USADO, markersize=14, markeredgewidth=2.4, zorder=4)
        eje_campo.plot([cx_b], [cy_b], marker="+", color=COLOR_RAYO_DESCARTADO, markersize=14, markeredgewidth=2.4, zorder=4)
        eje_campo.add_patch(Circle((0.0, 0.0), radio_px * um, facecolor=COLOR_CIRCULO, edgecolor="black", lw=1.0, alpha=0.9, zorder=3))
        eje_campo.annotate("", xy=(cx_b, cy_b), xytext=(cx_a, cy_a), arrowprops=dict(arrowstyle="-|>", color="black", lw=2.0, shrinkA=0, shrinkB=0), zorder=5)
        relleno = 0.08 * (max(der_a, der_b) - min(izq_a, izq_b))
        eje_campo.set_xlim(min(izq_a, izq_b) - relleno, max(der_a, der_b) + relleno)
        eje_campo.set_ylim(max(aba_a, aba_b) + relleno, min(arr_a, arr_b) - relleno)
        eje_campo.set_aspect("equal")
        eje_campo.set_xlabel("y de la impresora [µm]")
        eje_campo.set_ylabel("x de la impresora [µm]")
        marcas = [Line2D([0], [0], color=COLOR_RAYO_USADO, lw=2.4), Line2D([0], [0], color=COLOR_RAYO_DESCARTADO, lw=2.4),
                  Line2D([0], [0], marker="o", color="none", markerfacecolor=COLOR_CIRCULO, markeredgecolor="black", markersize=9),
                  Line2D([0], [0], color="black", lw=2.0)]
        textos = ["campo de la foto A", "campo de la foto B", "objeto de referencia (origen)",
                  f"desplazamiento del campo: {resultado.modulo_um:.1f} µm\nΔx = {resultado.campo_dx_um:+.1f} µm, Δy = {resultado.campo_dy_um:+.1f} µm".replace("-", "−")]
        eje_campo.legend(marcas, textos, loc="upper left", bbox_to_anchor=(0.0, -0.14), ncol=2, frameon=False, fontsize=ESTILO_FIGURAS["legend.fontsize"], handlelength=1.6)
        figura.tight_layout()
        _guardar(figura, ruta_salida, dpi)
    if cerrar:
        plt.close(figura)
    return figura


# %%
