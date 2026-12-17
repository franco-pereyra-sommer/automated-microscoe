# %%

"""
Figuras de la comparación con varias fotos (ver comparacion_multifoto.py).

  graficar_campo(): una foto entera con sus glóbulos marcados y numerados (el mismo número en todas las fotos) y una
      barra de escala de 10 um. Si la foto trae una barra grabada, se la tapa con una caja y se dibuja la barra
      con la escala que se pasa (la de la grilla), que es la que usan los números.
  graficar_rayos(): un glóbulo con sus rayos, los que se usaron y los descartados (con el motivo), y los perfiles de
      los rayos alineados en su borde con el ajuste erf de la mediana.

Los estilos van en ESTILO_FIGURAS (se aplican solo adentro de estas funciones, no cambian la configuración global de matplotlib).
Sin cámara ni impresora ni módulos del proyecto (categoría "imagen pura" de REGLAS_CODIGO.txt).
"""

import textwrap
from collections import Counter
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import patheffects
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Rectangle
from scipy.special import erf


ESTILO_FIGURAS = {
    "font.size": 14, "axes.labelsize": 14, "axes.titlesize": 14, "xtick.labelsize": 12, "ytick.labelsize": 12, "legend.fontsize": 12,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
}

print(f"{ESTILO_FIGURAS["font.size"] = }")

# --- campos ---
PX_POR_PULGADA_CAMPO = 360        # píxeles de la foto por pulgada de figura (define el tamaño en papel)
DPI_CAMPO = 250                   # resolución del PNG guardado (la foto se reduce un poco)
LARGO_BARRA_UM = 10.0
TAMANO_ETIQUETA_PT = 9
COLOR_CIRCULO = "#ffe600"
COLOR_SIN_MEDIR = "#ffffff"
GRIS_CAJA = "#f4f4f4"             # como la caja de la barra grabada en las fotos de la mesa
MARGEN_CAJA_PX = 12               # separación de la caja a los bordes de la foto

# --- rayos ---
COLOR_RAYO_USADO = "#00d5ff"
COLOR_RAYO_DESCARTADO = "#ff6d00"
FRACCION_RADIO_DESDE = 0.55       # los rayos se dibujan entre estos dos radios (fracción del radio del glóbulo)
FRACCION_RADIO_HASTA = 1.45
FRACCION_RADIO_RECORTE = 1.75     # mitad del lado del recorte de la foto
ANCHO_TEXTO_LEYENDA = 44          # caracteres por línea en la leyenda de motivos de descarte


def _con_borde(color_borde="black", ancho=2.0):
    return [patheffects.withStroke(linewidth=ancho, foreground=color_borde)]


def dibujar_barra_de_escala(eje, ancho_foto_px, alto_foto_px, um_por_px, largo_um=LARGO_BARRA_UM, caja_a_tapar_px=None,
                            tamano_texto_pt=7.5):
    """Dibuja en la esquina superior derecha una caja gris con una barra vertical de `largo_um` micrómetros (como la de la mesa).

    caja_a_tapar_px: (x0, y0, x1, y1) de la barra grabada en la foto, si la hay; la caja nueva la cubre entera (se usa
    ese mismo rectángulo, así no asoma nada de la vieja). Si es None la caja se arma alrededor de la barra."""
    largo_px = largo_um / um_por_px
    if caja_a_tapar_px is not None:
        x0, y0, x1, y1 = caja_a_tapar_px
    else:
        ancho_caja, alto_caja = 0.045 * ancho_foto_px, largo_px + 0.04 * alto_foto_px
        x1, y0 = ancho_foto_px - MARGEN_CAJA_PX, MARGEN_CAJA_PX
        x0, y1 = x1 - ancho_caja, y0 + alto_caja
    eje.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, facecolor=GRIS_CAJA, edgecolor="none", zorder=5))
    centro_y = (y0 + y1) / 2.0
    x_barra = x0 + 0.72 * (x1 - x0)
    y_alta, y_baja = centro_y - largo_px / 2.0, centro_y + largo_px / 2.0
    tope = 0.28 * (x1 - x0)
    eje.plot([x_barra, x_barra], [y_alta, y_baja], color="black", lw=2.2, solid_capstyle="butt", zorder=6)
    for y in (y_alta, y_baja):
        eje.plot([x_barra - tope / 2, x_barra + tope / 2], [y, y], color="black", lw=2.2, solid_capstyle="butt", zorder=6)
    eje.text(x0 + 0.30 * (x1 - x0), centro_y, f"{largo_um:g} µm", rotation=90, ha="center", va="center", fontsize=tamano_texto_pt,
             color="black", zorder=6)


def graficar_campo(imagen_bgr, circulos, um_por_px, ruta_salida=None, titulo=None, caja_a_tapar_px=None, circulos_sin_medir=(),
                   tamano_etiqueta_pt=TAMANO_ETIQUETA_PT, px_por_pulgada=PX_POR_PULGADA_CAMPO, dpi=DPI_CAMPO, cerrar=True):
    """Dibuja una foto con sus glóbulos numerados y una barra de escala; guarda un PNG y devuelve la figura.

    circulos: lista de (numero, centro_fila_px, centro_col_px, radio_px) de los glóbulos medidos (en píxeles de numpy).
    circulos_sin_medir: lo mismo para los glóbulos que no se pudieron medir en esta foto (se dibujan punteados, con asterisco:
        la posición es la esperada, no una medición).
    um_por_px: escala de ESTA foto. titulo: texto chico abajo a la izquierda (None = sin texto)."""
    alto, ancho = imagen_bgr.shape[:2]
    with plt.rc_context(ESTILO_FIGURAS):
        figura = plt.figure(figsize=(ancho / px_por_pulgada, alto / px_por_pulgada))
        eje = figura.add_axes([0, 0, 1, 1])
        eje.imshow(cv2.cvtColor(imagen_bgr, cv2.COLOR_BGR2RGB), interpolation="antialiased")
        eje.set_axis_off()
        for numero, fila, columna, radio in circulos:
            eje.add_patch(Circle((columna, fila), radio, fill=False, edgecolor=COLOR_CIRCULO, lw=1.1, zorder=3))
            eje.text(columna, fila, str(numero), ha="center", va="center", fontsize=tamano_etiqueta_pt, fontweight="bold", color="white",
                     path_effects=_con_borde(), zorder=4)
        for numero, fila, columna, radio in circulos_sin_medir:
            eje.add_patch(Circle((columna, fila), radio, fill=False, edgecolor=COLOR_SIN_MEDIR, lw=1.1, linestyle=(0, (4, 3)), zorder=3))
            eje.text(columna, fila, f"{numero}*", ha="center", va="center", fontsize=tamano_etiqueta_pt, fontweight="bold", color="white",
                     path_effects=_con_borde(), zorder=4)
        dibujar_barra_de_escala(eje, ancho, alto, um_por_px, caja_a_tapar_px=caja_a_tapar_px)
        if titulo or circulos_sin_medir:
            texto = (titulo or "") + ("\n* sin medir (posición esperada)" if circulos_sin_medir else "")
            eje.text(0.012, 0.995, texto.strip(), transform=eje.transAxes, ha="left", va="top", fontsize=8, color="white",
                     path_effects=_con_borde(), zorder=6)
        eje.set_xlim(-0.5, ancho - 0.5)
        eje.set_ylim(alto - 0.5, -0.5)
        if ruta_salida is not None:
            Path(ruta_salida).parent.mkdir(parents=True, exist_ok=True)
            figura.savefig(ruta_salida, dpi=dpi)
    if cerrar:
        plt.close(figura)
    return figura


def _perfil_normalizado(rayo, r_alineacion_px, nivel_medio, amplitud):
    """(r - r_alineacion, (I - A) / B): el perfil de un rayo llevado a la escala del ajuste, para superponerlos."""
    return rayo.r - r_alineacion_px, (rayo.perfil - nivel_medio) / amplitud


def graficar_rayos(imagen_bgr, medicion, canal, ruta_salida=None, titulo=None, cerrar=True):
    """Figura de un glóbulo: sus rayos (usados y descartados, con el motivo) y los perfiles alineados. Devuelve la figura.

    medicion: la MedicionGlobulo de ese glóbulo (con su `resultado`); imagen_bgr: la foto entera.
    Los rayos se dibujan entre 0.55 y 1.45 radios; los descartados en naranja, los usados en celeste."""
    resultado = medicion.resultado
    if resultado is None:
        raise ValueError(f"el glóbulo {medicion.numero} no tiene resultado para graficar: {medicion.advertencia}")
    circulo = resultado.circulo
    radio = circulo.radio_px
    validos = [rayo for rayo in resultado.rayos if rayo.valido]
    descartados = [rayo for rayo in resultado.rayos if not rayo.valido]

    mitad = FRACCION_RADIO_RECORTE * radio
    alto, ancho = imagen_bgr.shape[:2]
    f0, f1 = int(max(0, circulo.centro_fila_px - mitad)), int(min(alto, circulo.centro_fila_px + mitad))
    c0, c1 = int(max(0, circulo.centro_col_px - mitad)), int(min(ancho, circulo.centro_col_px + mitad))

    with plt.rc_context(ESTILO_FIGURAS):
        figura, (eje_foto, eje_perfiles) = plt.subplots(1, 2, figsize=(10.5, 4.8), gridspec_kw={"width_ratios": [1, 1.25]})
        eje_foto.imshow(cv2.cvtColor(imagen_bgr[f0:f1, c0:c1], cv2.COLOR_BGR2RGB), extent=(c0 - 0.5, c1 - 0.5, f1 - 0.5, f0 - 0.5))
        for rayo in resultado.rayos:
            direccion = np.array([np.cos(rayo.angulo_rad), np.sin(rayo.angulo_rad)])           # (columna, fila)
            desde = np.array([circulo.centro_col_px, circulo.centro_fila_px]) + FRACCION_RADIO_DESDE * radio * direccion
            hasta = np.array([circulo.centro_col_px, circulo.centro_fila_px]) + FRACCION_RADIO_HASTA * radio * direccion
            color = COLOR_RAYO_USADO if rayo.valido else COLOR_RAYO_DESCARTADO
            eje_foto.plot([desde[0], hasta[0]], [desde[1], hasta[1]], color=color, lw=1.1, solid_capstyle="round", zorder=3,
                          path_effects=[patheffects.withStroke(linewidth=2.2, foreground=(0, 0, 0, 0.45)), patheffects.Normal()])
        eje_foto.add_patch(Circle((circulo.centro_col_px, circulo.centro_fila_px), radio, fill=False, edgecolor="white", lw=0.8,
                                  linestyle=(0, (3, 3)), zorder=2))
        eje_foto.set_xlim(c0 - 0.5, c1 - 0.5)
        eje_foto.set_ylim(f1 - 0.5, f0 - 0.5)
        eje_foto.set_axis_off()
        # eje_foto.set_title(titulo or f"Glóbulo {medicion.numero} ({canal})", loc="left")
        # leyenda de colores debajo de la foto: usados y, por cada motivo de descarte, cuántos rayos y por qué
        # motivos = Counter(rayo.motivo for rayo in descartados)
        # marcas = [Line2D([0], [0], color=COLOR_RAYO_USADO, lw=2.4)]
        # textos = [f"usados: {len(validos)} de {len(resultado.rayos)}"]
        # for motivo, n in motivos.most_common():
        #     marcas.append(Line2D([0], [0], color=COLOR_RAYO_DESCARTADO, lw=2.4))
        #     textos.append(textwrap.fill(f"descartados ({n}): {motivo}", width=ANCHO_TEXTO_LEYENDA))
        # eje_foto.legend(marcas, textos, loc="upper left", bbox_to_anchor=(0.0, -0.02), frameon=False, fontsize=8, handlelength=1.6,
        #                 labelspacing=0.5, borderaxespad=0.0)

        # No me gusta que haya una descripcion de porque se descartaron
        motivos = Counter(rayo.motivo for rayo in descartados)
        marcas = [Line2D([0], [0], color=COLOR_RAYO_USADO, lw=2.4)]
        textos = [f"usados: {len(validos)} de {len(resultado.rayos)}"]

        marcas.append(Line2D([0], [0], color=COLOR_RAYO_DESCARTADO, lw=2.4))
        textos.append(textwrap.fill(f"descartados: {len(descartados)}", width=ANCHO_TEXTO_LEYENDA))
        eje_foto.legend(marcas, textos, loc="upper left", bbox_to_anchor=(0.0, -0.02), frameon=False, fontsize=ESTILO_FIGURAS["legend.fontsize"], handlelength=1.6,
                        labelspacing=0.5, borderaxespad=0.0)

        # perfiles alineados en el borde y normalizados con la mediana de los usados: 0 = nivel medio del borde, -1 interior, +1 fondo
        nivel_a = float(np.median([r.ajuste.nivel_medio for r in validos])) if validos else 1.0
        amplitud_b = float(np.median([r.ajuste.amplitud for r in validos])) if validos else 1.0
        for rayo in descartados:
            alineacion = rayo.ajuste.r_borde_px if rayo.ajuste is not None else radio
            x, y = _perfil_normalizado(rayo, alineacion, nivel_a, amplitud_b)
            eje_perfiles.plot(x, y, color=COLOR_RAYO_DESCARTADO, lw=0.7, alpha=0.55, zorder=2)
        for rayo in validos:
            x, y = _perfil_normalizado(rayo, rayo.ajuste.r_borde_px, nivel_a, amplitud_b)
            eje_perfiles.plot(x, y, color="0.55", lw=0.7, alpha=0.6, zorder=3)
        if validos:
            sigma = medicion.resolucion_px / np.sqrt(2.0) if np.isfinite(medicion.resolucion_px) else float(np.median([r.ajuste.sigma_px for r in validos]))
            x_modelo = np.linspace(-FRACCION_RADIO_RECORTE * radio / 2, FRACCION_RADIO_RECORTE * radio / 2, 400)
            eje_perfiles.plot(x_modelo, erf(x_modelo / (np.sqrt(2.0) * sigma)), color="black", lw=1.8, zorder=4)
        eje_perfiles.axhline(0, color="0.8", lw=0.6, zorder=1)
        eje_perfiles.axvline(0, color="0.8", lw=0.6, zorder=1)
        eje_perfiles.set_xlim(-0.8 * radio, 0.8 * radio)
        eje_perfiles.set_ylim(-1.6, 1.6)
        # eje_perfiles.set_xlabel("distancia al borde del ajuste, r - r0 [px]")
        eje_perfiles.set_xlabel("Distancia radial respecto del borde ajustado[px]")
        # eje_perfiles.set_ylabel("(I - A) / B  (−1 interior, +1 fondo)")
        eje_perfiles.set_ylabel("(Intensidad - a) / b")
        # eje_perfiles.set_title("Perfiles alineados en el borde", loc="left")
        eje_perfiles.legend([Line2D([0], [0], color="0.55", lw=1.6), Line2D([0], [0], color=COLOR_RAYO_DESCARTADO, lw=1.6),
                             Line2D([0], [0], color="black", lw=1.8)], ["usados", "descartados", "erf de la mediana"],
                            loc="upper left", bbox_to_anchor=(0.0, -0.14), ncol=3, frameon=False, fontsize=ESTILO_FIGURAS["legend.fontsize"], handlelength=1.6)
        texto = f"resolución √2·σ = {medicion.resolucion_px:.2f} px"
        if medicion.um_por_px:
            texto += f" = {medicion.resolucion_um:.3f} µm"
        texto += f"\nMichelson = {medicion.contraste:.3f}\n(mediana de los {len(validos)} rayos usados)"
        # eje_perfiles.text(0.03, 0.97, texto, transform=eje_perfiles.transAxes, ha="left", va="top", fontsize=8.5)
        print(f"{titulo}\n{texto}\n(−1 interior, +1 fondo)\n\n")
        figura.tight_layout()
        if ruta_salida is not None:
            Path(ruta_salida).parent.mkdir(parents=True, exist_ok=True)
            figura.savefig(ruta_salida, dpi=200, bbox_inches="tight")
    if cerrar:
        plt.close(figura)
    return figura


# %%
