# %%

"""
Figura del contraste con ruido: ruido temporal contra nivel de gris y CNR de cada glóbulo.
Carpeta: 26.11.11 resolucion y contraste          Inicio: 2026-12-09
Objetivo: mostrar de un vistazo (a) cómo cambia el ruido de la cámara con el nivel (medido en el campo blanco contra la recta
    entre el negro y el blanco) y en qué niveles caen el fondo y el interior de los glóbulos, y (b) el CNR de cada glóbulo.
Enfoque (qué se propone para resolverlo): matplotlib simple; no usa nada de la base. Los niveles de los glóbulos van en una tira
    aparte debajo del panel a (comparten el eje x) para que no se pisen con las curvas.
Módulos base que usa: ninguno.
Propuestas para la base (si hay): ninguna.
Estado: EN PRUEBA        Resultado: usada por correr_contraste_con_ruido.py.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec


COLORES = {"gris": "#4d4d4d", "G": "#2e8b57", "R": "#c0392b", "B": "#2f6db5"}
MARCADORES = {"gris": "o", "G": "s", "R": "^", "B": "D"}
NOMBRES = {"gris": "gris", "G": "verde", "R": "rojo", "B": "azul"}
NIVEL_MAXIMO_EJE = 200.0
HOLGURA_ARRIBA_PANEL_B = 1.25          # el eje del CNR llega a este múltiplo del mayor CNR + dispersión, para dejar lugar a la leyenda


def figura_contraste_con_ruido(modelos_medidos, modelos_dos_puntos, estadisticos_negro, filas_globulos, k_rose=5.0, titulo_b=None):
    """Devuelve la figura de dos paneles.

    Panel a: sigma contra nivel de gris por canal: puntos y línea continua = curva medida en el campo blanco; línea de trazos = recta de
    sigma^2 entre el negro y el blanco (modelo de dos puntos); círculo vacío = el negro medido. Debajo, una tira con los niveles de
    fondo (arriba) e interior (abajo) de cada glóbulo en el canal gris. Panel b: CNR por glóbulo y canal (barra = dispersión entre
    rayos) y la línea del criterio de Rose.

    modelos_medidos, modelos_dos_puntos: {canal: ModeloRuido}; estadisticos_negro: {canal: EstadisticosDePila};
    filas_globulos: lista de dicts con las claves canal, globulo, cnr, cnr_std, nivel_exterior, nivel_interior.
    """
    canales = list(modelos_medidos)
    figura = plt.figure(figsize=(10.5, 4.6))
    rejilla = GridSpec(2, 2, figure=figura, height_ratios=[1.0, 0.16], width_ratios=[1.0, 1.15], hspace=0.10, wspace=0.28)
    ax_a, ax_tira, ax_b = figura.add_subplot(rejilla[0, 0]), figura.add_subplot(rejilla[1, 0]), figura.add_subplot(rejilla[:, 1])

    x = np.linspace(0.0, NIVEL_MAXIMO_EJE, 200)
    for canal in canales:
        color, medido = COLORES[canal], modelos_medidos[canal]
        ax_a.plot(medido.niveles, np.sqrt(medido.varianzas), MARCADORES[canal] + "-", color=color, ms=4.5, lw=1.4, label=NOMBRES[canal])
        ax_a.plot(x, modelos_dos_puntos[canal].sigma(x), "--", color=color, lw=0.9, alpha=0.8)
        negro = estadisticos_negro[canal]
        ax_a.plot([negro.nivel_medio], [negro.sigma_por_pares], "o", mfc="white", mec=color, ms=6, mew=1.3)
    ax_a.plot([], [], "--", color="0.4", lw=0.9, label="recta negro-blanco (σ² lineal)")
    ax_a.plot([], [], "o", mfc="white", mec="0.4", ms=6, mew=1.3, label="negro (recortado)")
    ax_a.set_xlim(0, NIVEL_MAXIMO_EJE)
    ax_a.set_ylim(0, ax_a.get_ylim()[1])
    ax_a.set_ylabel("ruido temporal σ (niveles de gris)")
    ax_a.set_title("medido en el blanco: casi constante de 100 a 180", loc="left", fontsize=10)
    ax_a.legend(loc="lower right", fontsize=7.5, frameon=False, bbox_to_anchor=(1.0, 0.0), handlelength=1.8)
    ax_a.tick_params(labelbottom=False)
    ax_a.spines[["top", "right"]].set_visible(False)

    gris = [f for f in filas_globulos if f["canal"] == "gris"]
    ax_tira.set_xlim(0, NIVEL_MAXIMO_EJE)
    ax_tira.set_ylim(-0.6, 1.6)
    if gris:
        ax_tira.plot([f["nivel_exterior"] for f in gris], np.full(len(gris), 1.0), "|", color="0.2", ms=9, mew=1.4)
        ax_tira.plot([f["nivel_interior"] for f in gris], np.zeros(len(gris)), "|", color="0.2", ms=9, mew=1.4)
    ax_tira.set_yticks([0.0, 1.0], ["glóbulos: interior", "glóbulos: fondo"], fontsize=7.5)
    ax_tira.set_xlabel("nivel de gris medio (archivo JPEG)")
    ax_tira.spines[["top", "right", "left"]].set_visible(False)
    ax_tira.tick_params(axis="y", length=0)

    indices = sorted({f["globulo"] for f in filas_globulos})
    desplazamiento = {canal: (i - (len(canales) - 1) / 2.0) * 0.22 for i, canal in enumerate(canales)}
    techo = 0.0
    for canal in canales:
        filas = sorted((f for f in filas_globulos if f["canal"] == canal), key=lambda f: f["globulo"])
        ax_b.errorbar([f["globulo"] + desplazamiento[canal] for f in filas], [f["cnr"] for f in filas], yerr=[f["cnr_std"] for f in filas],
                      fmt=MARCADORES[canal], color=COLORES[canal], ms=4.5, lw=0.8, capsize=0, label=NOMBRES[canal])
        techo = max(techo, max(f["cnr"] + f["cnr_std"] for f in filas if np.isfinite(f["cnr"])))
    ax_b.axhline(k_rose, color="0.4", lw=0.9, ls=(0, (3, 2)))
    ax_b.text(indices[-1] + 0.65, k_rose + 0.015 * techo, f"criterio de Rose, k = {k_rose:g}", ha="right", va="bottom", fontsize=7.5, color="0.35")
    ax_b.set_xticks(indices)
    ax_b.set_xlim(indices[0] - 0.7, indices[-1] + 0.7)
    ax_b.set_ylim(0, HOLGURA_ARRIBA_PANEL_B * techo)
    ax_b.set_xlabel("glóbulo (índice de ImageJ)")
    ax_b.set_ylabel("CNR = 2|B| / σ del fondo")
    ax_b.set_title(titulo_b or "CNR de cada glóbulo", loc="left", fontsize=10)
    ax_b.legend(loc="upper right", ncol=len(canales), fontsize=8, frameon=False)
    ax_b.spines[["top", "right"]].set_visible(False)
    return figura


def graficar_contraste_con_ruido(modelos_medidos, modelos_dos_puntos, estadisticos_negro, filas_globulos, ruta_png, k_rose=5.0, titulo_b=None):
    """Guarda la figura de figura_contraste_con_ruido en ruta_png."""
    figura = figura_contraste_con_ruido(modelos_medidos, modelos_dos_puntos, estadisticos_negro, filas_globulos, k_rose, titulo_b)
    figura.savefig(ruta_png, dpi=200, bbox_inches="tight")
    plt.close(figura)


# %%
