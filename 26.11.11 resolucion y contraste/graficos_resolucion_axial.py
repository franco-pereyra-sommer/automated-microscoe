# %%

"""
Figura de la resolución axial: ancho del borde contra la distancia al mejor foco de cada glóbulo y mapa del desfase de foco en el campo.
Carpeta: 26.11.11 resolucion y contraste          Inicio: 2026-12-08
Objetivo: mostrar de un vistazo que los glóbulos caen sobre una misma curva sigma(z) = raiz(sigma0^2 + k^2 (z - z0)^2) y si el
    foco cambia de un lado a otro del campo (inclinación de la muestra o curvatura de campo).
Enfoque (qué se propone para resolverlo): matplotlib simple; cada punto es (z - z0_i, sqrt(sigma_ref_i^2 + sigma_rel_i^2)).
Módulos base que usa: ninguno.
Propuestas para la base (si hay): ninguna.
Estado: EN PRUEBA        Resultado: usada por correr_resolucion_axial.py.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm

from resolucion_axial import profundidad_de_campo_um


COLOR_PUNTOS = "#6b7a8f"
COLOR_CURVA = "#c0392b"
MAPA_DESFASE = "PuOr"


def graficar_resolucion_axial(desplazamientos_um, sigma_rel_px, sigma_ref_px, desfases_um, sigma0_px, k_px_por_um,
                              posiciones_px, forma_imagen, ruta_png, um_por_px=None):
    """Guarda la figura de dos paneles en ruta_png. Los anchos van en um si se da um_por_px, y en px si no.

    Panel a: un punto por glóbulo y cuadro (el cuadro de referencia es el de distancia -d_i), la curva con la sigma0 mediana y k, y la
    profundidad de campo con el criterio raiz(2). Panel b: el desfase z0_i - z_ref de cada glóbulo sobre el campo.
    """
    escala = um_por_px if um_por_px else 1.0
    unidad = "µm" if um_por_px else "px"
    sigma0_mediana = float(np.nanmedian(sigma0_px))
    figura, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(10.5, 4.2), gridspec_kw=dict(width_ratios=[1.25, 1], wspace=0.35))
    for i in range(len(sigma_ref_px)):
        if not np.isfinite(sigma_ref_px[i]) or not np.isfinite(desfases_um[i]):
            continue
        xs, ys = [-desfases_um[i]], [sigma_ref_px[i] * escala]
        for j, D in enumerate(desplazamientos_um):
            if np.isfinite(sigma_rel_px[i, j]):
                xs.append(D - desfases_um[i])
                ys.append(np.hypot(sigma_ref_px[i], sigma_rel_px[i, j]) * escala)
        ax_a.plot(xs, ys, "o", ms=3.5, color=COLOR_PUNTOS, alpha=0.55, mew=0)
    x = np.linspace(-1.2 * np.max(np.abs(desplazamientos_um)), 1.2 * np.max(np.abs(desplazamientos_um)), 400)
    ax_a.plot(x, np.hypot(sigma0_mediana, k_px_por_um * x) * escala, color=COLOR_CURVA, lw=1.8)
    campo = float(profundidad_de_campo_um(sigma0_mediana, k_px_por_um))
    ax_a.axhline(np.sqrt(2.0) * sigma0_mediana * escala, color="0.45", lw=0.8, ls=(0, (3, 2)))
    ax_a.axvspan(-campo / 2, campo / 2, color=COLOR_CURVA, alpha=0.10, lw=0)
    ax_a.set_xlabel("distancia al mejor foco de cada glóbulo (µm)")
    ax_a.set_ylabel(f"ancho del borde σ ({unidad})")
    ax_a.set_title(f"profundidad de campo {campo:.1f} µm (σ ≤ √2·σ₀)", loc="left", fontsize=10)
    ax_a.set_ylim(bottom=0)
    ax_a.spines[["top", "right"]].set_visible(False)

    columnas = [p[0] for p in posiciones_px]
    filas = [p[1] for p in posiciones_px]
    desfases = np.where(np.isfinite(desfases_um), desfases_um, 0.0)
    limite = max(0.5, float(np.nanmax(np.abs(desfases_um))))
    puntos = ax_b.scatter(columnas, filas, c=desfases, cmap=MAPA_DESFASE, norm=TwoSlopeNorm(vcenter=0.0, vmin=-limite, vmax=limite),
                          s=140, edgecolor="0.25", linewidth=0.6)
    for numero, (c, f) in enumerate(zip(columnas, filas), start=1):
        ax_b.annotate(str(numero), (c, f), ha="center", va="center", fontsize=8, color="0.1")
    ax_b.set_xlim(0, forma_imagen[1])
    ax_b.set_ylim(forma_imagen[0], 0)
    ax_b.set_aspect("equal")
    ax_b.set_xlabel("columna (px)")
    ax_b.set_ylabel("fila (px)")
    ax_b.spines[["top", "right"]].set_visible(False)
    barra = figura.colorbar(puntos, ax=ax_b, fraction=0.046, pad=0.03)
    barra.set_label("foco del glóbulo menos foco de la referencia (µm)")
    figura.savefig(ruta_png, dpi=200, bbox_inches="tight")
    plt.close(figura)


# %%
