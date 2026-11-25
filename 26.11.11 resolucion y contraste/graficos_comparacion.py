# %%

"""
Figura de la comparación de dos sistemas sobre los mismos glóbulos (ver comparacion_sistemas.py).

Tres paneles para un canal: sigma del borde en micrómetros, MTF50 en ciclos por micrómetro y contraste de borde
(Weber), un par de puntos por glóbulo (referencia y comparado) con las barras de error de sigma.
Sin cámara ni impresora ni módulos del proyecto (categoría "imagen pura" de REGLAS_CODIGO.txt).
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

COLOR_REFERENCIA = "#1f77b4"
COLOR_COMPARADO = "#ff7f0e"


def graficar_comparacion(filas_pares, resumen_canal, canal, nombre_referencia, nombre_comparado, ruta_salida=None, mostrar=False):
    """Guarda (y/o muestra) la comparación de un canal. filas_pares: salida de comparar_pares(); resumen_canal: la
    fila de resumir_por_canal() de ese canal. Devuelve la figura de matplotlib."""
    filas = [f for f in filas_pares if f["canal"] == canal]
    if not filas:
        raise ValueError(f"no hay pares comparables en el canal {canal!r}.")
    x = np.arange(len(filas))
    etiquetas = [f"{nombre_referencia} {f['globulo_referencia']}\n{nombre_comparado} {f['globulo_comparado']}" for f in filas]
    figura, ejes = plt.subplots(1, 3, figsize=(15, 4.6))

    def dos_series(eje, referencia, comparado, error_referencia=None, error_comparado=None, ylabel="", titulo=""):
        eje.errorbar(x - 0.08, referencia, yerr=error_referencia, fmt="o", color=COLOR_REFERENCIA, capsize=3, label=nombre_referencia)
        eje.errorbar(x + 0.08, comparado, yerr=error_comparado, fmt="s", color=COLOR_COMPARADO, capsize=3, label=nombre_comparado)
        eje.set_xticks(x)
        eje.set_xticklabels(etiquetas, fontsize=8)
        eje.set_ylabel(ylabel)
        eje.set_title(titulo)
        eje.set_ylim(bottom=0)
        eje.grid(axis="y", alpha=0.25)

    dos_series(ejes[0], [f["sigma_um_referencia"] for f in filas], [f["sigma_um_comparado"] for f in filas],
               [f["error_sigma_um_referencia"] for f in filas], [f["error_sigma_um_comparado"] for f in filas],
               "sigma del borde [um]", "Ancho del borde (menor = mejor)")
    dos_series(ejes[1], [f["mtf50_ciclos_um_referencia"] for f in filas], [f["mtf50_ciclos_um_comparado"] for f in filas],
               ylabel="MTF50 [ciclos/um]", titulo="Frecuencia donde la MTF cae a 0.5 (mayor = mejor)")
    dos_series(ejes[2], [f["weber_borde_referencia"] for f in filas], [f["weber_borde_comparado"] for f in filas],
               ylabel="contraste de borde (Weber)", titulo="Contraste (mayor = mejor)")
    ejes[0].legend(frameon=False)
    figura.suptitle(f"{nombre_comparado} vs {nombre_referencia}, canal {canal}: sigma {resumen_canal['razon_sigma_media']:.2f} "
                    f"± {resumen_canal['error_razon_sigma_total']:.2f} veces el de {nombre_referencia} "
                    f"({resumen_canal['n_pares']} glóbulos; mismos glóbulos en los dos)", fontsize=11)
    figura.tight_layout(rect=(0, 0, 1, 0.93))
    if ruta_salida is not None:
        Path(ruta_salida).parent.mkdir(parents=True, exist_ok=True)
        figura.savefig(ruta_salida, dpi=110)
    if mostrar:
        plt.show()
    else:
        plt.close(figura)
    return figura


# %%
