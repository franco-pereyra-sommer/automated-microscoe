# %%

"""
Contraste de los mismos glóbulos en los dos sistemas con métricas que no salen del ajuste de la ERF.
Carpeta: 26.11.11 resolucion y contraste          Inicio: 2026-12-03
Objetivo: comprobar, con RMS y Michelson por percentiles (contraste_alternativo.py), si el micro de mesa da más
    contraste que el construido en los mismos glóbulos, como pasa con el Michelson y el Weber del borde.
Enfoque (qué se propone para resolverlo):
    1. Se leen las mismas entradas que correr_resolucion_y_contraste.py (fotos, CSV de ImageJ, rectángulo del campo) y
       se emparejan los glóbulos por posición (campo_comun.py).
    2. En cada foto se refina el círculo de cada glóbulo sobre el canal gris (perfiles_de_borde.refinar_centro_y_radio) y
       se mide el contraste en el disco de 1.5 radios restringido a los sectores angulares cuyos rayos el ajuste de borde
       dio por válidos (exterior plano: sin vecinos ni suciedad). Es la medición principal (columnas *_sector).
       Como control se guarda también la variante "disco entero con anillo de fondo y vecinos marcados enmascarados",
       que se contamina con los glóbulos vecinos que no se marcaron en ImageJ (campos densos): sirve para ver cuánto
       importa elegir bien los píxeles. No hace falta la escala en um/px: el ROI va en radios de cada glóbulo.
    3. Por métrica y canal: cociente construido / mesa glóbulo por glóbulo, su media ± desvío/raíz(n), cuántos pares
       dan menos contraste en el construido y la probabilidad (prueba del signo, una cola) de que salga así por azar.
Módulos base que usa: ninguno. Todo es imagen pura.
Propuestas para la base (si hay): ninguna.
Estado: EN PRUEBA        Resultado: probado con datos sintéticos (test_contraste_alternativo.py); corrido sobre las fotos
    del 2026-10-29 (construido) y de la mesa.

Salidas (en CARPETA_SALIDA / "contraste_alternativo"):
    contraste_por_globulo.csv    una fila por sistema, glóbulo y canal
    contraste_pares.csv          una fila por par de glóbulos y canal, con los cocientes
    contraste_resumen.csv        una fila por canal y métrica
    contraste_<canal>.png        la comparación por métrica
    roi_<sistema>.png            dónde está el ROI, los sectores válidos y el anillo del control de cada glóbulo (campo entero)
    recortes_<sistema>.png       un recorte por glóbulo con los sectores válidos, para revisar a ojo que evitan a los vecinos
"""

import csv
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
from matplotlib.patches import Wedge
import numpy as np
from scipy.stats import binomtest

from contraste_alternativo import ConfigContraste, medir_contraste_alternativo, medir_contraste_sectores
from correr_resolucion_y_contraste import (
    CARPETA_FOTOS,
    CARPETA_SALIDA,
    PX_POR_UNIDAD_CSV_CAMPO,
    RUTA_CSV_CAMPO,
    SISTEMA_COMPARADO,
    SISTEMA_REFERENCIA,
    SISTEMAS,
    emparejar_sistemas,
)
from perfiles_de_borde import ConfigPerfiles, medir_rayos, refinar_centro_y_radio
from resolucion_contraste import canal_de_trabajo


# ============================================================
# CONFIGURACIÓN (lo que se toca)
# ============================================================

CANALES = ("gris", "G", "R")                   # el azul casi no tiene contraste entre glóbulo y fondo
CONFIG_CONTRASTE = ConfigContraste()
CONFIG_PERFILES = ConfigPerfiles()             # solo para refinar el círculo
SUBCARPETA_SALIDA = "contraste_alternativo"
METRICAS_SECTOR = ("rms_sector", "michelson_pct_sector", "michelson_crudo_sector")          # medición principal
METRICAS_DISCO = ("rms_clasico", "rms_plano", "rms_neto", "michelson_pct", "michelson_crudo", "ruido_fondo")   # control
METRICAS = METRICAS_SECTOR + METRICAS_DISCO
DESCRIPCION_METRICAS = {
    "rms_sector": "RMS en los sectores válidos",
    "michelson_pct_sector": "Michelson por percentiles 2-98, sectores válidos",
    "michelson_crudo_sector": "Michelson con máx. y mín., sectores válidos",
    "rms_clasico": "[control] disco entero: RMS",
    "rms_plano": "[control] disco entero: RMS con plano de fondo",
    "rms_neto": "[control] disco entero: RMS sin piso",
    "michelson_pct": "[control] disco entero: Michelson percentiles",
    "michelson_crudo": "[control] disco entero: Michelson máx-mín",
    "ruido_fondo": "[control] piso: variación del anillo",
}
METRICAS_EN_FIGURA = METRICAS_SECTOR
COLOR_REFERENCIA = "#1f77b4"
COLOR_COMPARADO = "#ff7f0e"


# ============================================================
# PROCESAMIENTO
# ============================================================

def _leer_imagen(ruta):
    imagen = cv2.imread(str(ruta), cv2.IMREAD_COLOR)
    if imagen is None:
        raise FileNotFoundError(f"no se pudo leer la foto: {ruta}")
    return imagen


def medir_sistema(foto, circulos, canales=CANALES, config_contraste=CONFIG_CONTRASTE, config_perfiles=CONFIG_PERFILES):
    """Contraste alternativo de todos los glóbulos de una foto. Devuelve (filas, circulos_refinados, sectores);
    las filas son dicts y sectores[(indice, canal)] son los ángulos de los rayos válidos."""
    imagen = _leer_imagen(foto)
    gris = canal_de_trabajo(imagen, "gris")
    refinados = [refinar_centro_y_radio(gris, c.centro_fila_px, c.centro_col_px, c.diametro_px / 2.0, config_perfiles)
                 for c in circulos]
    filas, sectores = [], {}
    for canal in canales:
        plano = canal_de_trabajo(imagen, canal)
        for k, (circulo, refinado) in enumerate(zip(circulos, refinados)):
            otros = [(r.centro_fila_px, r.centro_col_px, r.radio_px) for j, r in enumerate(refinados) if j != k]
            m = medir_contraste_alternativo(plano, refinado.centro_fila_px, refinado.centro_col_px, refinado.radio_px, otros, config_contraste)
            rayos = medir_rayos(plano, refinado.centro_fila_px, refinado.centro_col_px, refinado.radio_px, refinado.polaridad, config_perfiles)
            angulos = [r.angulo_rad for r in rayos if r.valido]
            sectores[(circulo.indice, canal)] = angulos
            ms = medir_contraste_sectores(plano, refinado.centro_fila_px, refinado.centro_col_px, refinado.radio_px, angulos,
                                          config_perfiles.n_rayos, config_contraste.factor_roi)
            fila = {"globulo": circulo.indice, "canal": canal, "radio_px": refinado.radio_px, "n_pixeles_roi": m.n_pixeles_roi,
                    "n_pixeles_fondo": m.n_pixeles_fondo, "fraccion_roi_usada": m.fraccion_roi_usada,
                    "n_sectores_validos": ms.n_sectores_validos, "n_sectores": ms.n_sectores, "n_pixeles_roi_sector": ms.n_pixeles_roi,
                    "advertencias": "; ".join(m.advertencias + ms.advertencias),
                    "rms_sector": ms.rms, "michelson_pct_sector": ms.michelson_pct, "michelson_crudo_sector": ms.michelson_crudo}
            fila.update({nombre: getattr(m, nombre) for nombre in METRICAS_DISCO})
            filas.append(fila)
    return filas, refinados, sectores


def comparar_contraste(filas_referencia, filas_comparado, pares_de_indices, canales=CANALES, metricas=METRICAS):
    """Cociente comparado / referencia de cada métrica en cada par. Devuelve (filas_de_pares, filas_de_resumen)."""
    por_clave = {nombre: {(f["globulo"], f["canal"]): f for f in filas}
                 for nombre, filas in (("ref", filas_referencia), ("comp", filas_comparado))}
    pares = []
    for canal in canales:
        for indice_ref, indice_comp in pares_de_indices:
            ref, comp = por_clave["ref"][(indice_ref, canal)], por_clave["comp"][(indice_comp, canal)]
            fila = {"canal": canal, "globulo_referencia": indice_ref, "globulo_comparado": indice_comp}
            for nombre in metricas:
                fila[f"{nombre}_referencia"], fila[f"{nombre}_comparado"] = ref[nombre], comp[nombre]
                fila[f"razon_{nombre}"] = comp[nombre] / ref[nombre] if ref[nombre] > 0 else np.nan
            pares.append(fila)

    resumen = []
    for canal in canales:
        for nombre in metricas:
            razones = np.array([f[f"razon_{nombre}"] for f in pares if f["canal"] == canal], dtype=float)
            razones = razones[np.isfinite(razones)]
            n = razones.size
            if n == 0:
                continue
            menos = int(np.sum(razones < 1.0))
            resumen.append({
                "canal": canal, "metrica": nombre, "n_pares": n,
                "razon_media": float(np.mean(razones)),
                "error_razon": float(np.std(razones, ddof=1) / np.sqrt(n)) if n > 1 else float("nan"),
                "razon_minima": float(np.min(razones)), "razon_maxima": float(np.max(razones)),
                "pares_con_menos_en_comparado": menos,
                # una cola: la hipótesis (a priori) es que el comparado tiene MENOS contraste
                "p_signo_una_cola": float(binomtest(menos, n, 0.5, alternative="greater").pvalue),
            })
    return pares, resumen


# ============================================================
# SALIDAS
# ============================================================

def _escribir_csv(ruta, filas, columnas=None):
    columnas = columnas or list(filas[0])
    with open(ruta, "w", newline="", encoding="utf-8") as f:
        escritor = csv.DictWriter(f, fieldnames=columnas)
        escritor.writeheader()
        escritor.writerows(filas)


def graficar_roi(foto, circulos_refinados, indices, config, ruta_salida, titulo, sectores=None, n_rayos=72):
    """Dibuja sobre la foto el círculo de cada glóbulo, su ROI y el anillo de fondo."""
    imagen = cv2.cvtColor(_leer_imagen(foto), cv2.COLOR_BGR2RGB)
    figura, eje = plt.subplots(figsize=(9, 9 * imagen.shape[0] / imagen.shape[1]))
    eje.imshow(imagen)
    for refinado, indice in zip(circulos_refinados, indices):
        cx, cy, r = refinado.centro_col_px, refinado.centro_fila_px, refinado.radio_px
        for angulo in (sectores or {}).get(indice, []):       # sectores de los rayos válidos (canal gris), en verde
            grados = np.degrees(angulo)
            eje.add_patch(Wedge((cx, cy), config.factor_roi * r, grados - 180.0 / n_rayos, grados + 180.0 / n_rayos,
                                color="lime", alpha=0.28, lw=0))
        for radio, estilo in ((r, "-"), (config.factor_roi * r, "--"), (config.anillo_interno * r, ":"), (config.anillo_externo * r, ":")):
            eje.add_patch(plt.Circle((cx, cy), radio, fill=False, color="yellow" if estilo != ":" else "cyan", lw=1.2, ls=estilo))
        eje.text(cx, cy, str(indice), color="white", ha="center", va="center", fontsize=12, weight="bold",
                 bbox=dict(boxstyle="round,pad=0.15", fc="black", alpha=0.5, lw=0))
    eje.set_title(titulo + "   (— glóbulo, - - ROI de 1.5 radios, verde: sectores válidos, ··· anillo del control)", fontsize=10)
    eje.axis("off")
    figura.tight_layout()
    Path(ruta_salida).parent.mkdir(parents=True, exist_ok=True)
    figura.savefig(ruta_salida, dpi=70)
    plt.close(figura)


def graficar_recortes_sectores(foto, circulos_refinados, indices, sectores, n_rayos, factor_roi, ruta_salida, titulo):
    """Un recorte por glóbulo (de 2.6 radios de lado) con los sectores válidos en verde y el ROI: para ver a ojo que los
    sectores evitan a los vecinos."""
    imagen = cv2.cvtColor(_leer_imagen(foto), cv2.COLOR_BGR2RGB)
    n = len(circulos_refinados)
    columnas = min(n, 4)
    filas_fig = int(np.ceil(n / columnas))
    figura, ejes = plt.subplots(filas_fig, columnas, figsize=(3.2 * columnas, 3.4 * filas_fig), squeeze=False)
    for eje in ejes.ravel():
        eje.axis("off")
    for eje, refinado, indice in zip(ejes.ravel(), circulos_refinados, indices):
        cx, cy, r = refinado.centro_col_px, refinado.centro_fila_px, refinado.radio_px
        medio = 2.6 * r
        x0, x1 = int(max(cx - medio, 0)), int(min(cx + medio, imagen.shape[1]))
        y0, y1 = int(max(cy - medio, 0)), int(min(cy + medio, imagen.shape[0]))
        eje.imshow(imagen[y0:y1, x0:x1], extent=(x0, x1, y1, y0))
        for angulo in sectores.get(indice, []):
            grados = np.degrees(angulo)
            eje.add_patch(Wedge((cx, cy), factor_roi * r, grados - 180.0 / n_rayos, grados + 180.0 / n_rayos, color="lime", alpha=0.30, lw=0))
        eje.add_patch(plt.Circle((cx, cy), r, fill=False, color="yellow", lw=1.0))
        eje.add_patch(plt.Circle((cx, cy), factor_roi * r, fill=False, color="yellow", lw=1.0, ls="--"))
        eje.set_title(f"{indice}: {len(sectores.get(indice, []))}/{n_rayos} sectores", fontsize=9)
    figura.suptitle(f"{titulo} (gris): sectores válidos en verde, ROI = 1.5 radios", fontsize=10)
    figura.tight_layout(rect=(0, 0, 1, 0.95))
    Path(ruta_salida).parent.mkdir(parents=True, exist_ok=True)
    figura.savefig(ruta_salida, dpi=80)
    plt.close(figura)


def graficar_contraste(pares, resumen, canal, nombre_referencia, nombre_comparado, ruta_salida):
    """Una figura por canal: para cada métrica, los dos valores de cada par unidos por una línea."""
    filas = [f for f in pares if f["canal"] == canal]
    figura, ejes = plt.subplots(1, len(METRICAS_EN_FIGURA), figsize=(4.0 * len(METRICAS_EN_FIGURA), 4.4), sharey=False)
    for eje, nombre in zip(ejes, METRICAS_EN_FIGURA):
        for fila in filas:
            eje.plot([0, 1], [fila[f"{nombre}_referencia"], fila[f"{nombre}_comparado"]], "-", color="0.6", lw=1, zorder=1)
        eje.scatter(np.zeros(len(filas)), [f[f"{nombre}_referencia"] for f in filas], color=COLOR_REFERENCIA, s=36, zorder=2, label=nombre_referencia)
        eje.scatter(np.ones(len(filas)), [f[f"{nombre}_comparado"] for f in filas], color=COLOR_COMPARADO, s=36, zorder=2, marker="s", label=nombre_comparado)
        fila_resumen = next(r for r in resumen if r["canal"] == canal and r["metrica"] == nombre)
        eje.set_xticks([0, 1])
        eje.set_xticklabels([nombre_referencia, nombre_comparado])
        eje.set_xlim(-0.4, 1.4)
        eje.set_ylim(bottom=0)
        eje.set_title(f"{DESCRIPCION_METRICAS[nombre]}\ncociente {fila_resumen['razon_media']:.2f} ± {fila_resumen['error_razon']:.2f}; "
                      f"menos en {nombre_comparado}: {fila_resumen['pares_con_menos_en_comparado']}/{fila_resumen['n_pares']}", fontsize=9)
        eje.grid(axis="y", alpha=0.25)
    figura.suptitle(f"Contraste, canal {canal}: cada línea es el mismo glóbulo en los dos sistemas", fontsize=11)
    figura.tight_layout(rect=(0, 0, 1, 0.93))
    Path(ruta_salida).parent.mkdir(parents=True, exist_ok=True)
    figura.savefig(ruta_salida, dpi=110)
    plt.close(figura)


def ejecutar(sistemas=SISTEMAS, referencia=SISTEMA_REFERENCIA, comparado=SISTEMA_COMPARADO, carpeta_salida=CARPETA_SALIDA,
             ruta_csv_campo=RUTA_CSV_CAMPO, px_por_unidad_csv_campo=PX_POR_UNIDAD_CSV_CAMPO, canales=CANALES):
    """Corre todo y devuelve un dict con las filas por glóbulo, los pares y el resumen."""
    carpeta = Path(carpeta_salida) / SUBCARPETA_SALIDA
    carpeta.mkdir(parents=True, exist_ok=True)
    emparejamiento, circulos_ref, circulos_comp = emparejar_sistemas(sistemas, referencia, comparado, ruta_csv_campo, px_por_unidad_csv_campo)
    pares_de_indices = [(circulos_ref[i].indice, circulos_comp[j].indice) for i, j in emparejamiento.pares]
    print("Pares (referencia, comparado):", pares_de_indices)

    filas, refinados = {}, {}
    for nombre, circulos in ((referencia, circulos_ref), (comparado, circulos_comp)):
        filas[nombre], refinados[nombre], sectores = medir_sistema(sistemas[nombre]["foto_globulos"], circulos, canales)
        sectores_gris = {indice: ang for (indice, canal), ang in sectores.items() if canal == "gris"}
        graficar_roi(sistemas[nombre]["foto_globulos"], refinados[nombre], [c.indice for c in circulos], CONFIG_CONTRASTE,
                     carpeta / f"roi_{nombre}.png", nombre, sectores_gris, CONFIG_PERFILES.n_rayos)
        graficar_recortes_sectores(sistemas[nombre]["foto_globulos"], refinados[nombre], [c.indice for c in circulos], sectores_gris,
                                   CONFIG_PERFILES.n_rayos, CONFIG_CONTRASTE.factor_roi, carpeta / f"recortes_{nombre}.png", nombre)
        avisos = [f for f in filas[nombre] if f["advertencias"]]
        for f in avisos:
            print(f"  ! {nombre}, glóbulo {f['globulo']}, canal {f['canal']}: {f['advertencias']}")
    _escribir_csv(carpeta / "contraste_por_globulo.csv", [{"sistema": n, **f} for n in (referencia, comparado) for f in filas[n]])

    pares, resumen = comparar_contraste(filas[referencia], filas[comparado], pares_de_indices, canales)
    _escribir_csv(carpeta / "contraste_pares.csv", pares)
    _escribir_csv(carpeta / "contraste_resumen.csv", resumen)
    print(f"\n=== {comparado} / {referencia}, mismos glóbulos (cociente < 1: el {comparado} tiene menos) ===")
    for fila in resumen:
        print(f"  {fila['canal']:>4}  {DESCRIPCION_METRICAS[fila['metrica']]:<46} {fila['razon_media']:.2f} ± {fila['error_razon']:.2f} "
              f"(entre {fila['razon_minima']:.2f} y {fila['razon_maxima']:.2f})  menos en {comparado}: "
              f"{fila['pares_con_menos_en_comparado']}/{fila['n_pares']}  p = {fila['p_signo_una_cola']:.3f}")
    for canal in canales:
        graficar_contraste(pares, resumen, canal, referencia, comparado, carpeta / f"contraste_{canal}.png")
    print(f"\nResultados en: {carpeta}")
    return {"filas": filas, "pares": pares, "resumen": resumen}


if __name__ == "__main__":
    ejecutar()

# %%
