# %%

"""
Resolución axial del micro construido a partir del barrido en z (ancho del borde de los glóbulos contra z).
Carpeta: 26.11.11 resolucion y contraste          Inicio: 2026-12-08
Objetivo: con las fotos del barrido en z (x e y fijos; el z de cada una va en el nombre) y los glóbulos marcados en ImageJ en la
    foto más enfocada, dar k (px de ancho de borde por um de desenfoque), la apertura numérica efectiva, el foco de cada glóbulo
    (z0_i), el ancho en el mejor foco (sigma0) y la profundidad de campo con su intervalo (bootstrap sobre glóbulos).
Enfoque (qué se propone para resolverlo): detalle y justificación en resolucion_axial.py. Acá: (1) el ancho por ERF y el círculo refinado de
    cada glóbulo en la foto de referencia (medir_globulo); (2) el desenfoque relativo de cada otro cuadro contra la referencia en un
    recorte alrededor de cada glóbulo (se supone que los glóbulos no se corren en el plano entre cuadros: se avisa con la correlación de
    fase global); (3) ajuste lineal de sigma_rel^2 contra z; (4) CSV, texto y figura en resultados\\resolucion_axial.
Módulos base que usa: ninguno. Todo es imagen pura (los módulos de esta carpeta no importan nada del proyecto).
Propuestas para la base (si hay): ninguna por ahora (Franco, 2026-11-11: no agregar nada a la base todavía).
Estado: EN PRUEBA        Resultado: barrido del 2026-11-25 (7 cuadros, z = 27.4175 a 27.4325, paso 2.5 um); ver BITACORA.

Archivos: resolucion_axial.py (funciones), graficos_resolucion_axial.py (figura), test_resolucion_axial.py (pruebas), ESTE (corre todo).
"""

import csv
import re
from pathlib import Path

import cv2
import numpy as np

from circulos_imagej import leer_circulos_imagej
from graficos_resolucion_axial import graficar_resolucion_axial
from perfiles_de_borde import ConfigPerfiles
from resolucion_axial import (
    SIGMAS_BUSQUEDA_PX,
    ajustar_ancho_contra_z,
    apertura_numerica_efectiva,
    desenfoque_relativo,
    intervalo_por_bootstrap,
    profundidad_de_campo_um,
    recorte_del_globulo,
    sigma0_por_globulo,
)
from resolucion_contraste import canal_de_trabajo, medir_globulo


# ============================================================
# CONFIGURACIÓN (lo que se toca)
# ============================================================

CARPETA_BARRIDO = Path(r"C:\BackUp\Facultad\Labo 7\Fotos\26.11.11 en busca de sacar resolucion y contraste\Resolucion axial")
RUTA_CSV_CIRCULOS = Path(r"C:\BackUp\Facultad\Labo 7\Fotos\26.11.11 en busca de sacar resolucion y contraste"
                         r"\circulos generados en ImagJ de los globulos rojos aproximados_muestra_microscopio_construido.csv")
CARPETA_SALIDA = Path(r"C:\BackUp\Facultad\Labo 7\env_labo7\26.11.11 resolucion y contraste\resultados\resolucion_axial")
Z_REFERENCIA_MM = 27.425            # el cuadro más enfocado, el de los glóbulos marcados
UM_POR_PX = 0.04287                 # escala del construido (grilla del 2026-11-17, 2592 x 1944)
PX_POR_UNIDAD_CSV = 1.0             # el CSV del construido está en píxeles
CANAL = "gris"                      # opciones: ver resolucion_contraste.CANALES
MODO_AJUSTE = "celda"               # "celda" (foco propio por glóbulo), "plano" (el foco cambia linealmente en el campo) o "comun"
N_REMUESTRAS = 1000
CONFIG_PERFILES = ConfigPerfiles(n_rayos=72)
PATRON_NOMBRE = re.compile(r"\(([\d.]+), ([\d.]+), ([\d.]+)\)")      # "(x, y, z)" en el nombre de la foto, en mm
TOLERANCIA_Z_MM = 1e-6


# ============================================================
# PROCESAMIENTO
# ============================================================

def leer_barrido(carpeta, canal=CANAL):
    """Lee las fotos .jpg de la carpeta con "(x, y, z)" en el nombre. Devuelve {z_mm: imagen 2D float32 del canal}, ordenado por z."""
    cuadros = {}
    for ruta in sorted(Path(carpeta).glob("*.jpg")):
        coincidencia = PATRON_NOMBRE.search(ruta.name)
        if coincidencia is None:
            continue
        imagen = cv2.imread(str(ruta), cv2.IMREAD_COLOR)
        if imagen is None:
            raise FileNotFoundError(f"no se pudo leer la imagen: {ruta}")
        cuadros[float(coincidencia.group(3))] = canal_de_trabajo(imagen, canal).astype(np.float32)
    if not cuadros:
        raise FileNotFoundError(f"no hay fotos con (x, y, z) en el nombre en {carpeta}")
    return dict(sorted(cuadros.items()))


def _escribir_csv(ruta, columnas, filas):
    with open(ruta, "w", newline="", encoding="utf-8") as f:
        escritor = csv.DictWriter(f, fieldnames=columnas, extrasaction="ignore")
        escritor.writeheader()
        escritor.writerows(filas)


def ejecutar(carpeta_barrido=CARPETA_BARRIDO, ruta_csv=RUTA_CSV_CIRCULOS, carpeta_salida=CARPETA_SALIDA, z_referencia_mm=Z_REFERENCIA_MM,
             um_por_px=UM_POR_PX, px_por_unidad_csv=PX_POR_UNIDAD_CSV, canal=CANAL, modo=MODO_AJUSTE, n_remuestras=N_REMUESTRAS,
             config_perfiles=CONFIG_PERFILES, sigmas_px=SIGMAS_BUSQUEDA_PX):
    """Corre todo el flujo, guarda CSV, texto y figura en carpeta_salida y devuelve un dict con el ajuste, los intervalos y las tablas."""
    carpeta_salida = Path(carpeta_salida)
    carpeta_salida.mkdir(parents=True, exist_ok=True)
    cuadros = leer_barrido(carpeta_barrido, canal)
    z_ref = next((z for z in cuadros if abs(z - z_referencia_mm) < TOLERANCIA_Z_MM), None)
    if z_ref is None:
        raise ValueError(f"no hay un cuadro con z = {z_referencia_mm} mm; hay {list(cuadros)}.")
    referencia = cuadros[z_ref]
    otros = {z: imagen for z, imagen in cuadros.items() if z != z_ref}
    desplazamientos_um = np.array([(z - z_ref) * 1000.0 for z in otros])
    print(f"{len(cuadros)} cuadros, z de {min(cuadros)} a {max(cuadros)} mm, referencia z = {z_ref} mm; D = {[round(float(D), 3) for D in desplazamientos_um]} um")

    # --- 1. glóbulos en la referencia: círculo refinado y ancho por ERF ---
    circulos = leer_circulos_imagej(ruta_csv, px_por_unidad_csv)
    medidos = []
    for circulo in circulos:
        resultado = medir_globulo(referencia, circulo.centro_fila_px, circulo.centro_col_px, circulo.diametro_px / 2.0,
                                  config_perfiles, um_por_px)
        medidos.append(resultado)
        print(f"  glóbulo {circulo.indice}: radio {resultado.circulo.radio_px:.1f} px, sigma en la referencia "
              f"{resultado.sigma_mediana_px:.1f} px ({resultado.n_validos}/{resultado.n_rayos} rayos)")
    sigma_ref_px = np.array([m.sigma_mediana_px for m in medidos])
    posiciones_px = [(m.circulo.centro_col_px, m.circulo.centro_fila_px) for m in medidos]
    alto, ancho = referencia.shape
    posiciones_norm = np.array([[2.0 * c / ancho - 1.0, 2.0 * f / alto - 1.0] for c, f in posiciones_px])

    # --- 2. desenfoque relativo de cada cuadro en el recorte de cada glóbulo ---
    recortes = {i: recorte_del_globulo(m.circulo.centro_fila_px, m.circulo.centro_col_px, m.circulo.radio_px, referencia.shape)
                for i, m in enumerate(medidos)}
    desenfoques = desenfoque_relativo(referencia, otros, recortes, sigmas_px)
    sigma_rel_px = np.full((len(medidos), len(otros)), np.nan)
    for i in range(len(medidos)):
        for j, z in enumerate(otros):
            sigma, en_el_borde = desenfoques[(i, z)]
            if not en_el_borde:
                sigma_rel_px[i, j] = sigma
    descartados = int(np.isnan(sigma_rel_px).sum())
    if descartados:
        print(f"  {descartados} de {sigma_rel_px.size} medidas se descartan por caer en el borde de la grilla de sigmas (hasta {np.max(sigmas_px):.0f} px)")

    # chequeo: corrimiento global entre cuadros (los glóbulos no deberían moverse en el plano)
    ventana = cv2.createHanningWindow((ancho, alto), cv2.CV_32F)
    pasa_altos = lambda a: a - cv2.GaussianBlur(a, (0, 0), 30)
    corrimientos = {z: cv2.phaseCorrelate(pasa_altos(referencia), pasa_altos(imagen), ventana)[0] for z, imagen in otros.items()}
    peor = max(float(np.hypot(*c)) for c in corrimientos.values())
    print(f"  corrimiento global máximo entre cuadros: {peor:.2f} px (si fuera de varios px habría que seguir cada glóbulo)")

    # --- 3. ajuste, sigma0 y profundidad de campo ---
    ajuste = ajustar_ancho_contra_z(desplazamientos_um, sigma_rel_px, posiciones_norm, modo)
    sigma0_px = sigma0_por_globulo(sigma_ref_px, ajuste.k_px_por_um, ajuste.desfases_um)
    campos_um = profundidad_de_campo_um(sigma0_px, ajuste.k_px_por_um)
    intervalos = intervalo_por_bootstrap(desplazamientos_um, sigma_rel_px, sigma_ref_px, posiciones_norm, modo, n_remuestras)
    comparaciones = {m: ajustar_ancho_contra_z(desplazamientos_um, sigma_rel_px, posiciones_norm, m).k_px_por_um for m in ("comun", "plano", "celda")}

    k_bajo, _, k_alto = intervalos["k_px_por_um"]
    s_bajo, s_med, s_alto = intervalos["sigma0_px"]
    c_bajo, c_med, c_alto = intervalos["profundidad_de_campo_um"]
    lineas = [
        f"Resolución axial, canal {canal}, referencia z = {z_ref} mm, {len(medidos)} glóbulos, ajuste '{modo}' ({ajuste.n_puntos} puntos, {ajuste.n_parametros} parámetros)",
        f"  k = {ajuste.k_px_por_um:.2f} px/um [{k_bajo:.2f}, {k_alto:.2f}]   (con la escala de {um_por_px} um/px: {ajuste.k_px_por_um * um_por_px:.3f} um/um)",
        f"  NA efectiva = 2k = {apertura_numerica_efectiva(ajuste.k_px_por_um, um_por_px):.2f} [{apertura_numerica_efectiva(k_bajo, um_por_px):.2f}, "
        f"{apertura_numerica_efectiva(k_alto, um_por_px):.2f}]   (comparar con la NA grabada en el objetivo)",
        f"  sigma0 (mediana entre glóbulos) = {s_med:.1f} px = {s_med * um_por_px:.2f} um [{s_bajo * um_por_px:.2f}, {s_alto * um_por_px:.2f}]; incluye el borde propio del glóbulo",
        f"  profundidad de campo (sigma <= raiz(2) sigma0 = 2 sigma0 / k) = {c_med:.2f} um [{c_bajo:.2f}, {c_alto:.2f}]",
        f"  otros criterios con la misma sigma0 y k (sigma <= c sigma0): c=1.2 -> {profundidad_de_campo_um(s_med, ajuste.k_px_por_um, 1.2):.2f} um; "
        f"c=2 -> {profundidad_de_campo_um(s_med, ajuste.k_px_por_um, 2.0):.2f} um",
        f"  residuo RMS de sigma_rel: {ajuste.residuo_rms_px:.1f} px; k según el modo de foco: " + ", ".join(f"{m} {k:.2f}" for m, k in comparaciones.items()),
        f"  desfase de foco entre glóbulos (z0_i - z_ref): de {np.nanmin(ajuste.desfases_um):+.2f} a {np.nanmax(ajuste.desfases_um):+.2f} um",
    ]
    print("\n".join(lineas))
    (carpeta_salida / "resumen_axial.txt").write_text("\n".join(lineas) + "\n", encoding="utf-8")

    # --- 4. tablas y figura ---
    filas = []
    for i, (circulo, medido) in enumerate(zip(circulos, medidos)):
        fila = {"globulo": circulo.indice, "columna_px": posiciones_px[i][0], "fila_px": posiciones_px[i][1], "radio_px": medido.circulo.radio_px,
                "rayos_validos": medido.n_validos, "sigma_ref_px": sigma_ref_px[i], "desfase_um": ajuste.desfases_um[i], "sigma0_px": sigma0_px[i],
                "sigma0_um": sigma0_px[i] * um_por_px, "profundidad_de_campo_um": campos_um[i]}
        for j, D in enumerate(desplazamientos_um):
            fila[f"sigma_rel_px_D{D:+.1f}um"] = sigma_rel_px[i, j]
        filas.append(fila)
    columnas = list(filas[0].keys())
    _escribir_csv(carpeta_salida / "globulos_axial.csv", columnas, filas)
    graficar_resolucion_axial(desplazamientos_um, sigma_rel_px, sigma_ref_px, ajuste.desfases_um, sigma0_px, ajuste.k_px_por_um,
                              posiciones_px, referencia.shape, carpeta_salida / "resolucion_axial.png", um_por_px)
    print(f"\nResultados en: {carpeta_salida}")
    return {"ajuste": ajuste, "intervalos": intervalos, "sigma0_px": sigma0_px, "sigma_rel_px": sigma_rel_px, "sigma_ref_px": sigma_ref_px,
            "desplazamientos_um": desplazamientos_um, "filas": filas}


# %%

if __name__ == "__main__":
    ejecutar()


# %%
