# %%

"""
Contraste del micro construido con el ruido de la cámara: rango dinámico, contraste mínimo detectable y CNR de los glóbulos.
Carpeta: 26.11.11 resolucion y contraste          Inicio: 2026-12-09
Objetivo: con 50 fotos de campo en blanco y 50 de campo en negro (mismos ajustes de cámara) y la foto de glóbulos del construido
    con sus círculos de ImageJ, calcular el contraste de tres formas: (1) rango dinámico DR = (blanco - negro) / ruido del negro,
    (2) contraste mínimo detectable C_min = k / DR con k entre 4 y 5, (3) CNR de cada glóbulo = |I_ext - I_int| / sigma.
Enfoque (qué se propone para resolverlo): detalle y justificación en ruido_de_camara.py y contraste_con_ruido.py. Acá:
    (1) ruido temporal por pares de cuadros (EMVA 1288) y curva sigma contra nivel con las dos pilas, por canal; (2) rango dinámico y
    C_min por canal; (3) glóbulos: ajuste de la ERF por rayo (medir_globulo, el mismo de siempre) y CNR con el ruido medido al nivel del
    fondo; (4) CSV, texto y figura en resultados\\contraste_con_ruido. Todo en niveles de gris del ARCHIVO (cámara sin linealizar).
Módulos base que usa: ninguno. Todo es imagen pura (los módulos de esta carpeta no importan nada del proyecto base).
Propuestas para la base (si hay): ninguna por ahora (Franco, 2026-11-11: no agregar nada a la base todavía).
Estado: EN PRUEBA        Resultado: fotos del 2026-11-25 (ver BITACORA).

Archivos: ruido_de_camara.py y contraste_con_ruido.py (funciones), graficos_contraste_con_ruido.py (figura),
    test_contraste_con_ruido.py (pruebas), ESTE (corre todo).

Salidas (en CARPETA_SALIDA):
    resumen_contraste_con_ruido.txt   los números principales y los avisos
    ruido_por_canal.csv               una fila por canal y pila: nivel, ruido por pares y por píxel, deriva, correlación entre vecinos
    rango_dinamico.csv                una fila por canal: DR (cota inferior si el negro no está resuelto), en dB y bits, DR en el blanco, C_min
    curva_ruido.csv                   sigma contra nivel medido en el blanco, y el valor de la recta negro-blanco en el mismo nivel
    contraste_cnr.csv                 una fila por glóbulo y canal con los niveles, el ruido, el CNR y los chequeos
    contraste_con_ruido.png           la figura
"""

import csv
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np

from circulos_imagej import leer_circulos_imagej
from contraste_con_ruido import K_ROSE, REFERENCIAS_DE_RUIDO, contraste_con_ruido, nivel_local, rango_dinamico
from graficos_contraste_con_ruido import graficar_contraste_con_ruido
from perfiles_de_borde import ConfigPerfiles
from resolucion_contraste import canal_de_trabajo, medir_globulo
from ruido_de_camara import N_BINS_CURVA, estadisticos_de_carpeta, modelo_de_dos_puntos, modelo_medido


# ============================================================
# CONFIGURACIÓN (lo que se toca)
# ============================================================

CARPETA_FOTOS = Path(r"C:\BackUp\Facultad\Labo 7\Fotos\26.11.11 en busca de sacar resolucion y contraste")
CARPETA_BLANCO = CARPETA_FOTOS / "ruido campo en blanco"
CARPETA_NEGRO = CARPETA_FOTOS / "ruido campo en negro"
RUTA_FOTO_GLOBULOS = CARPETA_FOTOS / "micro const 2026-11-25_13-08-45 (144.275, 146.725, 27.425).jpg"
RUTA_CSV_CIRCULOS = CARPETA_FOTOS / "circulos generados en ImagJ de los globulos rojos aproximados_muestra_microscopio_construido.csv"
CARPETA_SALIDA = Path(r"C:\BackUp\Facultad\Labo 7\env_labo7\26.11.11 resolucion y contraste\resultados\contraste_con_ruido")
PX_POR_UNIDAD_CSV = 1.0                       # el CSV del construido está en píxeles
CANALES_RUIDO = ("gris", "G", "R", "B")       # canales del ruido y del rango dinámico (el azul casi no tiene contraste entre glóbulo y fondo)
CANALES_GLOBULO = ("gris", "G", "R")          # canales donde se mide el CNR de los glóbulos
REFERENCIA_DE_RUIDO = "fondo"                 # opciones: contraste_con_ruido.REFERENCIAS_DE_RUIDO
CONFIG_PERFILES = ConfigPerfiles(n_rayos=72)
# Informativo (se imprime en el resumen; este código no maneja la cámara): ajustes de las fotos de ruido que dio Franco el 2026-12-08.
# Unidades supuestas (µs y dB). No se verificó que la foto de glóbulos tenga los mismos: cociente_exterior_blanco lo chequea.
AJUSTES_DE_CAMARA_DE_LAS_FOTOS_DE_RUIDO = {"exposure_us": 49948, "gain_db": 25.0145, "whitebal": (66.22236, 61.43028, 60.206)}


# ============================================================
# PROCESAMIENTO
# ============================================================

def medir_ruido(carpeta_blanco=CARPETA_BLANCO, carpeta_negro=CARPETA_NEGRO, canales=CANALES_RUIDO, canales_modelo=CANALES_GLOBULO,
                k_rose=K_ROSE, n_bins=N_BINS_CURVA):
    """Estadísticos de las dos pilas, rango dinámico por canal y, en canales_modelo, los dos modelos de ruido contra nivel.

    Devuelve un dict con "blanco" y "negro" ({canal: EstadisticosDePila}), "rangos" ({canal: RangoDinamico}) y
    "modelos" ({canal: (modelo_medido, modelo_de_dos_puntos)}).
    """
    blanco = estadisticos_de_carpeta(carpeta_blanco, canales)
    negro = estadisticos_de_carpeta(carpeta_negro, canales)
    print(f"{blanco[canales[0]].n_cuadros} cuadros en blanco y {negro[canales[0]].n_cuadros} en negro")
    rangos = {canal: rango_dinamico(blanco[canal], negro[canal], k_rose) for canal in canales}
    modelos = {canal: (modelo_medido(blanco[canal], n_bins),
                       modelo_de_dos_puntos(negro[canal].nivel_medio, negro[canal].varianza_por_pares,
                                            blanco[canal].nivel_medio, blanco[canal].varianza_por_pares))
               for canal in canales_modelo}
    return {"blanco": blanco, "negro": negro, "rangos": rangos, "modelos": modelos}


def medir_globulos(ruta_foto, circulos, modelos, estadisticos_blanco, canales=CANALES_GLOBULO, referencia=REFERENCIA_DE_RUIDO,
                   config_perfiles=CONFIG_PERFILES):
    """Mide cada glóbulo en cada canal (ajuste de la ERF por rayo) y su CNR. Devuelve una lista de dicts, uno por glóbulo y canal."""
    imagen = cv2.imread(str(ruta_foto), cv2.IMREAD_COLOR)
    if imagen is None:
        raise FileNotFoundError(f"no se pudo leer la foto: {ruta_foto}")
    filas = []
    for canal in canales:
        plano = canal_de_trabajo(imagen, canal)
        medido, dos_puntos = modelos[canal]
        for circulo in circulos:
            resultado = medir_globulo(plano, circulo.centro_fila_px, circulo.centro_col_px, circulo.diametro_px / 2.0, config_perfiles)
            contraste = contraste_con_ruido(resultado, medido, dos_puntos, referencia)
            c = resultado.circulo
            blanco_local = nivel_local(estadisticos_blanco[canal].media_temporal, c.centro_fila_px, c.centro_col_px, c.radio_px)
            filas.append({
                "canal": canal, "globulo": circulo.indice, "columna_px": c.centro_col_px, "fila_px": c.centro_fila_px, "radio_px": c.radio_px,
                "rayos_validos": contraste.n_rayos_validos, "nivel_exterior": contraste.nivel_exterior, "nivel_interior": contraste.nivel_interior,
                "diferencia": contraste.diferencia, "nivel_blanco_en_el_globulo": blanco_local,
                "cociente_exterior_blanco": contraste.nivel_exterior / blanco_local,
                "sigma_exterior": contraste.sigma_exterior, "sigma_interior": contraste.sigma_interior,
                "sigma_de_referencia": contraste.sigma_de_referencia, "cnr": contraste.cnr, "cnr_std": contraste.cnr_std,
                "cnr_dos_puntos": contraste.cnr_modelo_alternativo, "cnr_interior_de_pixeles": contraste.cnr_interior_de_pixeles,
                "rms_residuo_ajuste": contraste.rms_residuo_mediano,
                "cociente_residuo_sigma": contraste.rms_residuo_mediano / contraste.sigma_exterior if contraste.sigma_exterior else np.nan,
                "advertencias": "; ".join(contraste.advertencias)})
    return filas


# ============================================================
# SALIDAS
# ============================================================

def _escribir_csv(ruta, columnas, filas):
    with open(ruta, "w", newline="", encoding="utf-8") as f:
        escritor = csv.DictWriter(f, fieldnames=columnas)
        escritor.writeheader()
        escritor.writerows(filas)


def _filas_de_ruido(medidas):
    filas = []
    for pila in ("blanco", "negro"):
        for canal, e in medidas[pila].items():
            filas.append({"canal": canal, "pila": pila, "n_cuadros": e.n_cuadros, "n_pares": e.n_pares, "nivel_medio": e.nivel_medio,
                          "sigma_por_pares": e.sigma_por_pares, "varianza_por_pares_std": e.varianza_por_pares_std,
                          "sigma_por_pixel": e.sigma_por_pixel, "deriva_de_cuadros": e.deriva_de_cuadros,
                          "correlacion_horizontal": e.correlacion_horizontal, "correlacion_vertical": e.correlacion_vertical,
                          "fraccion_en_maximo": e.fraccion_en_maximo, "fraccion_en_cero": e.fraccion_en_cero,
                          "fraccion_sin_varianza": e.fraccion_sin_varianza})
    return filas


def _filas_de_rango(rangos):
    filas = []
    for canal, r in rangos.items():
        fila = {"canal": canal}
        for clave, valor in asdict(r).items():
            if isinstance(valor, tuple):
                for k, v in zip(r.k_rose, valor):
                    fila[f"{clave}_k{k:g}"] = v
            elif clave != "k_rose":
                fila[clave] = valor
        filas.append(fila)
    return filas


def _filas_de_curva(modelos):
    filas = []
    for canal, (medido, dos_puntos) in modelos.items():
        for nivel, varianza, n in zip(medido.niveles, medido.varianzas, medido.n_pixeles):
            filas.append({"canal": canal, "nivel": nivel, "sigma_medido": np.sqrt(varianza), "n_pixeles": int(n),
                          "sigma_recta_negro_blanco": float(dos_puntos.sigma(nivel))})
    return filas


def _resumen_de_texto(medidas, filas, referencia, k_rose=K_ROSE):
    blanco, negro, rangos, modelos = medidas["blanco"], medidas["negro"], medidas["rangos"], medidas["modelos"]
    lineas = [f"Contraste con el ruido de la cámara (niveles de gris del archivo JPEG, sin linealizar); {blanco['gris'].n_cuadros} cuadros en blanco y "
              f"{negro['gris'].n_cuadros} en negro",
              f"  ajustes de cámara de las fotos de ruido (dados por Franco, unidades supuestas): {AJUSTES_DE_CAMARA_DE_LAS_FOTOS_DE_RUIDO}", ""]
    lineas.append("1. Rango dinámico DR = (blanco - negro) / sigma del negro")
    for canal, r in rangos.items():
        aviso = "" if r.negro_resuelto else "   <- negro sin ruido resuelto: sigma del negro = piso de cuantización, DR es COTA INFERIOR"
        lineas.append(f"  {canal:5s} blanco {r.nivel_blanco:6.1f}, negro {r.nivel_negro:5.2f}; sigma del negro medido {r.sigma_negro_medido:.3f} (usado {r.sigma_negro_usado:.3f}) "
                      f"-> DR >= {r.dr:.0f} = {r.dr_db:.1f} dB = {r.dr_bits:.1f} bits (con el sigma medido, sin piso: {r.dr_con_sigma_medido:.0f}){aviso}")
    lineas.append("  El mismo rango sobre el ruido AL NIVEL DEL BLANCO (el que compite con una diferencia de niveles en una foto):")
    for canal, r in rangos.items():
        lineas.append(f"  {canal:5s} sigma del blanco {r.sigma_blanco:.2f} -> {r.dr_en_blanco:.1f} = {r.dr_en_blanco_db:.1f} dB")
    lineas += ["", "2. Contraste mínimo detectable C_min = k / DR (fracción del rango de señal; k entre 4 y 5, criterio de Rose)"]
    for canal, r in rangos.items():
        con_dr = ", ".join(f"k={k:g}: {100 * c:.2f} %" for k, c in zip(r.k_rose, r.c_min_dr))
        en_blanco = ", ".join(f"k={k:g}: {100 * c:.1f} % ({n:.1f} niveles)" for k, c, n in zip(r.k_rose, r.c_min_dr_en_blanco, r.c_min_niveles_en_blanco))
        lineas.append(f"  {canal:5s} con DR (cota): {con_dr}   |   con el ruido del blanco: {en_blanco}")
    lineas += ["", "Ruido temporal (método de pares, EMVA 1288) y correlación entre píxeles vecinos"]
    for canal in blanco:
        b, n = blanco[canal], negro[canal]
        lineas.append(f"  {canal:5s} blanco sigma {b.sigma_por_pares:.2f} (por píxel {b.sigma_por_pixel:.2f}; desvío entre pares {b.varianza_por_pares_std / (2 * b.sigma_por_pares):.3f}), "
                      f"correlación a 1 px h {b.correlacion_horizontal:+.2f} v {b.correlacion_vertical:+.2f}; en 255: {100 * b.fraccion_en_maximo:.4f} %   |   "
                      f"negro sigma {n.sigma_por_pares:.3f}, píxeles sin ninguna variación {100 * n.fraccion_sin_varianza:.0f} %, en 0: {100 * n.fraccion_en_cero:.1f} %")
    lineas += ["", "Ruido contra nivel (curva medida en el blanco contra la recta de sigma^2 entre negro y blanco)"]
    for canal, (medido, dos_puntos) in modelos.items():
        sigma_m = np.sqrt(medido.varianzas)
        cociente = sigma_m / dos_puntos.sigma(medido.niveles)
        lineas.append(f"  {canal:5s} medido: sigma {sigma_m[0]:.2f} en el nivel {medido.niveles[0]:.0f} y {sigma_m[-1]:.2f} en el {medido.niveles[-1]:.0f}; "
                      f"la recta negro-blanco da en esos niveles {dos_puntos.sigma(medido.niveles[0]):.2f} y {dos_puntos.sigma(medido.niveles[-1]):.2f} "
                      f"(medido / recta: {cociente.min():.2f} a {cociente.max():.2f})")
    lineas += ["", f"3. CNR de los glóbulos = |I_ext - I_int| / sigma (referencia de ruido: {referencia!r}; ruido del modelo medido en el blanco)"]
    for canal in modelos:
        f = [x for x in filas if x["canal"] == canal and np.isfinite(x["cnr"])]
        if not f:
            lineas.append(f"  {canal:5s} ningún glóbulo con rayos suficientes")
            continue
        cnr = np.array([x["cnr"] for x in f])
        lineas.append(f"  {canal:5s} {len(f)} glóbulos: CNR mediana {np.median(cnr):.1f} (de {cnr.min():.1f} a {cnr.max():.1f}); "
                      f"I_ext mediana {np.median([x['nivel_exterior'] for x in f]):.0f}, I_int {np.median([x['nivel_interior'] for x in f]):.0f}; "
                      f"con la recta negro-blanco: {np.median([x['cnr_dos_puntos'] for x in f]):.1f}; interior por píxeles: {np.median([x['cnr_interior_de_pixeles'] for x in f]):.1f}; "
                      f"menor CNR / criterio de Rose (k={k_rose[-1]:g}): {cnr.min() / k_rose[-1]:.1f}")
    lineas += ["", "Chequeos de consistencia (por canal, mediana entre glóbulos)"]
    for canal in modelos:
        f = [x for x in filas if x["canal"] == canal and np.isfinite(x["cnr"])]
        if f:
            lineas.append(f"  {canal:5s} nivel del fondo del glóbulo / nivel del blanco en el mismo lugar = {np.median([x['cociente_exterior_blanco'] for x in f]):.3f} "
                          f"(de {min(x['cociente_exterior_blanco'] for x in f):.3f} a {max(x['cociente_exterior_blanco'] for x in f):.3f}; 1 si la luz y la exposición fueron las mismas); "
                          f"residuo del ajuste / sigma del fondo = {np.median([x['cociente_residuo_sigma'] for x in f]):.2f}")
    fuera = [x for x in filas if x["advertencias"]]
    if fuera:
        lineas += ["", f"Avisos ({len(fuera)} glóbulos-canal): " + "; ".join(sorted({a for x in fuera for a in x['advertencias'].split('; ')}))[:900]]
    return lineas


def ejecutar(carpeta_blanco=CARPETA_BLANCO, carpeta_negro=CARPETA_NEGRO, ruta_foto=RUTA_FOTO_GLOBULOS, ruta_csv=RUTA_CSV_CIRCULOS,
             carpeta_salida=CARPETA_SALIDA, px_por_unidad_csv=PX_POR_UNIDAD_CSV, canales_ruido=CANALES_RUIDO, canales_globulo=CANALES_GLOBULO,
             referencia=REFERENCIA_DE_RUIDO, k_rose=K_ROSE, n_bins=N_BINS_CURVA, config_perfiles=CONFIG_PERFILES):
    """Corre todo el flujo, guarda CSV, texto y figura en carpeta_salida y devuelve un dict con las medidas y las filas de glóbulos."""
    if referencia not in REFERENCIAS_DE_RUIDO:
        raise ValueError(f"referencia {referencia!r} no válida; las opciones son {REFERENCIAS_DE_RUIDO}.")
    carpeta_salida = Path(carpeta_salida)
    carpeta_salida.mkdir(parents=True, exist_ok=True)

    # --- 1 y 2. ruido, rango dinámico y modelos de ruido contra nivel ---
    medidas = medir_ruido(carpeta_blanco, carpeta_negro, canales_ruido, canales_globulo, k_rose, n_bins)

    # --- 3. glóbulos ---
    circulos = leer_circulos_imagej(ruta_csv, px_por_unidad_csv)
    print(f"{len(circulos)} glóbulos en {Path(ruta_foto).name}")
    filas = medir_globulos(ruta_foto, circulos, medidas["modelos"], medidas["blanco"], canales_globulo, referencia, config_perfiles)

    # --- 4. texto, tablas y figura ---
    lineas = _resumen_de_texto(medidas, filas, referencia, k_rose)
    print("\n".join(lineas))
    (carpeta_salida / "resumen_contraste_con_ruido.txt").write_text("\n".join(lineas) + "\n", encoding="utf-8")
    for nombre, tabla in (("ruido_por_canal.csv", _filas_de_ruido(medidas)), ("rango_dinamico.csv", _filas_de_rango(medidas["rangos"])),
                          ("curva_ruido.csv", _filas_de_curva(medidas["modelos"])), ("contraste_cnr.csv", filas)):
        _escribir_csv(carpeta_salida / nombre, list(tabla[0]), tabla)
    graficar_contraste_con_ruido({c: m[0] for c, m in medidas["modelos"].items()}, {c: m[1] for c, m in medidas["modelos"].items()},
                                 {c: medidas["negro"][c] for c in medidas["modelos"]}, filas, carpeta_salida / "contraste_con_ruido.png", k_rose[-1],
                                 titulo_b=f"CNR de cada glóbulo (σ al nivel {'del fondo' if referencia == 'fondo' else referencia})")
    print(f"\nResultados en: {carpeta_salida}")
    return {"medidas": medidas, "filas": filas}


# %%

if __name__ == "__main__":
    ejecutar()


# %%
