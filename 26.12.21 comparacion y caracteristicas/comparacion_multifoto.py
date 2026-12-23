# %%

"""
Comparación del micro construido con el de mesa sobre los mismos glóbulos, con varias fotos de cada sistema.

Qué hace, en orden:
  1. numerar_en_comun(): empareja por posición los círculos de cada foto con los de una foto de referencia, para
     que "glóbulo 7" sea el mismo glóbulo en todas las fotos (no se supone que el orden de los CSV coincida).
     Descarta los círculos de diámetro absurdo (un círculo mal marcado en ImageJ) y avisa.
  2. medir_foto(): por glóbulo, mide los rayos (perfiles_de_borde.py) y resume con la mediana de los rayos válidos:
       resolución = FACTOR_RESOLUCION * sigma del ajuste erf de cada rayo  (en micrómetros con la escala de ESA foto)
       contraste  = Michelson |B| / A de cada rayo  (A = nivel medio del borde, B = amplitud de la erf)
     La dispersión entre rayos (desvío, ddof=1) queda como diagnóstico del valor absoluto: NO entra al coeficiente.
  3. comparar_canal(): para cada glóbulo, los cocientes construido / mesa de TODAS las combinaciones de fotos
     (2 del construido x 3 de la mesa = 6); el valor del glóbulo es la media de esos cocientes y su incertidumbre
     el desvio (ddof=1) de las 6 combinaciones. El coeficiente global es la media de los valores de los glóbulos;
     se informan el desvío entre glóbulos y el mínimo y el máximo de los valores de los glóbulos.
  4. En la tabla del informe, "cuánto peor es el construido" en porcentaje (porcentaje_peor):
       resolución: (cociente - 1) * 100   -> cuánto MÁS ANCHO es el borde del construido (peor resolución = mayor valor)
       contraste:  (1 - cociente) * 100   -> cuánto MENOS contraste tiene el construido
     Son transformaciones lineales del cociente, así que el promedio de los porcentajes es el porcentaje del promedio
     y el mínimo y el máximo son los de los valores de los glóbulos (para el contraste el mínimo sale del cociente máximo).

Sobre las incertidumbres (para no leerlas mal):
  - Las 6 combinaciones usan solo 5 fotos, así que no son independientes: su desvío mide cuánto depende el
    resultado de qué foto se elija (sensibilidad), no es un error estándar.
  - El desvío entre glóbulos mide cuánto varía el cociente de un glóbulo a otro. NO incluye lo que cambia de una foto a
    otra para todos los glóbulos a la vez (otro foco, otra exposición): eso es una incertidumbre común a los 16 y puede
    ser mayor. Por eso también se informa el coeficiente de cada combinación de fotos (coeficientes_por_combinacion) y la
    dispersión de esos 6 números (ResumenCombinaciones).
  - La incertidumbre de la escala (um/px) afecta igual a todos los cocientes de resolución (es sistemática) y se
    informa aparte; el cociente de contraste no depende de la escala.

Sin cámara ni impresora ni módulos del proyecto (categoría "imagen pura" de REGLAS_CODIGO.txt).
Las posiciones están en píxeles de numpy (fila, columna) salvo donde se dice que son de ImageJ (x, y).
"""

from dataclasses import dataclass, field

import numpy as np

from campo_comun import RectanguloImageJ, emparejar_globulos
from circulos_imagej import OFFSET_CENTRO_IMAGEJ_PX
from perfiles_de_borde import ConfigPerfiles
from resolucion_contraste import canal_de_trabajo, medir_globulo


# Resolución = FACTOR_RESOLUCION * d, con d el parámetro de ancho del ajuste I(r) = A + B erf((r - r0) / (sqrt(2) d)).
# Con esa forma d es el sigma de la gaussiana (la LSF) y sqrt(2) d es su semiancho a 1/e. Solo cambia los valores
# absolutos: en un cociente construido / mesa el factor se cancela.
FACTOR_RESOLUCION = float(np.sqrt(2.0))
# Mínimo de rayos válidos para dar un valor de un glóbulo (el mismo que usa resolucion_contraste.medir_globulo).
MIN_RAYOS_VALIDOS = 8
# Un círculo con diámetro más de esta cantidad de veces mayor o menor que la mediana de su foto se da por mal marcado.
FACTOR_DIAMETRO_SOSPECHOSO = 1.5

RESOLUCION = "resolucion"
CONTRASTE = "contraste"
MAGNITUDES = (RESOLUCION, CONTRASTE)


# ============================================================
# NUMERACIÓN COMÚN DE LOS GLÓBULOS
# ============================================================

@dataclass
class NumeracionComun:
    """Qué círculo de cada foto es cada glóbulo.

    circulos: {foto: {numero: CirculoImageJ}}, con el número de la foto de referencia.
    filas: una por (foto, número de la referencia) con el estado y el residuo del emparejamiento (para el CSV).
    predichos: {foto: {numero: (centro_fila_px, centro_col_px, diametro_px)}} de los glóbulos de la referencia que no
        tienen círculo utilizable en esa foto, calculados con el ajuste de semejanza de los demás: dónde buscarlos.
    avisos: frases para imprimir."""
    circulos: dict
    filas: list = field(default_factory=list)
    predichos: dict = field(default_factory=dict)
    avisos: list = field(default_factory=list)


def centros_xy_px(circulos):
    """Array (n, 2) con (x, y) de los centros en coordenadas de borde de píxel (las de ImageJ)."""
    return np.array([[c.centro_col_px + OFFSET_CENTRO_IMAGEJ_PX, c.centro_fila_px + OFFSET_CENTRO_IMAGEJ_PX] for c in circulos],
                    dtype=float).reshape(-1, 2)


def circulos_con_diametro_raro(circulos, factor=FACTOR_DIAMETRO_SOSPECHOSO):
    """Devuelve {indice: motivo} de los círculos cuyo diámetro es más de `factor` veces mayor o menor que la mediana."""
    if not circulos:
        return {}
    mediana = float(np.median([c.diametro_px for c in circulos]))
    return {c.indice: f"diámetro de {c.diametro_px:.0f} px contra una mediana de {mediana:.0f} px en su foto"
            for c in circulos if c.diametro_px > factor * mediana or c.diametro_px < mediana / factor}


def _ajuste_semejanza_complejo(puntos_origen, puntos_destino):
    """Mínimos cuadrados de z_destino = a z_origen + b con z = x + iy. Devuelve (a, b)."""
    z_o, z_d = puntos_origen @ [1, 1j], puntos_destino @ [1, 1j]
    media_o, media_d = z_o.mean(), z_d.mean()
    a = np.vdot(z_o - media_o, z_d - media_d) / np.vdot(z_o - media_o, z_o - media_o)
    return a, media_d - a * media_o


def numerar_en_comun(circulos_por_foto, foto_referencia, rectangulos, formas_px):
    """Numera los círculos de todas las fotos con los números de la foto de referencia y devuelve una NumeracionComun.

    circulos_por_foto: {foto: lista de CirculoImageJ} (de leer_circulos_imagej, ya en píxeles).
    rectangulos: {foto: RectanguloImageJ} con el campo de la foto de referencia dentro de esa foto; si falta (o es None) se
        supone que las dos fotos ven más o menos lo mismo (se usa la foto entera).
    formas_px: {foto: (ancho, alto)} de cada foto en píxeles.
    Un círculo de diámetro raro (ver circulos_con_diametro_raro) no se usa y queda anotado: el glóbulo queda sin medir
    en esa foto."""
    avisos, filas = [], []
    todos_ref = circulos_por_foto[foto_referencia]
    raros_ref = circulos_con_diametro_raro(todos_ref)
    ref = [c for c in todos_ref if c.indice not in raros_ref]
    comunes = {foto_referencia: {c.indice: c for c in ref}}
    predichos = {}
    for indice, motivo in raros_ref.items():
        avisos.append(f"{foto_referencia}: el círculo {indice} no se usa ({motivo}).")
        filas.append({"foto": foto_referencia, "globulo": indice, "indice_en_csv": indice, "residuo_px": "",
                      "estado": f"círculo no usado: {motivo}"})
    for c in ref:
        filas.append({"foto": foto_referencia, "globulo": c.indice, "indice_en_csv": c.indice, "residuo_px": 0.0, "estado": "referencia"})

    for foto, todos in circulos_por_foto.items():
        if foto == foto_referencia:
            continue
        raros = circulos_con_diametro_raro(todos)
        usables = [c for c in todos if c.indice not in raros]
        for indice, motivo in raros.items():
            avisos.append(f"{foto}: el círculo {indice} del CSV no se usa ({motivo}); probablemente quedó mal marcado en ImageJ.")
        ancho_a, alto_a = formas_px[foto]
        rectangulo = rectangulos.get(foto) or RectanguloImageJ(0.0, 0.0, float(ancho_a), float(alto_a))
        emparejamiento = emparejar_globulos(centros_xy_px(usables), centros_xy_px(ref), rectangulo, formas_px[foto_referencia])
        for aviso in emparejamiento.advertencias:
            avisos.append(f"{foto}: {aviso}")

        comunes[foto] = {}
        pares_de_a = {}
        for (i_a, i_b), residuo in zip(emparejamiento.pares, emparejamiento.residuos_b_px):
            numero = ref[i_b].indice
            comunes[foto][numero] = usables[i_a]
            pares_de_a[numero] = (usables[i_a], float(residuo))
            if usables[i_a].indice != numero:
                avisos.append(f"{foto}: el círculo {usables[i_a].indice} del CSV es el glóbulo {numero} (el orden del CSV no coincide con la referencia).")
        for i_a in emparejamiento.sin_par_a:
            avisos.append(f"{foto}: el círculo {usables[i_a].indice} del CSV no coincide en posición con ningún glóbulo de {foto_referencia}.")

        # dónde deberían estar los que faltan (ajuste de semejanza referencia -> foto con los que sí tienen par)
        numeros_con_par = [c.indice for c in ref if c.indice in pares_de_a]
        predichos[foto] = {}
        if len(numeros_con_par) >= 3:
            origen = centros_xy_px([comunes[foto_referencia][n] for n in numeros_con_par])
            destino = centros_xy_px([pares_de_a[n][0] for n in numeros_con_par])
            a, b = _ajuste_semejanza_complejo(origen, destino)
        else:
            a = None
        for c in ref:
            if c.indice in pares_de_a:
                circulo, residuo = pares_de_a[c.indice]
                filas.append({"foto": foto, "globulo": c.indice, "indice_en_csv": circulo.indice, "residuo_px": residuo, "estado": "ok"})
                continue
            filas.append({"foto": foto, "globulo": c.indice, "indice_en_csv": "", "residuo_px": "",
                          "estado": "sin círculo utilizable en esta foto"})
            avisos.append(f"{foto}: el glóbulo {c.indice} no tiene círculo utilizable; queda fuera de las combinaciones con esta foto.")
            if a is not None:
                z = complex(*centros_xy_px([c])[0]) * a + b
                predichos[foto][c.indice] = (z.imag - OFFSET_CENTRO_IMAGEJ_PX, z.real - OFFSET_CENTRO_IMAGEJ_PX, c.diametro_px * abs(a))
                avisos.append(f"    posición esperada en {foto} (x, y de ImageJ): ({z.real:.0f}, {z.imag:.0f}), diámetro unos {c.diametro_px * abs(a):.0f} px.")
    return NumeracionComun(circulos=comunes, filas=filas, predichos=predichos, avisos=avisos)


# ============================================================
# MEDICIÓN POR GLÓBULO
# ============================================================

@dataclass
class MedicionGlobulo:
    """Lo medido en un glóbulo de una foto, en un canal. Los *_px son píxeles de esa foto; los *_um existen si se pasó la escala.

    resolucion_px = FACTOR_RESOLUCION * mediana de los sigma de los rayos válidos; contraste = mediana del Michelson de
    los rayos válidos; disp_* = desvío (ddof=1) entre los rayos válidos. `resultado` es el ResultadoGlobulo completo
    (para graficar los rayos)."""
    numero: int
    n_rayos: int = 0
    n_validos: int = 0
    resolucion_px: float = np.nan
    disp_resolucion_px: float = np.nan
    contraste: float = np.nan
    disp_contraste: float = np.nan
    um_por_px: float | None = None
    advertencia: str = ""
    resultado: object = None

    @property
    def resolucion_um(self):
        return self.resolucion_px * self.um_por_px if self.um_por_px else np.nan

    @property
    def disp_resolucion_um(self):
        return self.disp_resolucion_px * self.um_por_px if self.um_por_px else np.nan

    @property
    def valida(self):
        return bool(np.isfinite(self.resolucion_px) and np.isfinite(self.contraste))


def _desvio(valores):
    """Desvío estándar con ddof=1; nan si hay menos de 2 valores."""
    valores = np.asarray(valores, dtype=float)
    return float(np.std(valores, ddof=1)) if valores.size > 1 else float("nan")


def valores_por_rayo(resultado):
    """Devuelve (resolucion_px, michelson) de cada rayo válido de un ResultadoGlobulo.

    resolución de un rayo = FACTOR_RESOLUCION * sigma de su ajuste; Michelson de un rayo = |B| / A con A = nivel medio y
    B = amplitud de su ajuste."""
    validos = [rayo for rayo in resultado.rayos if rayo.valido]
    resolucion = np.array([FACTOR_RESOLUCION * rayo.ajuste.sigma_px for rayo in validos])
    michelson = np.array([abs(rayo.ajuste.amplitud) / rayo.ajuste.nivel_medio for rayo in validos])
    return resolucion, michelson


def medir_un_globulo(imagen_canal, circulo, numero, config=ConfigPerfiles(), um_por_px=None, min_rayos_validos=MIN_RAYOS_VALIDOS):
    """Mide un glóbulo (imagen 2D de un canal y su CirculoImageJ) y devuelve una MedicionGlobulo; sin valores si no se pudo."""
    try:
        resultado = medir_globulo(imagen_canal, circulo.centro_fila_px, circulo.centro_col_px, circulo.diametro_px / 2.0,
                                  config, um_por_px, min_rayos_validos=min_rayos_validos)
    except ValueError as error:
        return MedicionGlobulo(numero=numero, um_por_px=um_por_px, advertencia=str(error))
    medicion = MedicionGlobulo(numero=numero, n_rayos=resultado.n_rayos, n_validos=resultado.n_validos, um_por_px=um_por_px,
                               advertencia=" | ".join(resultado.advertencias), resultado=resultado)
    if resultado.n_validos >= min_rayos_validos:
        resolucion, michelson = valores_por_rayo(resultado)
        medicion.resolucion_px, medicion.disp_resolucion_px = float(np.median(resolucion)), _desvio(resolucion)
        medicion.contraste, medicion.disp_contraste = float(np.median(michelson)), _desvio(michelson)
    return medicion


def medir_foto(imagen, circulos_comunes, canal, config=ConfigPerfiles(), um_por_px=None, min_rayos_validos=MIN_RAYOS_VALIDOS):
    """Mide todos los glóbulos de una foto en un canal y devuelve {numero: MedicionGlobulo}.

    imagen: la foto (BGR si es de color); circulos_comunes: {numero: CirculoImageJ} (de numerar_en_comun)."""
    imagen_canal = canal_de_trabajo(imagen, canal)
    return {numero: medir_un_globulo(imagen_canal, circulo, numero, config, um_por_px, min_rayos_validos)
            for numero, circulo in sorted(circulos_comunes.items())}


def valores_de_magnitud(mediciones_del_canal, magnitud):
    """De {foto: {numero: MedicionGlobulo}} a {foto: {numero: valor}} de la magnitud pedida (resolución en um, o contraste)."""
    if magnitud not in MAGNITUDES:
        raise ValueError(f"magnitud {magnitud!r} no válida; las opciones son {MAGNITUDES}.")
    return {foto: {numero: (m.resolucion_um if magnitud == RESOLUCION else m.contraste) for numero, m in mediciones.items()}
            for foto, mediciones in mediciones_del_canal.items()}


# ============================================================
# COCIENTES POR GLÓBULO Y GLOBAL
# ============================================================

@dataclass
class CocientesGlobulo:
    """Los cocientes construido / mesa de un glóbulo, uno por combinación de fotos, y su resumen.

    cocientes: {(foto_construido, foto_mesa): valor}; media y desvio (ddof=1; nan si hay menos de 2) son de esos n valores."""
    numero: int
    cocientes: dict
    media: float
    desvio: float
    n: int


@dataclass
class ResumenGlobal:
    """Resumen de un valor por glóbulo: media, desvío entre glóbulos (ddof=1), mínimo y máximo, y controles."""
    n: int
    media: float
    desvio: float
    minimo: float
    globulo_minimo: int
    maximo: float
    globulo_maximo: int
    error_estandar: float      # desvío / raíz(n): solo de referencia, subestima (los glóbulos comparten fotos y foco)
    mediana: float
    media_geometrica: float


def _valor_finito(valor):
    return valor is not None and np.isfinite(valor)


def cocientes_de_un_globulo(valores_construido, valores_mesa):
    """Cocientes construido / mesa de todas las combinaciones de fotos en las que los dos valores existen (y el de la mesa no es 0).

    valores_construido, valores_mesa: {foto: valor} (nan o ausente = sin medición). Devuelve {(foto_c, foto_m): cociente}."""
    cocientes = {}
    for foto_c, valor_c in valores_construido.items():
        for foto_m, valor_m in valores_mesa.items():
            if _valor_finito(valor_c) and _valor_finito(valor_m) and valor_m != 0:
                cocientes[(foto_c, foto_m)] = float(valor_c) / float(valor_m)
    return cocientes


def resumir_globulos(valores_por_globulo):
    """ResumenGlobal de {numero: valor}; ignora los nan. Levanta ValueError si no queda ninguno."""
    pares = [(numero, float(v)) for numero, v in valores_por_globulo.items() if _valor_finito(v)]
    if not pares:
        raise ValueError("no hay ningún glóbulo con valor.")
    numeros = [n for n, _ in pares]
    valores = np.array([v for _, v in pares])
    i_min, i_max = int(np.argmin(valores)), int(np.argmax(valores))
    desvio = _desvio(valores)
    media_geometrica = float(np.exp(np.mean(np.log(valores)))) if np.all(valores > 0) else float("nan")
    return ResumenGlobal(n=len(valores), media=float(valores.mean()), desvio=desvio, minimo=float(valores[i_min]), globulo_minimo=numeros[i_min],
                         maximo=float(valores[i_max]), globulo_maximo=numeros[i_max], error_estandar=desvio / np.sqrt(len(valores)) if len(valores) > 1 else float("nan"),
                         mediana=float(np.median(valores)), media_geometrica=media_geometrica)


def valor_por_sistema(valores_por_foto, fotos, globulos):
    """Valor de cada glóbulo en un sistema: media de sus valores en las fotos de ese sistema donde existe. {numero: valor} (nan si en ninguna)."""
    salida = {}
    for numero in globulos:
        valores = [valores_por_foto[foto].get(numero, np.nan) for foto in fotos]
        valores = [v for v in valores if _valor_finito(v)]
        salida[numero] = float(np.mean(valores)) if valores else float("nan")
    return salida


@dataclass
class CoeficienteCombinacion:
    """El coeficiente construido / mesa que sale de UNA combinación de fotos: media de los cocientes de los glóbulos que tienen
    valor en las dos fotos, y su desvío entre glóbulos (ddof=1)."""
    foto_construido: str
    foto_mesa: str
    n: int
    media: float
    desvio: float


@dataclass
class ResumenCombinaciones:
    """Dispersión del coeficiente global según la combinación de fotos: media, desvío (ddof=1), mínimo y máximo de los
    coeficientes de las combinaciones (cada uno es una CoeficienteCombinacion.media)."""
    n: int
    media: float
    desvio: float
    minimo: float
    combinacion_minima: tuple
    maximo: float
    combinacion_maxima: tuple


@dataclass
class ComparacionMagnitud:
    """Comparación construido / mesa de una magnitud en un canal.

    por_globulo: lista de CocientesGlobulo; global_: ResumenGlobal de las medias de los glóbulos (el coeficiente es global_.media);
    sensibilidad_a_la_foto: mediana de los desvíos de las combinaciones de cada glóbulo (cuánto cambia un glóbulo según la
    foto que se use); construido y mesa: ResumenGlobal del valor absoluto de cada sistema (media de sus fotos por glóbulo);
    por_combinacion: lista de CoeficienteCombinacion (una por par de fotos) y entre_combinaciones: ResumenCombinaciones de sus medias
    (la incertidumbre por la foto elegida, común a todos los glóbulos); media_por_foto: {foto: media del valor absoluto entre glóbulos}."""
    magnitud: str
    por_globulo: list
    global_: ResumenGlobal
    sensibilidad_a_la_foto: float
    construido: ResumenGlobal
    mesa: ResumenGlobal
    por_combinacion: list
    entre_combinaciones: ResumenCombinaciones
    media_por_foto: dict


def coeficientes_por_combinacion(valores_por_foto, fotos_construido, fotos_mesa, globulos):
    """Una CoeficienteCombinacion por cada par (foto del construido, foto de la mesa): la media entre glóbulos de su cociente.

    Sirve para ver cuánto depende el coeficiente de qué fotos se comparan, algo que el desvío entre glóbulos no muestra porque
    la foto afecta a todos los glóbulos a la vez."""
    salida = []
    for foto_c in fotos_construido:
        for foto_m in fotos_mesa:
            cocientes = []
            for numero in globulos:
                cocientes += list(cocientes_de_un_globulo({foto_c: valores_por_foto[foto_c].get(numero, np.nan)},
                                                          {foto_m: valores_por_foto[foto_m].get(numero, np.nan)}).values())
            valores = np.array(cocientes, dtype=float)
            salida.append(CoeficienteCombinacion(foto_c, foto_m, int(valores.size), float(valores.mean()) if valores.size else float("nan"),
                                                 _desvio(valores)))
    return salida


def resumir_combinaciones(coeficientes):
    """ResumenCombinaciones de una lista de CoeficienteCombinacion (ignora las que no tienen valor). ValueError si no queda ninguna."""
    validas = [c for c in coeficientes if _valor_finito(c.media)]
    if not validas:
        raise ValueError("ninguna combinación de fotos tiene coeficiente.")
    medias = np.array([c.media for c in validas])
    i_min, i_max = int(np.argmin(medias)), int(np.argmax(medias))
    return ResumenCombinaciones(n=len(validas), media=float(medias.mean()), desvio=_desvio(medias), minimo=float(medias[i_min]),
                                combinacion_minima=(validas[i_min].foto_construido, validas[i_min].foto_mesa), maximo=float(medias[i_max]),
                                combinacion_maxima=(validas[i_max].foto_construido, validas[i_max].foto_mesa))


def media_por_foto(valores_por_foto, globulos):
    """{foto: media entre glóbulos del valor absoluto en esa foto} (ignora los glóbulos sin valor)."""
    salida = {}
    for foto, valores in valores_por_foto.items():
        finitos = [valores.get(numero, np.nan) for numero in globulos]
        finitos = [v for v in finitos if _valor_finito(v)]
        salida[foto] = float(np.mean(finitos)) if finitos else float("nan")
    return salida


def comparar_magnitud(valores_por_foto, fotos_construido, fotos_mesa, globulos, magnitud):
    """Cocientes construido / mesa de cada glóbulo con todas las combinaciones de fotos, y el resumen global.

    valores_por_foto: {foto: {numero: valor}} (ver valores_de_magnitud). Un glóbulo sin ninguna combinación posible queda fuera
    del resumen global. Levanta ValueError si ningún glóbulo tiene cocientes."""
    por_globulo = []
    for numero in globulos:
        cocientes = cocientes_de_un_globulo({f: valores_por_foto[f].get(numero, np.nan) for f in fotos_construido},
                                            {f: valores_por_foto[f].get(numero, np.nan) for f in fotos_mesa})
        valores = np.array(list(cocientes.values()), dtype=float)
        por_globulo.append(CocientesGlobulo(numero=numero, cocientes=cocientes, media=float(valores.mean()) if valores.size else float("nan"),
                                            desvio=_desvio(valores), n=int(valores.size)))
    resumen = resumir_globulos({c.numero: c.media for c in por_globulo})
    por_combinacion = coeficientes_por_combinacion(valores_por_foto, fotos_construido, fotos_mesa, globulos)
    desvios = [c.desvio for c in por_globulo if np.isfinite(c.desvio)]
    return ComparacionMagnitud(
        magnitud=magnitud, por_globulo=por_globulo, global_=resumen,
        sensibilidad_a_la_foto=float(np.median(desvios)) if desvios else float("nan"),
        construido=resumir_globulos(valor_por_sistema(valores_por_foto, fotos_construido, globulos)),
        mesa=resumir_globulos(valor_por_sistema(valores_por_foto, fotos_mesa, globulos)),
        por_combinacion=por_combinacion, entre_combinaciones=resumir_combinaciones(por_combinacion),
        media_por_foto=media_por_foto({f: valores_por_foto[f] for f in (*fotos_construido, *fotos_mesa)}, globulos))


def error_relativo_escala(error_rel_construido, error_rel_mesa):
    """Error relativo sistemático del cociente de resoluciones por la escala de cada sistema (se suman en cuadratura)."""
    return float(np.hypot(error_rel_construido, error_rel_mesa))


def comparar_canal(mediciones_del_canal, fotos_construido, fotos_mesa, globulos):
    """Compara resolución y contraste de un canal. Devuelve {magnitud: ComparacionMagnitud}.

    mediciones_del_canal: {foto: {numero: MedicionGlobulo}} de medir_foto()."""
    return {magnitud: comparar_magnitud(valores_de_magnitud(mediciones_del_canal, magnitud), fotos_construido, fotos_mesa, globulos, magnitud)
            for magnitud in MAGNITUDES}


# ============================================================
# FILAS PARA LOS CSV
# ============================================================

COLUMNAS_VALORES_POR_FOTO = (
    "canal", "foto", "sistema", "globulo", "n_rayos", "n_validos", "sigma_mediana_px", "resolucion_px", "resolucion_um",
    "disp_rayos_resolucion_um", "contraste_michelson", "disp_rayos_contraste", "um_por_px", "advertencia")

COLUMNAS_COCIENTES_INDIVIDUALES = ("canal", "magnitud", "globulo", "foto_construido", "foto_mesa", "cociente")

COLUMNAS_TABLA_INFORME = (
    "canal", "magnitud", "unidad", "n_globulos", "coeficiente_construido_sobre_mesa", "desvio_entre_globulos", "minimo", "globulo_minimo",
    "maximo", "globulo_maximo", "peor_promedio_pct", "peor_desvio_entre_globulos_pct", "peor_minimo_pct", "globulo_peor_minimo",
    "peor_maximo_pct", "globulo_peor_maximo", "peor_combinacion_minimo_pct", "peor_combinacion_maximo_pct", "coef_combinacion_minimo", "combinacion_minima", "coef_combinacion_maximo", "combinacion_maxima",
    "desvio_entre_combinaciones_de_fotos", "error_sistematico_escala_rel", "valor_construido", "desvio_construido", "valor_mesa",
    "desvio_mesa", "error_estandar_desvio_sobre_raiz_n", "mediana", "media_geometrica", "sensibilidad_a_la_foto")

COLUMNAS_COEFICIENTES_POR_COMBINACION = ("canal", "magnitud", "foto_construido", "foto_mesa", "n_globulos", "coeficiente", "desvio_entre_globulos")

COLUMNAS_RESUMEN_POR_FOTO = (
    "canal", "foto", "sistema", "magnitud", "n_globulos", "media_entre_globulos", "desvio_entre_globulos", "minimo", "maximo",
    "dispersion_tipica_entre_rayos", "min_rayos_validos")


def filas_valores_por_foto(mediciones_por_canal, sistema_de_foto):
    """Una fila por (canal, foto, glóbulo) con lo medido; mediciones_por_canal: {canal: {foto: {numero: MedicionGlobulo}}}."""
    filas = []
    for canal, por_foto in mediciones_por_canal.items():
        for foto, mediciones in por_foto.items():
            for numero, m in sorted(mediciones.items()):
                filas.append({"canal": canal, "foto": foto, "sistema": sistema_de_foto[foto], "globulo": numero, "n_rayos": m.n_rayos,
                              "n_validos": m.n_validos, "sigma_mediana_px": m.resolucion_px / FACTOR_RESOLUCION, "resolucion_px": m.resolucion_px,
                              "resolucion_um": m.resolucion_um, "disp_rayos_resolucion_um": m.disp_resolucion_um,
                              "contraste_michelson": m.contraste, "disp_rayos_contraste": m.disp_contraste,
                              "um_por_px": m.um_por_px if m.um_por_px else "", "advertencia": m.advertencia})
    return filas


def filas_cocientes_individuales(canal, comparaciones):
    """Una fila por (magnitud, glóbulo, combinación de fotos) con el cociente construido / mesa."""
    filas = []
    for magnitud, comparacion in comparaciones.items():
        for c in comparacion.por_globulo:
            for (foto_c, foto_m), cociente in sorted(c.cocientes.items()):
                filas.append({"canal": canal, "magnitud": magnitud, "globulo": c.numero, "foto_construido": foto_c, "foto_mesa": foto_m, "cociente": cociente})
    return filas


def filas_por_globulo(canal, comparaciones, fotos_construido, fotos_mesa):
    """Una fila por (magnitud, glóbulo): las combinaciones de fotos en columnas, su media, su desvío y cuántas hay.

    Devuelve (columnas, filas) porque las columnas dependen de los nombres de las fotos."""
    combinaciones = [(fc, fm) for fc in fotos_construido for fm in fotos_mesa]
    columnas = ["canal", "magnitud", "globulo", "n_cocientes", "media", "desvio_entre_combinaciones"] + [f"{fc} / {fm}" for fc, fm in combinaciones]
    filas = []
    for magnitud, comparacion in comparaciones.items():
        for c in comparacion.por_globulo:
            fila = {"canal": canal, "magnitud": magnitud, "globulo": c.numero, "n_cocientes": c.n, "media": c.media, "desvio_entre_combinaciones": c.desvio}
            fila.update({f"{fc} / {fm}": c.cocientes.get((fc, fm), "") for fc, fm in combinaciones})
            filas.append(fila)
    return columnas, filas


def filas_coeficientes_por_combinacion(canal, comparaciones):
    """Una fila por (magnitud, combinación de fotos) con el coeficiente construido / mesa que sale de ESA combinación."""
    return [{"canal": canal, "magnitud": magnitud, "foto_construido": c.foto_construido, "foto_mesa": c.foto_mesa, "n_globulos": c.n,
             "coeficiente": c.media, "desvio_entre_globulos": c.desvio}
            for magnitud, comparacion in comparaciones.items() for c in comparacion.por_combinacion]


def filas_resumen_por_foto(mediciones_por_canal, sistema_de_foto):
    """Una fila por (canal, foto, magnitud) con el valor absoluto medio entre glóbulos y su dispersión (entre glóbulos y entre rayos)."""
    filas = []
    for canal, por_foto in mediciones_por_canal.items():
        for foto, mediciones in por_foto.items():
            validas = [m for m in mediciones.values() if m.valida]
            if not validas:
                continue
            for magnitud in MAGNITUDES:
                valores = np.array([m.resolucion_um if magnitud == RESOLUCION else m.contraste for m in validas])
                dispersiones = np.array([m.disp_resolucion_um if magnitud == RESOLUCION else m.disp_contraste for m in validas])
                filas.append({"canal": canal, "foto": foto, "sistema": sistema_de_foto[foto], "magnitud": magnitud, "n_globulos": len(validas),
                              "media_entre_globulos": float(valores.mean()), "desvio_entre_globulos": _desvio(valores), "minimo": float(valores.min()),
                              "maximo": float(valores.max()), "dispersion_tipica_entre_rayos": float(np.nanmedian(dispersiones)),
                              "min_rayos_validos": min(m.n_validos for m in validas)})
    return filas


def porcentaje_peor(magnitud, cociente):
    """Porcentaje en que el construido es peor que la mesa, dado el cociente construido / mesa de esa magnitud.

    Resolución (un valor mayor es peor): (cociente - 1) * 100. Contraste (un valor menor es peor): (1 - cociente) * 100.
    Un valor negativo significa que el construido es MEJOR que la mesa."""
    if magnitud == RESOLUCION:
        return 100.0 * (cociente - 1.0)
    if magnitud == CONTRASTE:
        return 100.0 * (1.0 - cociente)
    raise ValueError(f"magnitud desconocida: {magnitud!r}.")


def extremos_porcentaje_peor(magnitud, minimo, globulo_minimo, maximo, globulo_maximo):
    """(pct_min, globulo_pct_min, pct_max, globulo_pct_max): los porcentajes de peor del cociente mínimo y del máximo, ordenados.

    En el contraste el porcentaje baja cuando el cociente sube, así que el mínimo del porcentaje sale del cociente máximo."""
    a = (porcentaje_peor(magnitud, minimo), globulo_minimo)
    b = (porcentaje_peor(magnitud, maximo), globulo_maximo)
    (pct_min, glob_min), (pct_max, glob_max) = sorted([a, b], key=lambda par: par[0])
    return pct_min, glob_min, pct_max, glob_max


def filas_tabla_informe(canal, comparaciones, error_rel_escala):
    """Las filas de la tabla para el informe de un canal: una por magnitud (resolución, contraste)."""
    filas = []
    unidades = {RESOLUCION: "construido / mesa, en um", CONTRASTE: "construido / mesa, Michelson"}
    for magnitud, comparacion in comparaciones.items():
        g = comparacion.global_
        c = comparacion.entre_combinaciones
        pct_min, glob_pct_min, pct_max, glob_pct_max = extremos_porcentaje_peor(magnitud, g.minimo, g.globulo_minimo, g.maximo, g.globulo_maximo)
        pct_comb_min, _, pct_comb_max, _ = extremos_porcentaje_peor(magnitud, c.minimo, "", c.maximo, "")
        filas.append({
            "canal": canal, "magnitud": magnitud, "unidad": unidades[magnitud], "n_globulos": g.n,
            "coeficiente_construido_sobre_mesa": g.media, "desvio_entre_globulos": g.desvio, "minimo": g.minimo, "globulo_minimo": g.globulo_minimo,
            "maximo": g.maximo, "globulo_maximo": g.globulo_maximo,
            "peor_promedio_pct": porcentaje_peor(magnitud, g.media), "peor_desvio_entre_globulos_pct": 100.0 * g.desvio,
            "peor_minimo_pct": pct_min, "globulo_peor_minimo": glob_pct_min, "peor_maximo_pct": pct_max, "globulo_peor_maximo": glob_pct_max,
            "peor_combinacion_minimo_pct": pct_comb_min, "peor_combinacion_maximo_pct": pct_comb_max,
            "coef_combinacion_minimo": comparacion.entre_combinaciones.minimo, "combinacion_minima": " / ".join(comparacion.entre_combinaciones.combinacion_minima),
            "coef_combinacion_maximo": comparacion.entre_combinaciones.maximo, "combinacion_maxima": " / ".join(comparacion.entre_combinaciones.combinacion_maxima),
            "desvio_entre_combinaciones_de_fotos": comparacion.entre_combinaciones.desvio,
            "error_estandar_desvio_sobre_raiz_n": g.error_estandar, "mediana": g.mediana,
            "media_geometrica": g.media_geometrica, "sensibilidad_a_la_foto": comparacion.sensibilidad_a_la_foto,
            "error_sistematico_escala_rel": error_rel_escala if magnitud == RESOLUCION else 0.0,
            "valor_construido": comparacion.construido.media, "desvio_construido": comparacion.construido.desvio,
            "valor_mesa": comparacion.mesa.media, "desvio_mesa": comparacion.mesa.desvio})
    return filas


def texto_tabla_informe(filas_por_canal, canal_principal, comparaciones_por_canal=None):
    """Texto legible de la tabla del informe (el canal principal primero). filas_por_canal: {canal: filas_tabla_informe(...)};
    comparaciones_por_canal: {canal: {magnitud: ComparacionMagnitud}} para agregar el valor absoluto de cada foto (opcional)."""
    canales = [canal_principal] + [c for c in filas_por_canal if c != canal_principal]
    lineas = []
    nombres = {RESOLUCION: "Resolución (raíz(2) * sigma, um)", CONTRASTE: "Contraste (Michelson)"}
    significados = {RESOLUCION: "borde más ancho (peor resolución)", CONTRASTE: "menos contraste"}
    for canal in canales:
        if canal not in filas_por_canal:
            continue
        titulo = f"Canal {canal}" + ("  (principal)" if canal == canal_principal else "")
        lineas += [titulo, "-" * len(titulo)]
        for fila in filas_por_canal[canal]:
            lineas.append(nombres[fila["magnitud"]])
            lineas.append(f"    construido {fila['valor_construido']:.4f} ± {fila['desvio_construido']:.4f}   |   mesa {fila['valor_mesa']:.4f} ± {fila['desvio_mesa']:.4f}"
                          "   (media y desvío entre glóbulos)")
            lineas.append(f"    cociente construido / mesa = {fila['coeficiente_construido_sobre_mesa']:.3f} ± {fila['desvio_entre_globulos']:.3f}"
                          f"   [{fila['minimo']:.3f} (glóbulo {fila['globulo_minimo']}) a {fila['maximo']:.3f} (glóbulo {fila['globulo_maximo']})]   n = {fila['n_globulos']}")
            lineas.append(f"    el construido es PEOR que la mesa en {fila['peor_promedio_pct']:.1f} % ({significados[fila['magnitud']]}), promedio de los glóbulos "
                          f"(desvío entre glóbulos ± {fila['peor_desvio_entre_globulos_pct']:.1f} puntos)")
            lineas.append(f"    rango entre glóbulos: de {fila['peor_minimo_pct']:.1f} % (glóbulo {fila['globulo_peor_minimo']}) a "
                          f"{fila['peor_maximo_pct']:.1f} % (glóbulo {fila['globulo_peor_maximo']}); según la combinación de fotos, de "
                          f"{fila['peor_combinacion_minimo_pct']:.1f} % a {fila['peor_combinacion_maximo_pct']:.1f} %")
            lineas.append(f"    según la combinación de fotos el coeficiente va de {fila['coef_combinacion_minimo']:.3f} ({fila['combinacion_minima']}) a "
                          f"{fila['coef_combinacion_maximo']:.3f} ({fila['combinacion_maxima']}); desvío entre las combinaciones {fila['desvio_entre_combinaciones_de_fotos']:.3f}"
                          " (común a todos los glóbulos: no está dentro del desvío entre glóbulos)")
            if comparaciones_por_canal is not None:
                medias = comparaciones_por_canal[canal][fila["magnitud"]].media_por_foto
                lineas.append("    valor medio por foto: " + ", ".join(f"{foto} {valor:.3f}" for foto, valor in medias.items()))
            lineas.append(f"    controles: mediana {fila['mediana']:.3f}, media geométrica {fila['media_geometrica']:.3f}, desvío/raíz(n) {fila['error_estandar_desvio_sobre_raiz_n']:.3f};"
                          f" sensibilidad a la foto (desvío típico de las combinaciones de un glóbulo) {fila['sensibilidad_a_la_foto']:.3f}")
            if fila["magnitud"] == RESOLUCION:
                lineas.append(f"    error sistemático por la escala (todos los glóbulos a la vez): ± {100 * fila['error_sistematico_escala_rel']:.2f} % del cociente")
        lineas.append("")
    return "\n".join(lineas)


# %%
