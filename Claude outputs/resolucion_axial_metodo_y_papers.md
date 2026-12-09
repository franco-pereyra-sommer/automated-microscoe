# Resolución axial: método por pasos y respaldo bibliográfico

El método axial combina tres ideas que ya existen por separado: medir el desenfoque como el ensanchamiento de una PSF gaussiana (depth from defocus), ajustar el ancho al cuadrado contra la posición z (la forma que se usa para caracterizar haces láser y para calibrar PSF en microscopía de localización), y estimar incertidumbres remuestreando por grupos. Lo que es mío es cómo las pegué: un solo k para todos los glóbulos, un desfase de foco propio para cada uno, y un ajuste lineal cerrado sobre el desenfoque relativo. No encontré un paper que haga exactamente esta combinación, lo cual no prueba que no exista.

## Convenciones

- **Yo**: lo que construí yo para este proyecto, sin un paper que lo haga así.
- **Paper**: lo que dice cada trabajo, según lo que pude leer. Después de cada cita va "(not read in full)" cuando solo vi el resumen o un fragmento.
- z_ref = 27.425 mm es el cuadro mejor enfocado; D = z − z_ref (en µm); σ es el ancho gaussiano del borde del glóbulo en píxeles, por eje.

## Pasos del método

### Paso 0: σ del glóbulo en el foco

Es el mismo cálculo de la resolución lateral: ajuste ERF por rayo sobre el cuadro de referencia, mediana de los rayos válidos. No cambió, así que no lo vuelvo a explicar. Da σ_ref,i para cada glóbulo i.

### Paso 1: el desenfoque como ensanchamiento gaussiano

**Yo**: supongo que el desenfoque se comporta como una convolución gaussiana, de modo que el σ del borde crece al alejarse del foco. Es un modelo de trabajo y lo controlo con el residuo del ajuste global (5.1 px RMS en σ_rel).

**Paper**: [Pentland 1985](https://ijcai.org/proceedings/1985/0199.pdf) modela la PSF como gaussiana 2D, con σ proporcional al radio del círculo de desenfoque y una constante de proporcionalidad que hay que calibrar; mide el ancho del borde a partir de un escalón desenfocado. [Subbarao 1988](https://doi.org/10.1109/CCV.1988.589986) justifica la gaussiana porque la óptica geométrica daría intensidad uniforme en el círculo, pero las aberraciones y la difracción hacen razonable la gaussiana, y escribe σ = k·d con k calibrado. [Subbarao y Gurumoorthy 1988](https://doi.org/10.1109/CVPR.1988.196281) (not read in full) recuperan profundidad a partir del grado de desenfoque de un borde escalón.

### Paso 2: desenfoque relativo respecto del cuadro enfocado

**Yo**: no puedo ajustar una ERF por rayo en los cuadros desenfocados (los rayos válidos se caen más allá de ±2.5 µm). Entonces, para cada glóbulo, tomo un recorte (±2.5 R), desenfoco el cuadro de referencia con una gaussiana de ancho σ_rel y lo comparo con el cuadro objetivo, ajustando ganancia y offset en forma cerrada. Busco el mínimo del residuo en una grilla de 0 a 80 px (a media resolución) y lo refino con una parábola; descarto los puntos que caen en el borde de la grilla.

**Paper**: [Subbarao 1988](https://doi.org/10.1109/CCV.1988.589986) estima el desenfoque relativo en el dominio de Fourier, con el cociente de los espectros de potencia de dos imágenes de la misma escena. [Pentland 1985](https://ijcai.org/proceedings/1985/0199.pdf) usa la pendiente del logaritmo del espectro de amplitud. [Subbarao y Surya 1994](https://doi.org/10.1007/BF02028349) (not read in full) proponen una versión en el dominio espacial (transformada S) que también parte de dos imágenes con parámetros de cámara distintos. Mi versión es espacial y busca el σ que hace coincidir una imagen con la otra, pero los detalles (ROI por glóbulo, ganancia y offset, búsqueda a media resolución) son míos.

### Paso 3: los anchos gaussianos suman en cuadratura

**Yo**: σ_rel² = σ(z)² − σ(z_ref)², de modo que no hace falta medir σ(z) en los cuadros desenfocados, solo el cambio respecto de la referencia.

**Paper**: es la propiedad de la convolución de gaussianas. [Bhavsar 2012](https://arxiv.org/abs/1203.6329) (preprint; not read in full) escribe el desenfoque relativo de dos imágenes como √(σ₂² − σ₁²) y advierte que la fórmula cambia si cambia la magnificación entre imágenes. Acá solo se mueve z con la cámara fija; medí el corrimiento lateral global entre cuadros (máximo 0.11 px) pero no un cambio de escala.

### Paso 4: ley cuadrática del ancho contra z

**Yo**: modelo σ_i(z)² = σ0_i² + k²(z − z0_i)². Restando la referencia, σ0 desaparece y queda

σ_rel,i² = k²·D² − 2·k²·d_i·D, con d_i = z0_i − z_ref.

Es lineal en (k², k²·d_i), así que se resuelve por cuadrados mínimos ponderados (w = 1/s²). Hay un solo k común y un desfase de foco por glóbulo (que absorbe inclinación de la mesa y curvatura de campo): 72 puntos para 13 parámetros. Esto responde a tu preocupación de que una parábola por glóbulo con 7 cuadros no alcanza.

**Paper**: la misma forma funcional (ancho² cuadrático en z) es la que se usa para caracterizar haces láser: el método de M² mide el ancho D4σ en 5 posiciones cerca de la cintura y 5 a más de un rango de Rayleigh, y ajusta las 10 juntas; es la descripción del procedimiento ISO 11146 de la entrada "M squared" de Wikipedia, porque el tutorial original de [Siegman 1998](https://doi.org/10.1364/DLAI.1998.MQ1) (not read in full) solo mostraba el resumen; ver también [Siegman 1993](https://doi.org/10.1117/12.150601) (not read in full). En microscopía de localización, [Huang et al. 2008](https://doi.org/10.1126/science.1153529) (not read in full) construyen una curva de calibración del ancho de la imagen contra z con moléculas únicas y la ajustan con una "función de desenfoque" cuya forma está en el suplemento, que no leí. [Sanders, Curtin y Skinner 2015](https://doi.org/10.1017/S1431927615009332) (not read in full) miden el ancho de un borde (función logística) a distintos desenfoques y lo relacionan con la profundidad de campo. El paralelo con el haz gaussiano es formal: allí el ancho crece por propagación de ondas y acá por desenfoque geométrico más un ancho intrínseco.

### Paso 5: σ0 de cada glóbulo

**Yo**: σ0_i² = σ_ref,i² − k²·d_i². Es el ancho que tendría el glóbulo en su propio mejor foco, e incluye el perfil propio del borde del glóbulo.

**Paper**: ninguno; es consecuencia del paso 4.

### Paso 6: apertura numérica efectiva

**Yo**: en óptica geométrica el círculo de desenfoque tiene radio R = NA·Δz en el espacio objeto. Un disco uniforme de radio R tiene, proyectado sobre un eje, σ = R/2, así que k = NA/2 y NA_eff = 2·k·(µm/px). Es una verificación de consistencia con el NA del objetivo, no una medición independiente de NA.

**Paper**: [Pentland 1985](https://ijcai.org/proceedings/1985/0199.pdf) y [Subbarao 1988](https://doi.org/10.1109/CCV.1988.589986) establecen que σ es proporcional al radio del círculo de desenfoque con una constante que se calibra; el factor 1/2 por eje y la conversión a NA son míos. Ojo con la convención: σ = R/√2 sería el desvío radial 2D del disco, mientras que el σ de un perfil de borde es el de un solo eje, R/2.

### Paso 7: profundidad de campo

**Yo**: defino DoF como el rango en que σ(z) ≤ √2·σ0, es decir 2·σ0/k. Para un factor c cualquiera, 2·σ0·√(c² − 1)/k. Es una convención mía por analogía con el rango de Rayleigh de un haz gaussiano (donde el ancho crece √2).

**Paper**: [Legge et al. 1987](https://doi.org/10.1364/josaa.4.000851) (not read in full) definen la profundidad de foco, a una frecuencia espacial dada, como el rango en que la transferencia de modulación supera el 50 % de su valor máximo; para una MTF gaussiana, σ = √2·σ0 equivale a que la MTF a la frecuencia MTF50 del mejor foco baje de 0.5 a 0.25, o sea a la mitad. Las fórmulas clásicas de la microscopía (por ejemplo la de Berek, que suma un término de onda λ/(2·NA²) y uno geométrico) son teóricas y no salen de una curva medida, así que no son comparables número a número con la mía.

### Paso 8: incertidumbres por bootstrap

**Yo**: 1000 remuestreos de glóbulos con reposición; cada glóbulo se lleva sus 6 puntos juntos, porque los puntos de un mismo glóbulo no son independientes. Reporto percentiles 2.5 y 97.5.

**Paper**: [Efron y Tibshirani 1993](https://doi.org/10.1007/978-1-4899-4541-9) (not read in full) es la referencia estándar del bootstrap; [Field y Welsh 2007](https://doi.org/10.1111/j.1467-9868.2007.00593.x) (not read in full) estudian cómo remuestrear datos agrupados. Remuestrear los grupos completos es el esquema "de casos" (cluster bootstrap).

## Lo que es mío

- Un k común con un desfase de foco por glóbulo.
- La reescritura lineal en (k², k²·d_i) sobre el desenfoque relativo.
- El desenfoque relativo en el dominio espacial con ROI por glóbulo, ganancia y offset.
- NA_eff = 2·k·(µm/px).
- El criterio √2 para la profundidad de campo.

## Límites

El modelo gaussiano y el NA geométrico son idealizaciones; el paso del barrido (2.5 µm) es del orden de la profundidad de campo medida; y con 7 cuadros no se puede ajustar una parábola por glóbulo, de ahí el ajuste conjunto.

Coverage: de Pentland 1985, Subbarao 1988 y Huang 2008 leí un resumen automático de su texto y no el texto mismo, y del suplemento de Huang con la forma de la función de ajuste no pude abrir nada. Subbarao y Surya 1994, Sanders 2015, Siegman, Legge, Efron y Field y Welsh quedan sin leer completos y están marcados. Verificá en el original cualquier número exacto antes de reutilizarlo.
