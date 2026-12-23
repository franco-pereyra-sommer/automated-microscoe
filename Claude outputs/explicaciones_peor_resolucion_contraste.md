# Por qué el construido sale peor que el Axiolab 5

Con lo que hay hoy, las fuentes sostienen esto: la brecha de resolución (el construido un 55 % peor) apunta a la óptica y la iluminación, no al sensor; la brecha de contraste (26 % peor) depende más de la iluminación, del procesado de cada cámara y del foco de cada foto que del ancho de la PSF. Lo que no se puede cerrar es cuánto pesa cada causa, porque faltan datos de los dos equipos (última sección). El informe puede decir "compatible con" y citar, sin afirmar que se aisló la causa.

## Qué dice la página de Edmund

La [página de Edmund Optics](https://www.edmundoptics.com/knowledge-center/application-notes/optics/introduction-to-modulation-transfer-function/) no habla de microscopios, muestras ni bordes, y de iluminación tiene una sola frase: la lente, el sensor y la iluminación son determinantes del contraste de la imagen. Define además el MTF del sistema como el producto de los MTF de sus componentes, y en esa lista figuran la lente, el sensor, las placas de captura y los cables, no la iluminación. Sirve para citar dos ideas generales (la iluminación influye en el contraste; cámara y óptica se multiplican), no como explicación del mecanismo. Para eso conviene usar las fuentes de la sección de iluminación.

## Las tres hipótesis

### Cámara: poco que ver con la resolución

El sensor del construido no es peor que el de referencia en lo que más pesa para la resolución. La [ficha del OV5640](https://www.acmesystems.it/www/roadrunner_isc/OV5640.pdf) da píxeles de 1.4 µm y la [OpenMV H7 Plus usa ese sensor](https://docs.openmv.io/dev/openmvcam/quickref/openmv-cam-h7-plus.html); el [folleto de la Axiocam 208 color](https://asset-downloads.zeiss.com/catalogs/download/mic/a709367f-dd14-468d-8209-488180197c9e/EN_product-flyer_Axiocam_208-color.pdf) da 1.85 µm, 3840×2160 y 8 bits por canal.

Con tus calibraciones (0.0429 y 0.0924 µm/px) el aumento total en el sensor es 32.7× en el construido y 20.0× en la mesa, y la frecuencia de Nyquist en el objeto es 11.7 y 5.4 ciclos/µm. El corte óptico de un objetivo de NA 0.65 a 0.55 µm es 2.4 ciclos/µm (cálculo mío, 2NA/λ), así que ambos sistemas muestrean la óptica con holgura: los bordes miden unos 20 px en el construido y unos 6 px en la mesa. Las guías de microscopía piden [2.5 a 3 muestras por el detalle más pequeño](https://evidentscientific.com/en/microscope-resource/tutorials/digital-imaging/processing/samplefrequency), y Edmund pide dos píxeles por par de líneas. Con un objetivo de NA 0.95 la Axiocam queda en unas 3 muestras por período de corte, y con uno de 1.4 en aceite en 2.1: la cámara que está más cerca de su límite es la de referencia, no la tuya.

[Skandarajah 2014](https://doi.org/10.1371/journal.pone.0096906) vio algo parecido en un microscopio de celular: la densidad de píxeles solo importó hasta que la óptica pasó a ser el factor limitante (teléfonos de 5 MP con 0.44 a 0.47 µm de paso efectivo ya captaban casi toda la resolución). Por eso "la cámara de referencia es mejor" no se sostiene como causa de la brecha de resolución.

### Procesado en la cámara y JPEG

Donde las cámaras sí pueden mover tus números es en el ancho aparente del borde y en el contraste. El folleto de la Axiocam lista nitidez y reducción de ruido activas y no dice si se pueden apagar ni en qué formato guarda. El OV5640 trae en el chip realce de bordes, reducción de ruido, gamma, calibración del nivel de negro y corrección de lente. La documentación de OpenMV da [calidad 50 por defecto en `save()`](https://docs.openmv.io/openmvcam/tutorial/image/io/saving-and-compression.html) y, en su ejemplo de 640×480, una compresión de 10 a 20 veces; conviene revisar el argumento `quality` de tu script de captura.

Skandarajah 2014 encontró que el realce de nitidez producía sobrepicos de más del 5 % y halos, y lo señala como la principal fuente de distorsión de bordes, más que el JPEG guardado en máxima calidad. [Imatest](https://www.imatest.com/docs/sharpening) indica que el JPEG de casi toda cámara digital está realzado en algún grado. Además, el Michelson |B|/A cambia si cambian el nivel de negro o la curva de tonos (álgebra mía), y ninguna de las dos cámaras está linealizada. Es un factor de confusión que puede ir en ambos sentidos: sin saber qué hizo cada pipeline no se le puede atribuir la brecha al construido.

### Iluminación y coherencia parcial

La intuición tiene respaldo, pero en otras fuentes. Para el contraste, el [tutorial de Florida State](https://micro.magnet.fsu.edu/primer/java/kohler/contrast/) explica que abrir de más el diafragma de apertura del condensador produce destellos y pérdida de contraste, y cerrarlo de más produce difracción y pérdida de resolución; recomienda abrirlo entre 60 y 90 %. [Evident](https://evidentscientific.com/en/microscope-resource/knowledge-hub/anatomy/kohler) agrega que el diafragma de campo evita destellos que bajan el contraste. Una luz parásita S que suma lo mismo a los dos niveles baja el Michelson a |B|/(A+S) (álgebra mía), y eso no depende del objetivo.

Para la resolución, [Evident](https://evidentscientific.com/en/microscope-resource/knowledge-hub/anatomy/numaperture) señala que la resolución total depende también de la NA del condensador, y [Zeiss](https://zeiss-campus.magnet.fsu.edu/articles/basics/resolution.html) que la máxima resolución se obtiene cuando la apertura del condensador iguala a la del objetivo. Los trabajos clásicos de [Hopkins y Barham 1950](https://doi.org/10.1088/0370-1301/63/10/301) (not read in full) y [Baker 1952](https://doi.org/10.1242/jcs.s3-93.24.375) (not read in full) tratan esa dependencia; Baker concluye que la apertura del condensador cambia la resolución algo menos de lo que se suele suponer.

Lo más cercano a tu método es [Shakeri 2017](https://doi.org/10.1364/ao.56.003518): midieron la respuesta a bordes de amplitud variando solo la NA del condensador (σ = NA del condensador / NA del objetivo, de 0.31 a 0.97). Al bajar σ el borde se vuelve más empinado y de más contraste pero con más oscilaciones, y al subir σ mejora la resolución lateral; recomiendan σ entre 0.55 y 0.75. O sea que el ancho de borde y el contraste que medís cambian con la iluminación aunque el objetivo sea el mismo. Una consecuencia mía, no del paper: tu construido tiene bordes más anchos y menos contraste, que es la dirección de un σ alto o de una iluminación sin control del cono, no la de un σ bajo (que daría bordes más empinados con sobrepicos). Mirar si el perfil promedio del construido tiene sobrepico sirve de prueba.

En el único trabajo de bajo costo que encontré, [Zhang 2023](https://arxiv.org/abs/2312.11479) (preprint) vio resolución parecida pero peor contraste que un Axioplan 2 y lo atribuyó a su iluminación sin Köhler; la comparación fue visual, no cuantitativa. No sé cómo se ilumina el construido (LED, difusor, condensador, iris); sin eso no puedo ubicarlo en σ.

### Objetivo, cubreobjetos y tubo

"El de referencia es simplemente mejor" es la hipótesis con más respaldo cuantitativo, pero depende de un dato que falta: la NA grabada en el objetivo del Axiolab 5. El [Plan Achromat 40× de Nikon](https://www.microscope.healthcare.nikon.com/products/optics/cfi-plan-achromat-series) tiene NA 0.65, el valor típico de esa clase; los [folletos del Axiolab 5](https://asset-downloads.zeiss.com/catalogs/download/mic/750a9fc0-f459-4de4-893d-2588966a18c5/EN_product-flyer_Axiolab-5_A4.pdf) muestran Plan-Apochromat de 40×/1.4, 20×/0.8 y 63×/1.4, y su [tienda lista un condensador acromático-aplanático de 0.9](https://micro-shop.zeiss.com/en/ae/system/axiolab+5-axiolab+5-upright+microscopes/10324).

Si el ancho del borde escalara como 1/NA (vale para PSF limitada por difracción con condensador igualado; cálculo mío), un 40×/0.95 daría un cociente de 1.46, cerca del 1.55 que medís; un 40×/0.75 daría 1.15 y un 40×/1.4 en aceite 2.15. Es una cuenta de orden de magnitud: el ancho medido incluye el perfil propio del borde del glóbulo, que suma en cuadratura (supuesto gaussiano, deducción mía), y por eso el cociente medido subestima el del sistema: con un ancho propio de 0.2, 0.3 o 0.4 µm, el 1.55 medido corresponde a 1.58, 1.68 o 1.91. [Cole 2011](https://doi.org/10.1038/nprot.2011.407) (not read in full) advierte un problema análogo con microesferas.

Además de la NA, [Evident](https://evidentscientific.com/en/microscope-resource/knowledge-hub/anatomy/objectives) señala que el grado de corrección de aberraciones y la planitud de campo definen la utilidad y el precio de un objetivo. Y fuera del objetivo hay tres puntos a revisar: la [aberración esférica por cubreobjetos](https://evidentscientific.com/en/microscope-resource/knowledge-hub/anatomy/coverslipcorrection) distinto de 0.17 mm crece con la NA; una [longitud de tubo desadaptada](https://evidentscientific.com/en/microscope-resource/knowledge-hub/anatomy/tubelength) introduce aberración esférica; y [Zeiss](https://www.zeiss.com/microscopy/en/resources/insights-hub/foundational-knowledge/basic-principles-of-infinity-optical-systems.html) advierte que mezclar objetivos infinito con tubos de otro diseño da aumentos incorrectos y fuerte cromática lateral. Tu sistema da 32.7× en el sensor contra 40× nominal: puede ser el relé M12 o una conjugada distinta de la de diseño del objetivo. Tu análisis axial anterior dio una NA efectiva de 0.66 [0.61, 0.70], que no indica que el relé recorte la apertura (esa cuenta tiene sus propios supuestos).

## Lo que muestran tus datos

La mesa varía entre sus tres fotos del mismo campo tanto como la brecha que se quiere explicar: ancho medio de 0.49 a 0.67 µm y contraste de 0.26 a 0.44, contra 0.84 a 0.87 µm y 0.23 a 0.25 del construido. Según el par de fotos, el construido es entre 26 % y 79 % peor en resolución y entre 3 % y 48 % peor en contraste.

En los seis pares, el cociente de resolución y el de contraste suben juntos (r = 0.99, n = 6; los pares no son independientes porque comparten las tres fotos de la mesa). Por glóbulo la relación es débil (r = 0.48, n = 16, p = 0.06). La foto de la mesa con bordes más finos es la de menor contraste. Eso sugiere que el foco de cada foto, o un halo de desenfoque que el ajuste toma como parte del borde, mueve ancho y contraste a la vez; es una interpretación mía, no probada.

A primer orden, un desenfoque simétrico no cambia los niveles de las mesetas de un objeto grande (la convolución conserva el nivel), así que el contraste del ajuste no debería depender del ancho de la PSF salvo por estructuras de alrededor de 1 µm en el borde del glóbulo (razonamiento mío). El déficit de contraste es entonces más una cuestión de luz parásita, curva de tonos y foco que de resolución.

## Qué falta saber y cómo probarlo

| Hipótesis | Dato que falta | Prueba con tus herramientas |
|---|---|---|
| El de referencia es mejor | NA y clase grabadas en el objetivo del Axiolab 5, condensador e iris usados, cubreobjetos | Calcular 1/NA y comparar con el cociente medido |
| Cámara y procesado | Nitidez y reducción de ruido al guardar los TIFF; calidad JPEG del script; ganancia y exposición | Perfil promedio de borde de cada sistema (sobrepico y halo); nivel de negro de las fotos oscuras |
| Iluminación del construido | Tipo de fuente, difusor, distancia, iris | Serie de fotos variando apertura o distancia con los mismos ajustes de cámara, pasadas por el mismo código; si la variación es del orden de la brecha, la hipótesis queda sostenida con datos propios |
| Óptica del construido | Marca grabada del objetivo (160 o infinito, 0.17), focal de las M12, cubreobjetos | Comparar el aumento medido (32.7×) con el esperable del diseño |

## Cómo escribirlo en el informe

Una redacción que no promete de más: la diferencia es compatible con la menor NA y corrección del objetivo del construido, con su iluminación sin control de apertura y con diferencias de procesado entre cámaras, según las referencias; no se aisló experimentalmente la contribución de cada factor. Conviene no afirmar que la cámara de referencia es la causa de la resolución, porque el muestreo lo contradice.

Coverage: Las fichas de las cámaras, la página de Edmund y los trabajos de Skandarajah, Shakeri y Zhang los leí a través de un resumen automático de su texto, no del texto en sí, así que revisá un número exacto contra el original antes de reusarlo. Hopkins y Barham, Baker y Cole los vi solo por resumen o ficha y quedan marcados. No pude confirmar qué objetivo, condensador y ajustes de procesado se usaron en la mesa, ni cómo se ilumina el construido.
