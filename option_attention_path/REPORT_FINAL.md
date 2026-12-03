# Caminos cortos, crédito repartido

**Investigación para COMP0090 · Opción B · 3 de diciembre de 2026**

## 1. Afirmación y decisión

**Sí, elegiría este tema.** La afirmación es influyente, específica de deep learning y permite un contraste difícil de obtener en un benchmark general. El resultado defendible es un **refinamiento**: el camino corto evita encadenar transformaciones temporales. La facilidad de aprender depende también de cuánto crédito recibe la entrada relevante, de cómo cambia ese crédito al añadir distractores y de qué actualización aplica el optimizador. Con atención softmax el coste de los distractores puede aparecer aunque la arista relevante siga siendo directa. En una LSTM, el sesgo inicial de las compuertas puede cambiar radicalmente la capacidad de aprender a distancia con el mismo grafo.

En §4, Vaswani et al. escriben: “The shorter these paths between any combination of positions in the input and output sequences, the easier it is to learn long-range dependencies”. La Tabla 1 compara \(O(1)\) para atención global y \(O(n)\) para recurrencia, en el peor caso sobre pares de posiciones. El texto presenta la longitud de los caminos como **un factor**. La traducción del artículo evalúa un sistema completo. Aquí ponemos a prueba una lectura más fuerte y comprobable: que un camino de longitud fija basta para mantener la facilidad de aprendizaje al añadir distractores. [NeurIPS 2017, §4 y Tabla 1](https://papers.neurips.cc/paper_files/paper/2017/file/3f5ee243547dee91fbd053c1c4a845aa-Paper.pdf#page=6).

### Recepción concreta

| Fuente | Pasaje e implicación |
|---|---|
| Zhang et al., *Dive into Deep Learning* | En la edición v1.0.3, §11.6.2, “a shorter path between any combination of sequence positions makes it easier to learn long-range dependencies”. Es la recepción directa de la afirmación y vuelve a citar a Hochreiter et al. La edición web posterior analiza la transmisión de información en ventanas y atención global. [Texto versionado](https://github.com/d2l-ai/d2l-en/blob/v1.0.3/chapter_attention-mechanisms-and-transformers/self-attention-and-positional-encoding.md#comparing-cnns-rnns-and-self-attention) · [Edición web, §10.6](https://d2l.ai/chapter_attention/windowed-linear-attention.html). |
| Prince, *Understanding Deep Learning* | En §12.11, p. 232, “Since every input embedding interacts with every other, it can describe long-range dependencies in text.” El verbo «describe» apunta a capacidad de representación. Nuestro estimando es el tiempo para aprender una recuperación concreta. [Edición del autor](https://github.com/udlbook/udlbook/releases) · [Página de la edición de 2023](https://anthology-of-data.science/resources/prince2023udl.pdf#page=246). |
| Bishop y Bishop, *Deep Learning: Foundations and Concepts* | En §12.1.9, p. 371, “learn long-range dependencies just as effectively as short-range dependencies”, en la discusión de la equivariancia sin posición. §12.2.6, p. 382, también habla de “signal paths that grow linearly with the number of steps”. Para una lectura terminal invariante, la equivalencia en distancia a longitud fija es una buena predicción. La extensión a toda recurrencia merece el matiz de saltos y dilataciones. [Springer, cap. 12](https://doi.org/10.1007/978-3-031-45468-4_12) · [Edición en la web de los autores](https://www.bishopbook.com/). |
| Jurafsky y Martin, *Speech and Language Processing*, 3.ª ed. en borrador | Introducción del cap. 8, edición de agosto de 2025, “helping the model learn how tokens relate to each other over large spans”. Recoge la motivación en el contexto causal y deja sin especificar la facilidad frente a cambios en el número de candidatos. [Edición versionada, inicio del cap. 8](https://web.stanford.edu/~jurafsky/slp3/ed3book_aug25.pdf#page=179). |

## 2. Literatura y novedad

Los trabajos se agrupan por la pregunta que resuelven. Para cada fuente se contrastó el pasaje, resultado o resumen de los autores que respalda la lectura. Las fechas de preprint y actas se indican donde afectan a la atribución.

### De la recurrencia a los caminos cortos

| Fuente | Qué establece y qué anticipa |
|---|---|
| Hochreiter, tesis de 1991, y Hochreiter et al., capítulo de 2001 | La tesis estudia el decaimiento del error al desplegar una red recurrente. El capítulo presenta el producto de jacobianos y el problema de conservar memoria robusta a la vez que se aprende. Es el antecedente citado por Vaswani en la versión NeurIPS. JKU cataloga el manuscrito del capítulo en 2000 y Wiley fecha el volumen en 2001. [Tesis, catálogo institucional](https://www.jku.at/en/institute-for-machine-learning/research/publications/older/) · [Capítulo de los autores](https://people.idsia.ch/~juergen/gradientflow/) · [Wiley, cap. 14](https://www.wiley.com/en-us/shop/general-introductory-electrical-electronics-engineering/a-field-guide-to-dynamical-recurrent-networks-p-9780780353695). |
| Bengio, Simard y Frasconi, 1994 | Formalizan por qué el descenso de gradiente tiene problemas con dependencias largas en modelos recurrentes y la tensión con atraer los estados hacia memoria estable. El problema ya afecta a la optimización aunque exista una representación útil. [IEEE](https://doi.org/10.1109/72.279181). |
| Hochreiter y Schmidhuber, 1997, y Gers, Schmidhuber y Cummins, 2000 | El LSTM original introduce el *constant error carousel* y controla acceso y lectura con compuertas. El trabajo posterior añade olvido adaptativo, necesario para reiniciar la memoria en flujos continuos. El producto de \(f_t\) de nuestro modelo corresponde a la celda posterior. Ambos anticipan la distinción entre longitud y transmisión efectiva. [LSTM original](https://doi.org/10.1162/neco.1997.9.8.1735) · [Forget gate](https://doi.org/10.1162/089976600300015015). |
| Jozefowicz, Zaremba y Sutskever, 2015 | Un sesgo de olvido inicial de uno mejora su baseline LSTM y cierra la brecha observada con GRU en su comparación. Convierte la inicialización en un control necesario al interpretar el LSTM estándar. [ICML](https://proceedings.mlr.press/v37/jozefowicz15.html). |
| Tallec y Ollivier, 2018 | Derivan compuertas desde la invariancia a reescalado temporal y proponen inicializar los sesgos con escalas temporales elegidas antes del entrenamiento. Anticipa nuestra intervención sobre la memoria recurrente. [ICLR](https://openreview.net/forum?id=SJcKhk-Ab). |
| Le et al., 2015, y Arjovsky et al., 2016 | IRNN inicializa la recurrencia con identidad en una red ReLU. Las RNN unitarias usan dinámica con norma preservada en la parte lineal. Ambos muestran que se puede intervenir sobre la propagación con recurrencia larga. Las no linealidades también contribuyen al jacobiano. [IRNN](https://arxiv.org/abs/1504.00941) · [Unitary RNN, ICML](https://proceedings.mlr.press/v48/arjovsky16.html). |
| Lin et al., 1996, Koutník et al., 2014, y Chang et al., 2017 | En NARX las líneas de retorno con retrasos aportan atajos. Clockwork actualiza grupos a ritmos diferentes. Dilated RNN añade saltos multiescala y define una métrica de longitud recurrente. Estos diseños limitan la comparación de Tabla 1 a la recurrencia local que describe. [NARX](https://clgiles.ist.psu.edu/papers/IEEE.TNN.long.term.dependencies.NARX.pdf) · [Clockwork, ICML](https://proceedings.mlr.press/v32/koutnik14.html) · [Dilated RNN, NeurIPS](https://arxiv.org/abs/1710.02224). |
| Van den Oord et al., 2016, y Kalchbrenner et al., 2016–17 | WaveNet amplía por dilataciones el campo receptivo causal. ByteNet destaca caminos logarítmicos en traducción convolucional. Vaswani cita directamente ByteNet para el caso dilatado y discute también ConvS2S y Extended Neural GPU. WaveNet es un precursor técnico, mientras que la referencia de §4 es ByteNet. [WaveNet](https://arxiv.org/abs/1609.03499) · [ByteNet](https://arxiv.org/abs/1610.10099) · [§4 original](https://papers.neurips.cc/paper_files/paper/2017/file/3f5ee243547dee91fbd053c1c4a845aa-Paper.pdf#page=7). |
| Zucchet y Orvieto, 2024 | Hacer duradera la memoria recurrente puede volver la salida muy sensible a los parámetros, aun sin explosión de gradientes. Conservar una rama del gradiente ayuda a explicar el efecto de chrono y deja abierto el condicionamiento del problema. [NeurIPS](https://papers.nips.cc/paper_files/paper/2024/hash/fbb07254ef01868967dc891ea3fa6c13-Abstract-Conference.html). |

### Densidad, normalización y selectividad

| Fuente | Qué establece y qué anticipa |
|---|---|
| Alon y Yahav, 2021, y Topping et al., 2022 | El *over-squashing* describe información de muchos nodos comprimida en vectores de dimensión fija. Topping et al. vinculan sensibilidades mediante jacobianos a cuellos de botella geométricos. Tener un camino es compatible con sensibilidad pequeña. [Alon y Yahav](https://arxiv.org/abs/2006.05205) · [Topping et al.](https://arxiv.org/abs/2111.14522). |
| Di Giovanni et al. y Black et al., 2023 | Relacionan el fenómeno con tiempo de ida y vuelta y resistencia efectiva, respectivamente. Ancho, profundidad y estructura cuentan. En nuestro grafo una arista directa convive con muchos candidatos en el denominador. Las cotas de GNN se obtienen bajo sus propias reglas de agregación. [Di Giovanni et al.](https://proceedings.mlr.press/v202/di-giovanni23a.html) · [Black et al.](https://proceedings.mlr.press/v202/black23a.html). |
| Barbero et al., 2024, *Transformers need glasses!* | Analizan pérdida de sensibilidad y colapso en secuencias concretas con atención causal. Cada posición previa puede estar a un salto del token final en el grafo causal completo. Este precedente ya establece que una conexión directa puede transportar poca señal. [NeurIPS](https://proceedings.neurips.cc/paper_files/paper/2024/hash/b1d35561c4a4a0e0b6012b2af531e149-Abstract-Conference.html). |
| Dong et al., 2021, Noci et al., 2022, y Zhai et al., 2023 | Dong prueba colapso de rango con profundidad para atención pura. Noci relaciona colapso, gradientes Q/K al inicializar y escala residual. Zhai documenta inestabilidad de entrenamiento con entropía patológicamente baja, el otro extremo de una atención muy difusa. Las normas por parámetro pueden cambiar de forma diferente. [Dong](https://proceedings.mlr.press/v139/dong21a.html) · [Noci](https://proceedings.neurips.cc/paper_files/paper/2022/hash/ae0cba715b60c4052359b3d52a2cff7f-Abstract-Conference.html) · [Zhai](https://proceedings.mlr.press/v202/zhai23a.html). |
| Hahn, 2020 | El lema 5 acota por \(O(1/n)\) el efecto de sustituir un símbolo en atención softmax y profundidad fija, bajo sus hipótesis. Precede de manera directa nuestra cota de sensibilidad. El jacobiano local y el tiempo a umbral son estimandos distintos. [TACL](https://aclanthology.org/2020.tacl-1.11/). |
| Chiang y Cholak, 2022, y Veličković et al., 2025 | Los primeros escalan logits por \(\log n\) para extrapolar *FIRST* y en traducción. Los segundos formalizan dispersión cuando crece el tamaño de un problema que exige decisiones precisas y prueban temperatura adaptativa en inferencia. Ambos anteceden el remedio. [ACL](https://aclanthology.org/2022.acl-long.527/) · [Softmax is not Enough](https://arxiv.org/abs/2410.01104). |
| Nakanishi, 2025, y S. Chen et al., 2025–26 | Scalable-Softmax incorpora una escala aprendida multiplicada por \(\log n\). Chen estudia escalas críticas de atención y propagación hacia delante y atrás para distribuciones de claves específicas. Un trabajo posterior del grupo analiza claves aleatorias continuas. El caso de margen idéntico de §3 es un control derivado aquí, con un régimen explícito y un coste de aprendizaje aparte. [SSMax](https://arxiv.org/abs/2501.19399) · [Escalado crítico](https://arxiv.org/html/2510.05554v2) · [Claves aleatorias](https://arxiv.org/abs/2605.08505). |
| Vasylenko et al., 2026 | Comparan softmax, SSMax y atención dispersa. El diagnóstico de retropropagación en copia con retraso, §3.3 y apéndice D.3, ya relaciona dispersión con debilitamiento de gradiente. Es uno de los antecedentes más próximos, incluida la recuperación asociativa y la extrapolación. [ICLR, cámara final](https://openreview.net/pdf/69c97d1b2a0347f521c8e70a59a95ade4ba8c314.pdf). |
| Hoffmann et al. y Wang et al., 2024 | Hoffmann relaciona mesetas en tareas de dos pasos con atención difusa y gradientes indicadores débiles, y prueba agudizar la atención en entrenamiento. Wang demuestra aprendizaje de selección dispersa con su codificación posicional y sus condiciones. Ambos impiden atribuirnos el mecanismo de aprendizaje de selección. [Hoffmann, §5](https://proceedings.mlr.press/v235/hoffmann24a.html) · [Wang](https://proceedings.mlr.press/v235/wang24ca.html). |
| Kingma y Ba, 2015 | Adam normaliza coordenadas mediante el segundo momento. Compensar el tamaño del gradiente de marca es una predicción del algoritmo. Medir qué retraso queda tras la compensación es la pregunta experimental. [Adam, §2](https://arxiv.org/abs/1412.6980). |

### Posición, circuitos y tareas de memoria

| Fuente | Qué establece y qué anticipa |
|---|---|
| RoPE, ALiBi y Kazemnejad et al., 2023 | RoPE induce dependencia del desfase mediante rotaciones de Q y K. ALiBi penaliza claves lejanas en los logits. Kazemnejad compara extrapolación de longitud de codificaciones y estudia señales posicionales que aparecen con máscara causal. Los patrones dependen de la tarea, la posición y el entrenamiento. [RoPE](https://arxiv.org/abs/2104.09864) · [ALiBi](https://arxiv.org/abs/2108.12409) · [Kazemnejad et al.](https://arxiv.org/abs/2305.19466). |
| Liu et al., *Lost in the Middle* | Al mover la evidencia en contextos de modelos ya entrenados cambia el rendimiento. Motiva variar posición y longitud por separado. Nuestro entrenamiento a distancia fija y la prueba de traslado miden un fenómeno relacionado y más restringido. [TACL](https://arxiv.org/abs/2307.03172). |
| Olsson et al., 2022, Reddy, 2024, Bietti et al., 2023, y Singh et al., 2024 | Olsson vincula cabezas de inducción a transiciones de aprendizaje. Reddy estudia aparición abrupta en clasificación en contexto. Bietti separa estadísticas globales de bigramas y posterior inducción. Singh interviene en subcircuitos de cabezas de inducción durante entrenamiento. Una etiqueta visible dentro de un solo token permite resolver nuestra tarea sin ese circuito. [Olsson](https://arxiv.org/abs/2209.11895) · [Reddy](https://arxiv.org/abs/2312.03002) · [Bietti](https://arxiv.org/abs/2306.00802) · [Singh](https://proceedings.mlr.press/v235/singh24c.html). |
| Zucchet et al., 2023–25 | En redes recurrentes con compuertas el optimizador puede aprender una construcción equivalente a atención lineal. En *The emergence of sparse attention*, la distribución y la repetición cambian el tiempo de formación de selectividad, con una comprobación en recuperación asociativa. Precede el vínculo entre distribución, atención y cinética. [Gated recurrent neural networks discover attention](https://arxiv.org/abs/2309.01775) · [Emergence, NeurIPS](https://proceedings.neurips.cc/paper_files/paper/2025/hash/323b34ddc3b1787a685f4664d8dbb76c-Abstract-Conference.html). |
| Arora et al., 2023, y Jelassi et al., 2024 | *Zoology* introduce MQAR para distinguir costes de recuperación entre arquitecturas. Jelassi demuestra ventajas de capacidad de copia frente a modelos con estado fijo en su marco. Aquí cada clave y valor ocupan campos de la misma posición y se consultan pares independientes. La tarea intermedia comprueba transferencia del efecto sin marca explícita. [Zoology](https://arxiv.org/abs/2312.04927) · [Repeat After Me](https://arxiv.org/abs/2402.01032). |
| Tay et al., ICLR 2021, y Amos et al., ICLR 2024 | LRA mide rendimiento en secuencias largas. Amos et al. muestran que inicializaciones informadas por los datos de la propia tarea cambian la clasificación relativa y acercan Transformers y SSMs. Nuestra comparación desde inicialización aleatoria mide vulnerabilidad del aprendizaje inicial en un régimen controlado. [LRA](https://arxiv.org/abs/2011.04006) · [Never Train from Scratch](https://proceedings.iclr.cc/paper_files/paper/2024/hash/07cf32cf61224da628157b7ed0ce994a-Abstract-Conference.html). |

**Novedad defendible.** El \(1/n\), la dispersión, el efecto de la temperatura y las mesetas de selección tienen antecedentes directos. Lo que aporta este trabajo es medir, a distancia fija y con tasas ajustadas en semillas separadas, cuánto cambia el tiempo de aprendizaje al añadir competidores. La intervención bidireccional sobre un único parámetro ligado al objetivo y el control que cruza escala hacia delante con escala de la derivada permiten distinguir predicciones experimentales que la metáfora del camino corto deja indeterminadas. Son contribuciones de identificación experimental en este generador. El alcance de la búsqueda permite afirmar que las fuentes revisadas anticipan el mecanismo, sin establecer prioridad universal para el diseño.

## 3. Derivaciones y predicción cuantitativa

### Una cabeza de atención y su residual

Sea \(n\) el número de tokens de contexto, \(N=n+1\) si la consulta terminal también es clave, \(d\) su distancia al objetivo \(i\), y \(h\) la dimensión de cabeza. Para \(b_j=q^\top W_K x_j/\sqrt h\), \(a_j=\mathrm{softmax}(\beta b)_j\), \(v_j=W_Vx_j\) y \(z=\sum_j a_jv_j\), diferenciamos respecto de la ocurrencia \(x_i\) manteniendo fija la consulta:

\[
\frac{\partial z}{\partial x_i}
=a_i\left[W_V+\frac{\beta}{\sqrt h}(v_i-z)(q^\top W_K)\right].
\]

Se ve usando \(\partial z/\partial(\beta b_i)=a_i(v_i-z)\). La señal por valor pasa con \(a_i\), y la señal por clave depende además de cuánto difiere el valor de la media agregada. Si \(|b_j|\le B\) y \(\beta\) es fija, \(\exp(-2\beta B)/N\le a_i\le\exp(2\beta B)/N\). Con proyecciones, valores y derivadas posteriores acotados, el jacobiano de la ocurrencia tiene cota \(O(1/N)\). Una escala \(\Theta(1/N)\) para la norma exige que el término entre corchetes y su proyección por la pérdida sean no degenerados. Con logits uniformes y ruta V no degenerada se obtiene exactamente \(1/N\). En el bloque sin posición de una capa, el vocabulario discreto fija un conjunto finito de representaciones previa normalización dadas las ponderaciones iniciales y por tanto un conjunto finito de logits.

La LayerNorm está aplicada por token y añade su jacobiano a la derecha. El residual de la consulta es independiente de \(x_i\) al derivar por una ocurrencia de entrada anterior. El jacobiano del MLP residual y la lectura actúan a la izquierda. La suma entre cabezas puede reforzar o cancelar. El gradiente de un parámetro compartido es una suma de rutas de muchos tokens. El gradiente del vector de marca es la media de los gradientes de la ocurrencia marcada por ejemplo, pues el vector se usa solo una vez por secuencia. El promedio del lote y el clipping introducen factores adicionales.

La lectura terminal es invariante a permutar conjuntamente pares valor–marca. Sin posición ni mezcla previa, la distancia física desaparece para el mismo multiconjunto y desaparece en distribución si se resamplean tokens intercambiables. Con ALiBi y logits de contenido uniformes, la masa es \(e^{-m d}/\sum_{r=0}^{n}e^{-m r}\). Cada pendiente positiva fija penaliza distancia y el denominador converge a una constante. Con RoPE el logit incluye \(q^\top R_{i-t}k\), con \(R\) ortogonal. Cambiar la distancia cambia el logit para vectores concretos. Una inicialización ideal isotrópica e independiente puede borrar esa dependencia marginal, aunque persistan correlaciones entre posiciones. Absoluta aprendida y sinusoidal modifican el contenido previo a Q, K y V. En todas existe un enlace directo a la consulta.

### Dos capas

Con \(H^{(1)}\) el estado intermedio y \(y_t\) la salida, \(\partial y_t/\partial x_i=\sum_j(\partial y_t/\partial H_j^{(1)})(\partial H_j^{(1)}/\partial x_i)\). Las rutas \(j=i\) y \(j=t\) pueden usar un residual y una arista de atención. Las restantes requieren dos aristas y se suman como matrices, con posibles cancelaciones. Con dos capas globales, profundidad fija, logits y operadores punto a punto acotados, las rutas de dos aristas aportan como máximo \(O(N\cdot N^{-2})\), de modo que el total fuera de la diagonal tiene cota \(O(1/N)\). La equivariancia ante permutaciones subsiste en las dos capas globales. La máscara causal de la primera capa ya puede hacer que sus estados dependan del orden.

Para atención aproximadamente uniforme en una primera capa causal, con índices \(0,\ldots,n\), \(i=n-d\), la cota para rutas que pasan por otras posiciones es proporcional a \(\frac1N\sum_{j=i+1}^{n-1}1/(j+1)\). A distancia fija es \(O(d/N^2)\). Si el objetivo está al inicio, la suma admite \(O(\log N/N)\). El residual deja abiertas rutas \(O(1/N)\). Se verificó por VJP que las contribuciones de las posiciones intermedias suman el gradiente total en los bloques causal y global del experimento. El argumento asintótico requiere las hipótesis de acotación, incluso para la ruta Q a través del estado de la consulta.

### LSTM y chrono

En \(c_t=f_t\odot c_{t-1}+i_t\odot \tilde c_t\) la rama directa \(c_i\to c_t\) contribuye \(\operatorname{diag}(\prod_{r=i+1}^{t}f_r)\). Si una coordenada tiene \(f_r=f<1\), su atenuación es \(f^d\). Se obtiene el jacobiano completo al añadir caminos por estado oculto y las derivadas de las compuertas y de la candidata, junto a entrada al estado y lectura. El producto de olvido es exacto para la rama directa o para gates congelados. La inicialización chrono usada toma \(U\sim\mathcal U(1,24)\), \(b_f=\log U\) y \(b_i=-b_f\), combinando los dos sesgos que suma PyTorch. Si dominan los sesgos, \(f=U/(1+U)\), \(i_t\simeq1/(1+U)\), y la rama directa decae como \((1+1/U)^{-d}\simeq e^{-d/U}\) para \(U\) grande. Conserva memoria y reduce a la vez el peso inicial de escritura. Se fija la misma distribución de escalas para toda la malla.

### Temperatura y optimizador

Con \(M=N-1\) distractores a un margen común \(\Delta\) por debajo del objetivo, \(a_*=[1+M e^{-\beta\Delta}]^{-1}\). Para \(\beta=\gamma\log M\), hay transición en \(\gamma\Delta=1\): masa a cero por debajo, \(1/2\) en la frontera, y masa a uno por encima. La derivada respecto de \(\Delta\) vale \(\beta a_*(1-a_*)\). En la frontera es \(\beta/4\), y puede volver a caer por saturación al pasarla. Con márgenes heterogéneos se reemplaza \(M e^{-\beta\Delta}\) por \(\sum_j e^{-\beta\Delta_j}\). Si una clave distractora tiene mayor logit, aumentar \(\beta\) la favorece. El escalado de entrenamiento \(\beta(n)=\log(n+1)/\log 33\) es fijo por longitud y equivale a uno en corto. La fórmula condicional distingue agudizar un margen existente de crearlo.

Adam con corrección de sesgo usa en el primer paso \(-\eta g/(|g|+\epsilon)\) por coordenada. Reescalar por una constante positiva todo el historial de una coordenada equivale a cambiar \(\epsilon\) por \(\epsilon/c\), mientras se conserve la misma secuencia de gradientes. Ampliar la longitud puede cambiar direcciones y correlaciones, y la trayectoria de los parámetros compartidos también puede variar. Un cociente de normas de actualización cercano a uno en la marca mide una compensación parcial. El diagnóstico \(\|\bar g\|/\sqrt{E\|g-\bar g\|^2}\) resume señal frente a dispersión en un lote. Un único lote por semilla tiene resolución limitada para caracterizar el ruido del entrenamiento.

**Predicción falsable en un sistema aislado.** Fijamos valores \(v_*=1\), \(v_j=0\), logits distractores nulos y un único margen entrenable \(s\) que empieza en cero. La pérdida es \(\frac12(1-p)^2\) con \(p=e^s/(M+e^s)\). El evento es \(p\ge 1/2\), o \(s\ge\log M\). El gradiente es \(-p(1-p)^2\).

- Con SGD, para \(0\le s\le\log M\), al multiplicar la magnitud del gradiente por \(e^{-s}\) se obtiene \(M^2/(M+e^s)^3\in[1/(8M),1/M]\). Por el teorema del valor medio, el decremento de \(e^{-s}\) en cada paso anterior al evento, incluido el cruce, queda entre \(\eta e^{-\eta}/(8M)\) y \(\eta/M\). Para tasa fija el tiempo es \(\Theta(M/\eta)\).
- Con Adam y \(\beta_1^2<\beta_2\), la razón de momentos corregidos está acotada arriba por una constante mediante Cauchy–Schwarz. Antes del cruce, la magnitud de todo gradiente previo es, como máximo, \(32/27\) veces la del actual: \(p(1-p)^2\) aumenta hasta \(p=1/3\) y en \(p=1/2\) conserva \(27/32\) de su máximo. El momento de primer orden contiene al menos el término actual con peso \(1-\beta_1\). Si \(\epsilon\ll 1/M\), la magnitud de actualización queda acotada abajo por una constante por \(\eta\), y el tiempo es \(\Theta(\log M/\eta)\). Con \(\epsilon>0\) fijo el rango de validez es finito. El control float64 comprueba la derivada y los tiempos con la pérdida escalar. Estas leyes corresponden a ese sistema, cuyo readout, competencia y dirección de gradiente están fijados.

## 4. Protocolo y auditoría

- **Tarea con marca.** Ocho valores equiprobables y una consulta terminal. El token a distancia \(d\) porta la única marca y su valor es la etiqueta. Al variar \(n\) a \(d\) fijo se acopla el mismo sufijo por semilla y ejemplo. La longitud física aumenta con el número de competidores visibles. Como control algebraico, si el prefijo añadido queda enmascarado, los logits de lectura coinciden en doble precisión con los de la secuencia corta y el gradiente hacia ese prefijo es cero. El vocabulario se mantiene fijo. Los diseños bloquean \(n\) y \(d\) independientemente.
- **Piloto auditado.** El piloto seleccionó tasas entre dos opciones con una sola semilla y dos esquinas que cambian simultáneamente \(n\) y \(d\). El factorial posterior cruzó por separado ambos factores y usó semillas nuevas. La prueba sin marca conserva información del multiconjunto de valores, que incluye la etiqueta. Por eso el 12,5 % es referencia para predicción uniforme, y la comparación con esa cifra por sí sola no identifica un atajo posicional. También se dispone del traslado a distancia nueva, con el mismo vocabulario y longitud. El modelo de dos capas causales mezcla orden y profundidad en su comparación con una capa, lo que motiva su control global a profundidad igual.
- **Ajuste final.** Malla primaria \(n\in\{32,128\}\), \(d\in\{4,24\}\); malla fresca de atención a tasa fija \(n\in\{32,64,128\}\), \(d\in\{4,12,24\}\). La tasa se elige por celda y optimizador por suma de tiempos truncados, con desempate por pérdida de validación final y luego tasa menor. Adam usa las opciones 0,003 / 0,01 / 0,03 / 0,06. SGD usa 0,1 / 0,4 / 1,2 / 2,4. La segunda malla, las variantes posicionales y los controles de mecanismo usan tasas de referencia 0,01 y 0,4. Las fases de ajuste y evaluación usan inicializaciones y datos distintos. Por celda, la validación del evento y la prueba terminal usan generadores separados. La misma etiqueta de semilla empareja inicialización y datos entre condiciones comparables.
- **Arquitecturas.** Atención de dos cabezas de ancho total 24 con LayerNorm pre-norm, residual, MLP y lectura terminal. LSTM de ancho 22 que procesa también la consulta. Se prueban absoluta aprendida, sinusoidal, RoPE y ALiBi y dos bloques globales o con un primer bloque causal. El modelo posicional puede aprender un atajo porque \(d\) está fijo en entrenamiento. Absoluta además añade parámetros. La prueba fuera de la distancia de entrenamiento se calcula por variante, con las mismas semillas, tamaños y tasas de la ampliación exploratoria.
- **Intervenciones.** Para amplificar solo la marca, multiplicamos su gradiente después del clipping por \(129/33\) en largo. Para el control inverso se aplica \(33/129\) en corto. Misma tasa, forward e inicialización en cada par. Los controles de temperatura cruzan \(\beta(n)\) en el forward con el factor aplicado al gradiente que atraviesa Q/K. El control solo-forward usa la temperatura en la salida y cancela su factor directo en la derivada mediante un hook. El control solo-backward deja intacta la distribución de atención en un estado fijo y reescala Q/K antes del clipping. Estos son contrafactuales del algoritmo, con trayectorias distintas tras actualizar. Chrono cambia las compuertas de entrada y olvido. El piloto incluye un control que cambia solo el sesgo de olvido.
- **Recuperación asociativa multiconsulta.** Cuatro consultas seleccionadas sin reemplazo en el sufijo de 24 posiciones. Claves distintas en cada secuencia, con diccionario fijo de 256 vectores aleatorios normalizados y ocho valores independientes. La clave y el valor ocupan dos campos de la misma posición. Las claves, valores y consultas del sufijo se acoplan entre longitudes. El modelo aprende las proyecciones de consulta y clave que comparten el diccionario fijo. Se mide exactitud por consulta. Esto cambia la selección de una marca visible a una coincidencia entre representaciones. El diseño evita un circuito de inducción que tuviera que unir primero tokens adyacentes.
- **Estimando.** Lote de 32, clipping global de norma a uno, validación cada 25 actualizaciones en la ampliación y prueba al completar el presupuesto. El tiempo del evento es la segunda validación consecutiva con exactitud al menos del 90 %. La RMST empírica es la media del tiempo truncado al presupuesto común, con los sucesos que lo exceden censurados administrativamente. Un evento justo en el presupuesto se distingue de una censura. Los intervalos percentiles remuestrean semillas completas y conservan el emparejamiento. Las celdas a tasa ajustada estiman el resultado **condicionado** a las elecciones de la malla, y el intervalo omite incertidumbre del ajuste. Los controles adicionales se diseñaron con el piloto a la vista. Los IC son descriptivos y no se corrigen por multiplicidad. Los tiempos para umbrales del 80 % y 95 % quedan en el resumen auditable.

## 5. Resultados

<!-- INICIO CIFRAS VERIFICADAS -->

Dos índices consultados el 3 de diciembre de 2026 registran 129.705 citas en OpenAlex y 302.129 en Google Scholar. Los recuentos corresponden al artículo completo y a coberturas distintas. Semantic Scholar limitó las consultas y se omite su cifra. [OpenAlex](results/final/openalex_verified.json) · [Google Scholar](results/final/scholar_verified.json).

El piloto incluye 16 corridas de ajuste, 540 de la malla, 80 de sensibilidad de arquitectura y 20 de tasa. La ampliación incluye 408 corridas de ajuste, 340 con tasa elegida, 200 con tasa de referencia, 180 de malla fresca y 480 de posición y profundidad, además de 170 de mecanismos. Se usaron 3 semillas de ajuste por tasa y 10 de evaluación por celda.

### Tiempo hasta dos confirmaciones del 90 %

| Comparación (pasos restringidos) | Adam, Δ [IC] | SGD, Δ [IC] |
|---|---:|---:|
| Atención, añadir distractores con ajuste por celda | 45,0 [−56,3, 113,8] | 311,2 [263,7, 381,3] |
| Atención, efecto de longitud a d=4 con ajuste por celda | 102,5 [77,5, 135,0] | 297,5 [250,0, 362,5] |
| Atención, efecto de longitud a d=24 con ajuste por celda | −12,5 [−205,0, 110,0] | 325,0 [272,5, 405,0] |
| Atención, aumentar distancia con ajuste por celda | 50,0 [−18,8, 156,3] | 11,2 [−6,3, 28,8] |
| Atención, añadir distractores con tasa fija | 96,2 [80,0, 117,5] | 405,0 [333,7, 498,8] |
| Atención, añadir distractores en la malla fresca | 87,5 [72,5, 103,4] | 399,2 [331,6, 485,0] |
| Atención, aumentar distancia en la malla fresca | −3,3 [−15,0, 6,7] | 1,7 [−10,0, 15,9] |
| LSTM estándar, añadir distractores | −1,2 [−3,8, 0,0] | 0,0 [0,0, 0,0] |
| LSTM estándar, aumentar distancia | 916,2 [905,0, 925,0] | 897,5 [890,0, 905,0] |
| Chrono menos estándar a distancia larga | −843,8 [−862,5, −823,7] | −766,2 [−787,5, −745,0] |
| Chrono menos estándar a distancia larga, tasa fija | −843,8 [−862,5, −823,7] | −511,2 [−566,3, −460,0] |
| Escala log menos base, largo y tasa fija | 63,8 [2,5, 156,3] | −113,8 [−131,3, −97,5] |
| Escala log solo hacia delante, tasa fija | 50,0 [12,5, 92,5] | −42,5 [−60,0, −22,5] |
| Escala log solo en la derivada del logit, tasa fija | −7,5 [−18,8, 1,3] | −77,5 [−102,5, −56,2] |
| Escala log menos base, largo y tasas ajustadas | 63,8 [2,5, 156,3] | −22,5 [−48,8, 3,8] |
| Amplificar gradiente de marca en largo | −2,5 [−7,5, 0,0] | −25,0 [−33,8, −16,2] |
| Atenuar gradiente de marca en corto | 0,0 [0,0, 0,0] | −1,2 [−3,8, 0,0] |
| Recuperación asociativa, añadir distractores | 25,0 [25,0, 25,0] | 137,5 [127,5, 147,5] |
| Recuperación asociativa, escala log en largo | −2,5 [−7,5, 0,0] | −25,0 [−50,0, 0,0] |
| Recuperación asociativa, escala log en largo con tasa común | −2,5 [−7,5, 0,0] | −42,5 [−50,0, −35,0] |

IC percentiles del 95 % por remuestreo de semillas emparejadas. Las comparaciones promedian distancias o longitudes dentro de cada semilla cuando corresponda. En la tarea con marca el horizonte es 1.000 pasos y en recuperación asociativa es 1.400.

| Tasa ajustada | Adam, eventos / total | SGD, eventos / total |
|---|---:|---:|
| Atención base | 39/40 | 40/40 |
| LSTM estándar, distancia corta | 20/20 | 20/20 |
| LSTM estándar, distancia larga | 0/20 | 0/20 |
| Chrono, distancia larga | 20/20 | 20/20 |
| Recuperación base, corto | 10/10 | 10/10 |
| Recuperación base, largo | 10/10 | 10/10 |
| Recuperación con escala log, largo | 10/10 | 10/10 |

Con SGD a tasa fija, el rescate medio de la marca equivale al **6,2 %** del contraste de longitud. Los cocientes por semilla van de 0,0 % a 13,8 %.

La mediana emparejada del contraste de longitud ajustado con Adam es 100,0 pasos. Los intervalos y las medias por distancia conservan la corrida censurada.

| Sensibilidad al umbral, tasa ajustada | Adam, Δ a 80 % / 95 % | SGD, Δ a 80 % / 95 % |
|---|---:|---:|
| Atención, longitud | 93,8 / 45,0 | 306,2 / 311,2 |
| LSTM estándar, distancia | 920,0 / 916,2 | 900,0 / 896,2 |

### Posición y profundidad con tasa fija

| Variante | Δ distancia a n=128, SGD [IC] | Δ longitud, Adam / SGD | Prueba en distancia nueva / sin marca, Adam |
|---|---:|---:|---:|
| Sin posición | 5,0 [−20,0, 35,0] | 87,5 / 399,2 | 100,0 % / 12,7 % |
| Absoluta | −42,5 [−97,5, 12,5] | 71,2 / 348,8 | 59,6 % / 46,5 % |
| Sinusoidal | 160,0 [45,0, 275,0] | 100,0 / 420,0 | 75,3 % / 21,2 % |
| RoPE | 17,5 [−47,5, 82,5] | 25,0 / 255,0 | 42,5 % / 16,3 % |
| ALiBi | 217,5 [177,5, 262,5] | 23,8 / 93,8 | 98,4 % / 13,5 % |
| Dos capas causales | −15,0 [−37,5, 7,5] | 73,8 / 360,0 | 99,9 % / 13,4 % |
| Dos capas globales | −10,0 [−32,5, 10,0] | 71,2 / 365,0 | 100,0 % / 13,1 % |

### Escala del gradiente y de la actualización

A distancia corta, el cociente largo/corto de normas medias es **0,256** para el gradiente de la marca, 1,080 para el gradiente de la proyección K compartida, 0,256 para la actualización de marca con SGD y 0,999 con Adam. La razón largo/corto del diagnóstico señal/dispersión por ejemplo de la marca es 1,002. La amplificación aplicada a la marca en el contexto largo multiplica la norma de su primera actualización por 3,909 con SGD y por 1,001 con Adam.

En el LSTM del piloto el cociente de normas a n=32 entre d=24 y d=4 fue 0,000185. El control que altera solo el sesgo de olvido multiplicó la norma inicial a distancia larga por 4625,6.

Pasos del control determinista con un único margen entrenable y objetivo de masa 1/2.

| N | SGD | Adam |
|---:|---:|---:|
| 16 | 103 | 11 |
| 32 | 176 | 14 |
| 64 | 313 | 17 |
| 128 | 578 | 19 |
| 256 | 1099 | 22 |
| 512 | 2131 | 24 |

<!-- FIN CIFRAS VERIFICADAS -->

- **Fig. 1. Longitud, distancia y censura.** Fracción de semillas que sigue pendiente de confirmar el umbral bajo las tasas elegidas por celda. Los signos + indican censura administrativa. Las líneas punteadas son chrono a distancia larga. [Figura vectorial](results/final/fig1_aprendizaje.pdf).
- **Fig. 2. Intervenciones de marca y temperatura.** El primer panel muestra razones por semilla y su media. El segundo muestra diferencias de pasos por semilla y medias con IC emparejados. Un valor negativo indica que la intervención aceleró la confirmación. [Figura vectorial](results/final/fig2_intervenciones.pdf).
- **Fig. 3. Control escalar y generalización posicional.** Izquierda, dinámica del margen con valores congelados. Derecha, prueba terminal con Adam a tasa fija. Cada punto es una media por celda y la raya vertical resume las celdas de cada variante. La referencia punteada marca la exactitud del predictor uniforme. [Figura vectorial](results/final/fig3_controles.pdf).

[Resumen numérico completo](results/final/summary.json).

## 6. Interpretación y límites

El coste de añadir distractores es claro a tasa fija y con SGD tras ajustar por celda. Con Adam, el resultado de tasa ajustada depende de la distancia y la selección en la malla. La corrida censurada en el contexto corto eleva su media restringida y atenúa el contraste agregado. La simetría del sistema base predice igualdad **en distribución** a tasa común entre distancias. Elegir tasas distintas con pocas semillas puede romper esa igualdad en el procedimiento empírico. Mantener en el texto los resultados a tasa fija y los ajustados permite ver esta sensibilidad.

El contraste de olvido es más fuerte dentro de la LSTM que al comparar dos arquitecturas. Una LSTM con memoria ajustada a la escala de interés aprende a distancia larga bajo el mismo grafo y la ventaja frente a la estándar persiste a tasa común. La variante chrono predispone al modelo a las escalas de la tarea. La apertura de compuertas cambia también contenido de estado, saturación y escritura. El producto directo y el control de sesgo permiten una interpretación mecanística parcial.

Los resultados de la marca admiten una conclusión causal acotada. En esas parejas de corridas el tratamiento es cambiar solo la actualización de un parámetro. Con SGD compensa buena parte de su déficit de norma en el primer paso y explica una fracción pequeña de la demora observable bajo esta intervención. Atenuar la marca en el contexto corto tampoco recrea el problema largo. Pueden importar los gradientes de proyecciones compartidas, el margen objetivo frente a claves erróneas, el crédito por valor, el clipping y la historia de actualizaciones. La fracción rescatada es un cociente de dos contrastes de tiempos restringidos y depende del tratamiento elegido. La mediación sobre una trayectoria natural queda abierta.

Con SGD, la escala logarítmica completa reduce el tiempo a tasa fija, con un efecto menor al ajustar cada variante. El control que cambia solo el multiplicador hacia Q/K produce un rescate mayor que agudizar solo la pasada hacia delante a la tasa fija. Con Adam, la escala logarítmica completa retrasa la tarea con marca, y la rama que cambia solo Q/K tiene un intervalo que incluye cero. La temperatura modifica a la vez selección y derivadas. Las intervenciones cruzadas separan el multiplicador explícito de Q/K y el cambio de distribución softmax. La rama solo-forward conserva los efectos de la distribución de atención sobre V, sobre el gradiente por logits y sobre la pérdida. El mayor coste con más claves en recuperación asociativa aporta validez dentro de un segundo tipo de recuperación. El efecto del reescalado en esa tarea requiere comparar a tasa igual, dado que el ajuste independiente puede escoger tasas diferentes.

ALiBi hace visible un coste de distancia incluso con una arista directa. Las tasas son comunes y la prueba de traslado muestra si un mejor tiempo dentro de distancia convive con peor generalización. Dos capas causales permiten usar prefijos y dos globales preservan simetría. Se controla la arquitectura y el número de parámetros entre las dos máscaras. El contraste causal versus global sigue cambiando los vecinos a los que atiende cada posición.

**Lo que aún bajaría la nota:** afirmar que Adam elimina o que por sí solo explica la diferencia de longitud, extrapolar la ley escalar a redes profundas, sumar los dos controles de temperatura como si sus efectos fueran lineales, tratar la censura como fallo permanente o comparar familias por eficiencia usando solo pasos. Los resultados se limitan a inicialización aleatoria, secuencias y vocabularios cortos, proyecciones pequeñas y dos tareas controladas. El presupuesto iguala actualizaciones y secuencias por lote. Los tokens y FLOPs por actualización cambian. Las tasas de algunas celdas quedan en un extremo de la malla, por lo que la comparación apoya sensibilidad dentro de un conjunto predefinido de tasas. Los intervalos con todas las corridas censuradas o con idéntico tiempo observado pueden ser estrechos aunque la cola real sea desconocida. El entrenamiento del LSTM en recuperación asociativa y una comparación con SSM quedan fuera del diseño ejecutado.

## 7. Evaluación conservadora y plan LNCS

| Criterio | Nota orientativa | Qué podría restar |
|---|---:|---|
| Autoridad y recepción | 14/15 | El recuento es del artículo, y las citas docentes proceden de ediciones concretas. |
| Especificidad en deep learning | 10/10 | La cadena causal usa Q/K/V, softmax, residual, BPTT, compuertas y Adam. |
| Profundidad de razonamiento y evidencia | 27/30 | La mediación es local a una parametrización y la recuperación asociativa simplifica el formato de tokens. |
| Rigor y evaluación crítica | 17/20 | Pocas semillas de ajuste, malla discreta, censura y controles diseñados tras conocer el piloto. |
| Perspectiva y sorpresa | 8/10 | El patrón de rescate parcial y el cruce forward/backward son propios del estudio. La explicación por dilución tiene precedentes cercanos. |
| Calidad del informe | 12/15 | El dossier y las figuras están listos. Falta editar, maquetar y revisar el manuscrito LNCS. |
| **Total** | **88/100** | Juicio orientativo del tema y la evidencia disponible. |

**Cuatro páginas principales**

1. **Pág. 1. Afirmación, recepción y pregunta.** Introducir la cita y Tabla 1 de Vaswani en un párrafo. Contrastar D2L, Bishop y Hahn, y definir camino, \(n\), \(d\) y tiempo a umbral.
2. **Pág. 2. Derivación y predicciones.** Mostrar el jacobiano por ocurrencia, el producto de olvido y la predicción escalar en un recuadro breve. Remitir la extensión de dos capas y los detalles de Adam al material de soporte.
3. **Pág. 3. Diseño y resultado principal.** Explicar acoplamiento, separación de semillas y censura. Remitir a Fig. 1 y Tabla 1. Reservar las cifras del ajuste por celda y a tasa fija para cuatro filas centrales.
4. **Pág. 4. Mecanismo, alcance y decisión.** Usar Fig. 2 para la magnitud de la intervención, contrastar con chrono y con recuperación asociativa. Cerrar con un límite de extrapolación y una frase explícita de refinamiento.

**Cuatro páginas adicionales.** Página A1 para Fig. 1 con curvas de confirmación y leyenda de censura. A2 para Figs. 2 y 3, con la prueba posicional como panel secundario. A3 para Tabla 1 de contrastes, tasas, eventos y un resumen de condiciones. A4 para referencias, seleccionando las más próximas al argumento. La malla completa y el mapa bibliográfico quedan disponibles con el código.

| Persona | Entrega |
|---|---|
| 1. Afirmación y recepción | Texto y bibliografía, con anclas de las cuatro ediciones y actualización de OpenAlex antes del envío. |
| 2. Teoría | Revisar a mano Jacobianos, cota causal y modelo escalar. Validar que los supuestos queden junto a las fórmulas. |
| 3. Experimentos Transformer | Auditar generador y traslado, explicar las dos máscaras, resumir recuperación asociativa y límites de temperatura. |
| 4. LSTM y optimizadores | Revisar escala chrono, control de sesgo, intervención bidireccional y distinción entre actualización y gradiente. |
| 5. Estadística, figuras y edición | Verificar cifras desde JSON, revisar censura, editar y comprobar físicamente las páginas LNCS. |

## 8. Reproducción

Desde esta carpeta, con el Python del entorno facilitado. Los comandos conservan resultados válidos y solo calculan configuraciones faltantes. Las fases adicionales comparten las semillas de evaluación del estudio final. La ampliación posicional y su malla base reutilizan el generador del piloto, con semillas frescas y la misma tasa entre sus variantes, por lo que su bloque de comparación tiene flujos de datos propios.

~~~sh
PYTHONDONTWRITEBYTECODE=1 caffeinate -i ../.venv_opt2/bin/python final_experiment.py all --jobs 10
PYTHONDONTWRITEBYTECODE=1 caffeinate -i ../.venv_opt2/bin/python extensions.py grid --jobs 4
PYTHONDONTWRITEBYTECODE=1 caffeinate -i ../.venv_opt2/bin/python extensions.py position --jobs 4
PYTHONDONTWRITEBYTECODE=1 ../.venv_opt2/bin/python final_theory.py
PYTHONDONTWRITEBYTECODE=1 ../.venv_opt2/bin/python verify_all.py --replay
PYTHONDONTWRITEBYTECODE=1 ../.venv_opt2/bin/python plot_final.py
~~~

[Salida de verificación](results/final/verification.log) · [Tasas seleccionadas](results/final/selected_rates.json) · [Controles float64](results/final/theory.json). El verificador comprueba los tiempos desde cada curva, reconstruye la selección, exige cobertura exacta de las etapas finales, vuelve a calcular las pruebas float64 y compara los bloques de cifras de los dos informes. Las notas de calificación son juicio editorial y los recuentos bibliométricos provienen de sus extractos fechados.
