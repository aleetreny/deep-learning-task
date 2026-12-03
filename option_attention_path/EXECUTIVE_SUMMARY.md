# COMP0090 · Recomendación de tema

**Sí. Elijamos la afirmación de Vaswani et al. sobre caminos cortos y aprendizaje de dependencias largas.** El enlace directo permite que la información llegue en un salto. Su peso, la competencia entre claves y la forma de actualizar los parámetros condicionan la velocidad con la que el modelo aprende a usarlo. En el LSTM, cambiar la inicialización de las compuertas permitió recuperar a distancia larga con el mismo grafo. [Artículo, NeurIPS 2017, §4](https://papers.neurips.cc/paper_files/paper/2017/file/3f5ee243547dee91fbd053c1c4a845aa-Paper.pdf#page=6).

<!-- INICIO CIFRAS VERIFICADAS -->

- **Más distractores, mismo salto.** Con tasas ajustadas por condición, el retraso en pasos fue 45,0 [−56,3, 113,8] con Adam y 311,2 [263,7, 381,3] con SGD.
- **Intervención sobre el gradiente de la marca.** Con tasa fija y sin tocar la pasada hacia delante, el cambio en contexto largo fue −2,5 [−7,5, 0,0] con Adam y −25,0 [−33,8, −16,2] con SGD. El cambio con SGD recuperó el 6,2 % del retraso a tasa fija.
- **Recuperación asociativa.** El coste de añadir claves distractoras fue 25,0 [25,0, 25,0] con Adam y 137,5 [127,5, 147,5] con SGD.

Entre corchetes, IC percentiles del 95 % para diferencias emparejadas en pasos restringidos.

<!-- FIN CIFRAS VERIFICADAS -->

El resultado que vale la pena defender en clase es el rescate parcial. Con SGD, multiplicar el gradiente de la marca recupera una parte pequeña de la demora del contexto largo. Adam ya compensa casi toda la escala de ese primer paso. La comparación ajustada de Adam es sensible a la distancia y a la tasa elegida. Las rutas compartidas y la competencia posterior siguen abiertas como explicación.

La literatura ya demuestra dilución con softmax y propone temperatura logarítmica y atención dispersa. La aportación del grupo es el contraste que mide cuánto aprendizaje se recupera al intervenir solo sobre el gradiente de la marca, con control inverso y una prueba independiente en recuperación asociativa. [Hahn](https://aclanthology.org/2020.tacl-1.11/) · [Hoffmann et al.](https://proceedings.mlr.press/v235/hoffmann24a.html) · [Vasylenko et al.](https://openreview.net/pdf/69c97d1b2a0347f521c8e70a59a95ade4ba8c314.pdf).

Para el LNCS, centrar el texto en una derivación, el factorial ajustado y fijo, y la intervención bidireccional. Dejar la malla posicional y el control escalar en figuras o material de soporte. Lo que más puede restar es presentar una tarea sintética desde inicialización aleatoria como un veredicto sobre Transformers y LSTMs en general. [Informe completo](REPORT_FINAL.md).
