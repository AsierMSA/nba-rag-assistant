# Evaluacion del sistema RAG

## Objetivo

La evaluacion mide la precision del asistente en dos capas:

1. Recuperacion documental: si el sistema encuentra los fragmentos correctos del CBA y del reglamento NBA.
2. Respuesta final: si el LLM local usa esos fragmentos para responder con citas y sin contradicciones evidentes.

Esta separacion es importante porque un RAG puede recuperar muy bien y aun asi fallar en la generacion por alucinaciones, truncamientos o mala obediencia del modelo.

## Benchmarks y metricas relacionadas

No existe un unico "MMLU de RAG" universal, pero si hay benchmarks y marcos de evaluacion consolidados:

- RAGAS evalua pipelines RAG con metricas como faithfulness, answer relevancy, context precision y context recall.
- ARES evalua context relevance, answer faithfulness y answer relevance usando jueces automaticos ajustados con pocos datos anotados.
- RAGBench propone un benchmark amplio para RAG con ejemplos etiquetados y metricas explicables.
- BEIR es una referencia clasica para retrieval y usa metricas como nDCG, MRR, Recall y Precision.

Referencias:

- RAGAS: https://arxiv.org/abs/2309.15217
- ARES: https://arxiv.org/abs/2311.09476
- RAGBench: https://arxiv.org/abs/2407.11005
- BEIR: https://arxiv.org/abs/2104.08663

## Configuracion evaluada

Fecha de ejecucion: 2026-07-04.

Corpus indexado:

- `CBA_removed.pdf`: 1495 chunks.
- `Official-2025-26-NBA-Playing-Rules_removed.pdf`: 286 chunks.
- Total: 1781 chunks.

Backend vectorial:

- Qdrant local en `http://127.0.0.1:6333`.
- Coleccion: `nba_chunks`.
- Modelo de embeddings: `google:gemini-embedding-001`.

Generacion:

- Ollama local.
- Modelo principal evaluado: `gemma3:4b`.
- Perfil: `precise`.

## Metricas

Para retrieval se usan los casos de `config/retrieval_eval.json`.

El conjunto ampliado contiene 14 consultas y separa dificultad y fenómeno
evaluado (`definition`, `paraphrase`, `comparison`, `bilingual`, `temporal` y
`adversarial`). Esta estratificación evita que una media global alta oculte
fallos sistemáticos en reformulaciones, consultas inglés/español o premisas
incorrectas.

- `Hit@k`: al menos un chunk relevante aparece en el top-k.
- `Precision@k`: proporcion de chunks relevantes en el top-k.
- `Context Recall`: proporcion de terminos esperados presentes en el contexto recuperado.
- `MRR`: posicion del primer chunk relevante.
- `nDCG`: calidad del orden del ranking.
- `Pass rate estricto`: casos que cumplen fuente y todos los terminos esperados.
- IC bootstrap del 95 %: incertidumbre de las métricas macro al remuestrear
  consultas con una semilla reproducible.
- Latencia p50/p95: rendimiento típico y de cola.
- Comparación pareada: victorias, empates y derrotas por consulta frente a
  SQLite FTS5/BM25, además del delta de cada métrica.

El comando recomendado para generar artefactos reutilizables en la memoria es:

```bash
python scripts/evaluate_retrieval.py --vector-backend qdrant --compare-fts \
  --request-delay 0 --json-out data/benchmark_retrieval.json \
  --markdown-out data/benchmark_retrieval.md
```

También se soportan ablaciones controladas con `--no-hybrid`, `--no-mmr`,
`--mmr-lambda`, `--fts-candidates` y `--rrf-k`. Esto permite atribuir las mejoras
a componentes concretos en lugar de comparar solo el sistema completo.

Para QA se usan los casos de `config/qa_eval.json`.

- Fuente esperada recuperada.
- Terminos obligatorios con equivalencias bilingues controladas.
- Terminos prohibidos para detectar errores conocidos.
- Presencia de citas `[Fuente N]` dentro del rango de fuentes recuperadas.

Para determinismo/repetibilidad se repiten las mismas preguntas en ejecuciones
independientes, sin historial conversacional, usando `scripts/evaluate_determinism.py`.
La prueba distingue entre estabilidad del contexto recuperado y estabilidad de la
respuesta generada, porque los LLM no garantizan salidas textualmente identicas
aunque reciban el mismo prompt.

- Contextos distintos por pregunta: variacion del top-k recuperado.
- Respuestas distintas por pregunta: variacion textual de la salida del LLM.
- Similitud textual minima: menor similitud par-a-par entre respuestas repetidas.
- Ejecuciones OK: porcentaje de respuestas que siguen cumpliendo los checks QA.

## Resultados

### Retrieval RAG con Qdrant + Gemini

> Los resultados numéricos de esta sección corresponden al conjunto histórico
> de 8 casos ejecutado el 4 de julio de 2026. Tras ampliar el benchmark a 14
> casos deben regenerarse con el comando anterior antes de usarlos como
> resultado final de la memoria.

Comando:

```bash
.venv/bin/python scripts/evaluate_retrieval.py --vector-backend qdrant --request-delay 0
```

Resultado:

- Pass rate estricto: 8/8, 100.0%.
- `Hit@k`: 1.000.
- `Precision@k`: 0.969.
- `Context Recall`: 1.000.
- `MRR`: 1.000.
- `nDCG`: 0.996.
- Latencia media: 1.113 s.

Interpretacion: la recuperacion documental es muy fuerte en el conjunto de prueba. El sistema encuentra la fuente correcta y los terminos esperados en todos los casos. La precision no es exactamente 1.0 porque algunos top-k incluyen chunks complementarios no marcados como relevantes por el benchmark, pero el primer resultado relevante aparece siempre arriba (`MRR=1.0`).

### Linea base lexical SQLite FTS5/BM25

Comando:

```bash
.venv/bin/python scripts/evaluate_retrieval.py --fts-only --request-delay 0
```

Resultado:

- Pass rate estricto: 5/8, 62.5%.
- `Hit@k`: 0.875.
- `Precision@k`: 0.875.
- `Context Recall`: 0.771.
- `MRR`: 0.875.
- `nDCG`: 0.875.
- Latencia media: 0.039 s.

Interpretacion: la busqueda lexical es muy rapida y sirve como baseline, pero pierde casos que requieren sinonimia o relacion semantica, como `luxury tax` frente a `Tax Level` o preguntas reformuladas.

### QA retrieval-only

Comando:

```bash
.venv/bin/python scripts/evaluate_answers.py --vector-backend qdrant --retrieval-only --request-delay 0
```

Resultado:

- 4/4 casos OK, 100.0%.

Interpretacion: cuando se evalua solo si el contexto correcto llega al generador, el sistema responde perfectamente en este subconjunto.

### QA end-to-end con generacion local

Comando:

```bash
.venv/bin/python scripts/evaluate_answers.py --vector-backend qdrant --model gemma3:4b --profile precise --request-delay 0
```

Resultado observado:

- 2/4 casos OK, 50.0%.
- Tiempo total: 60.78 s.

Casos OK:

- `salary_cap_definition`
- `current_cba`

Casos fallidos:

- `luxury_tax_vs_salary_cap`: el modelo genero una respuesta truncada (`El [Fuente 1]`), por lo que no incluyo los terminos obligatorios.
- `traveling_rule`: la respuesta no incluyo una de las equivalencias configuradas para `pie de pivote` / `pivot foot` y la formulacion fue imprecisa.

Observacion cualitativa: en ejecuciones previas se detecto tambien una alucinacion en la pregunta sobre vigencia del CBA, donde el modelo mezclaba el `2017 CBA` con el `Agreement` de 2023. Se endurecio el prompt y el benchmark para detectar esa confusion.

### Determinismo observado del RAG

Comando:

```bash
.venv/bin/python scripts/evaluate_determinism.py --vector-backend qdrant --model gemma3:4b --profile precise --runs 3 --request-delay 0
```

Resultado observado:

- Ejecuciones OK: 8/12, 66.7%.
- Preguntas con mismo contexto recuperado: 4/4, 100.0%.
- Preguntas con respuesta textual identica: 0/4, 0.0%.
- Similitud textual minima media: 0.559.
- Latencia media por ejecucion: 15.72 s.

Detalle por caso:

- `salary_cap_definition`: contexto identico en las 3 ejecuciones y 3/3 respuestas OK.
- `luxury_tax_vs_salary_cap`: contexto identico en las 3 ejecuciones y 3/3 respuestas OK.
- `traveling_rule`: contexto identico en las 3 ejecuciones, pero 0/3 respuestas OK por omitir la referencia esperada al pie de pivote/pivot foot.
- `current_cba`: contexto identico en las 3 ejecuciones y 2/3 respuestas OK; una respuesta volvio a mezclar el 2017 CBA con la vigencia del Agreement de 2023.

Interpretacion: la parte RAG estricta es muy repetible en esta prueba. Para la
misma pregunta, el sistema recupero exactamente el mismo conjunto de fuentes en
todos los casos, lo que indica que el indexado, Qdrant, la normalizacion de
consulta y el ranking son estables en el entorno local evaluado. La variacion
aparece en la etapa generativa: `gemma3:4b`, aun con el perfil `precise` y
temperatura baja (`0.05`), no produce respuestas textualmente identicas y puede
omitir algun termino clave o reformular de forma imprecisa.

Esto no invalida el sistema: confirma una propiedad esperable de los LLM. El
resultado positivo para el TFM es que el componente de recuperacion se comporta
de forma determinista en la muestra, y que los errores residuales estan
localizados en la generacion. Para reducir la variabilidad se podria fijar
temperatura `0.0`, usar un modelo mas fuerte, aumentar el numero de repeticiones
del benchmark, anadir una etapa de validacion posterior o devolver una respuesta
regenerada cuando falten terminos/citas obligatorias.

### Planner NBA vivo

Comando:

```bash
.venv/bin/python scripts/evaluate_nba_planner.py
```

Resultado:

- Accuracy global: 16/16, 100.0%.
- Cobertura de intents: 14/14, 100.0%.
- Latencia media: 12.4 ms.
- p95: 18.6 ms.
- max: 40.1 ms.

## Conclusion

El componente de recuperacion RAG es muy bueno en el benchmark local: 100% de pass rate estricto, `Hit@k=1.0`, `Context Recall=1.0`, `MRR=1.0` y `nDCG=0.996`. Frente a la baseline lexical, Qdrant + Gemini mejora claramente la cobertura semantica, pasando de 62.5% a 100% en los casos estrictos.

La prueba de determinismo refuerza esta conclusion: al repetir las mismas preguntas en ejecuciones independientes, el contexto recuperado fue el mismo en 4/4 casos. Por tanto, el RAG es estable en la recuperacion; lo no determinista se concentra en la formulacion final del LLM, que no siempre produce salidas identicas ni igualmente completas.

El punto debil actual no esta en el retrieval, sino en la generacion local end-to-end. Con `gemma3:4b` el QA completo alcanza 50% en el conjunto estricto actual, debido a truncamientos y formulaciones imprecisas. Para el TFM conviene presentar el sistema como un RAG con recuperacion documental robusta y una generacion local funcional pero todavia mejorable. La mejora prioritaria seria sustituir o reforzar el generador, usar un reranker/validador de respuesta, o anadir una etapa de verificacion de faithfulness antes de devolver la respuesta.

Las lineas de trabajo futuro se detallan en `docs/tfm/mejoras_futuras.md`, con
prioridad en generacion, validacion de respuestas, ampliacion de la evaluacion,
reranking, versionado de fuentes, observabilidad y mejoras de experiencia de
usuario.
