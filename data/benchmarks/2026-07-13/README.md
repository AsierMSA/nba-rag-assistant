# Benchmarks NBA RAG Assistant — 2026-07-13

## Entorno

- Revision base: `4847c4b` más cambios locales de esta ejecución.
- Sistema: Fedora Linux 44, kernel 7.0.9.
- CPU: Intel Core i7-13620H, 16 hilos visibles.
- Python: 3.14.4.
- Backend vectorial: Qdrant local.
- Embeddings: `google:auto-free` resuelto contra el índice Gemini existente.
- Generación: `qwen2.5:3b-instruct`, perfil `precise`, temperatura 0.

## Resultados

| Comprobación | Resultado | Latencia |
|---|---:|---:|
| Suite automatizada | 103/103 OK | 2.54 s |
| Planner NBA | 22/22 OK; 14/14 intents | media 13.2 ms; p95 18.7 ms |
| Retrieval híbrido | 14/14 OK | media 0.930 s; p95 1.476 s |
| QA retrieval-only | 4/4 OK | total 4.95 s |
| QA generativo | 4/4 OK | total 227.28 s |
| Determinismo de retrieval, 3 runs | 12/12 OK; contexto idéntico 4/4 | media 0.69 s |
| Repetibilidad generativa, 3 runs, seed 42 | 12/12 respuestas válidas | media 26.59 s |

Métricas de retrieval: Hit@k 1.000, Precision@k 0.929, Context Recall
1.000, MRR 0.964 y nDCG 0.949. Frente a FTS5, el sistema híbrido obtiene
`+0.274` de Context Recall y `+0.107` de MRR, con 6 victorias, 8 empates y
0 derrotas pareadas.

## Interpretación del determinismo

La recuperación sí es determinista en esta muestra: las tres ejecuciones de
cada una de las cuatro preguntas devolvieron exactamente la misma firma de
contexto.

La generación no es idéntica byte a byte en este entorno, incluso fijando
`temperature=0` y `seed=42`: 0/4 preguntas conservaron el mismo hash textual en
las tres ejecuciones. Todas las respuestas superaron los criterios funcionales,
pero la similitud textual mínima media fue 0.204. Por tanto, el resultado que se
puede afirmar es **estabilidad de evidencia y calidad funcional**, no identidad
literal de la redacción producida por Ollama sobre CPU.

Durante el diagnóstico se corrigió un falso negativo del caso `traveling_rule`:
la respuesta usaba las variantes válidas «violación de paso» y «pie pivote»,
mientras el caso exigía literalmente «pasos» y «pie de pivote». La configuración
final acepta ambas formulaciones sin relajar el concepto evaluado.

## Artefactos

- `retrieval.json`: informe estructurado completo, intervalos y casos.
- `retrieval.md`: resumen generado por el benchmark.
- `planner.json`: matriz y métricas del planner.
- `qa_retrieval_only.log`: comprobación QA sin generación.
- `qa_full.log`: comprobación QA con Ollama.
- `determinism_retrieval.log`: firmas repetidas de contexto.
- `determinism_full.log`: diagnóstico inicial sin semilla explícita.
- `determinism_seeded.log`: ejecución final con seed 42 y criterios corregidos.
