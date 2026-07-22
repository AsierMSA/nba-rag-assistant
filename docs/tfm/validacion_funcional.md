# Validacion funcional y trazabilidad del NBA RAG Assistant

## Objetivo y alcance

Este documento registra de forma reproducible el estado funcional del sistema y
la evidencia usada para aceptar cada bloque. Separa tres conceptos que no deben
confundirse en la memoria:

- verificacion estatica: sintaxis, contratos y configuracion;
- pruebas automatizadas: comportamiento aislado y regresiones;
- pruebas de integracion: interaccion entre API, interfaz, Qdrant y servicios
  externos.

La ejecucion documentada se realizo el 10 de julio de 2026 sobre Windows, desde
la rama `main`, tomando como base el commit `608f9c4` y la revision funcional
posterior descrita aqui.

## Arquitectura bajo prueba

| Capa | Responsabilidad | Implementacion principal |
|---|---|---|
| Ingesta oficial | Extraer, dividir e indexar CBA y reglas NBA | `scripts/ingest_docs.py`, `document_processing.py` |
| Ingesta de usuario | Streaming, hash, versionado y lotes | `ragcore/api.py` |
| Persistencia lexical | Estado incremental y FTS5 | `ragcore/sqlite_store.py` |
| Persistencia vectorial | Coleccion, payloads, filtros y busqueda | `ragcore/qdrant_store.py` |
| Retrieval | Expansion, fusion, ranking, MMR y reranking | `rag_core.py` |
| Generacion | Prompt, citas, validacion y regeneracion | `rag_core.py` |
| Datos vivos | Planner determinista y adaptadores NBA API | `ragcore/nba_*.py` |
| Servicio | FastAPI, streaming NDJSON y estado | `ragcore/api.py` |
| Interfaz | Configuracion, chat, fuentes y subida | `web/index.html`, `web/static/app.js` |

## Entorno de la ejecucion

Durante esta validacion no habia una instancia Qdrant ni un indice SQLite
persistente cargados, y Ollama no estaba disponible. Esto es deliberadamente
visible en la UI como `Indice: SQLite (0 chunks)`. Por tanto:

- no se modifico la coleccion documental funcional del usuario;
- Qdrant se valido con una instancia real en memoria y mocks de fallo;
- el pipeline oficial se valido en modo `--dry-run`;
- las metricas historicas de retrieval y QA no se recalcularon;
- no se hicieron llamadas vivas a NBA Stats API.

Estas limitaciones no se ocultan: impiden afirmar en esta ejecucion que el
retrieval del corpus real mantiene sus metricas historicas. Esa medicion debe
repetirse en el entorno desplegado con sus servicios activos.

### Ejecucion complementaria Fedora — 13 de julio de 2026

La limitacion anterior queda resuelta por una ejecucion posterior sobre Fedora
44 con Qdrant, Gemini y Ollama activos. Los artefactos completos se guardaron en
`data/benchmarks/2026-07-13/`. Resultados principales:

- suite automatizada: 103/103;
- planner NBA: 22/22 y cobertura 14/14 intents;
- retrieval: 14/14, Hit@k 1.000, Context Recall 1.000, MRR 0.964 y nDCG 0.949;
- QA retrieval-only: 4/4;
- QA generativo con `qwen2.5:3b-instruct`: 4/4;
- estabilidad de retrieval: 4/4 preguntas con la misma firma en tres runs;
- generacion con temperatura 0 y seed 42: 12/12 respuestas funcionalmente
  validas, pero 0/4 preguntas con texto literalmente identico en los tres runs.

La conclusion rigurosa es que la evidencia recuperada es determinista en la
muestra, mientras la redaccion de Ollama sobre CPU conserva variabilidad aun con
semilla fija. No debe describirse como determinismo textual completo.

## Matriz de trazabilidad funcional

| Funcionalidad | Criterio de aceptacion | Evidencia | Estado |
|---|---|---|---|
| Chunking estructural | Conserva titulo, seccion, paginas y solapamiento | Tests de `test_rag_core.py` | OK |
| Ingesta incremental oficial | Detecta documentos nuevos/cambiados sin escribir en dry-run | `ingest_docs.py --dry-run` detecta 2 PDFs | OK |
| Subida individual | Registra endpoint y procesa streaming limitado | Tests API y `test_user_documents.py` | OK |
| Subida por lotes | Hasta 10 archivos, exitos y errores independientes | Test de exito parcial y OpenAPI | OK |
| Formatos | PDF, TXT, Markdown y DOCX | Extraccion DOCX automatizada | OK |
| Idempotencia | Misma version completa no recalcula embeddings | Test de hash/configuracion/chunks | OK |
| Reemplazo seguro | Confirma nueva version antes de limpiar la anterior | Qdrant real en memoria | OK |
| Compatibilidad corpus NBA | IDs historicos no cambian | Test de hash BLAKE2 historico | OK |
| Busqueda vectorial | Filtra por modelo y tipo de fuente | Tests Qdrant y retrieval | OK |
| Diversidad MMR | Los candidatos Qdrant incluyen vectores | Test de recuperacion vectorial | OK |
| Documentos genericos | No aplica sinonimos ni prompt NBA | Tests de query y prompt de usuario | OK |
| Citas | Valida rango y anade respaldo valido | Tests de generacion/correccion | OK |
| Planner NBA | Resuelve intent, entidad, fecha, temporada, conferencia, division y ranking | Benchmark offline 22/22 | OK |
| API | Expone las rutas documentadas en OpenAPI y una sonda de vida independiente | Generacion de esquema; `/api/health` pendiente de ejecucion final | Implementado |
| UI | Carga, refleja estado, cambia controles y tema | Navegador local | OK |
| Errores UI | Recupera el formulario y muestra estado final coherente | Prueba sin Ollama/indice | OK tras correccion |

## Resultados cuantitativos

### Suite automatizada

Comando:

```powershell
python -m unittest discover -s tests
```

Resultado observado:

- 101 pruebas ejecutadas;
- 101 correctas;
- 0 fallos;
- tiempo: 14.922 segundos.

La suite incluye una coleccion Qdrant real en memoria. El aviso sobre indices de
payload en modo local es esperado: esos indices solo tienen efecto en el servidor
Qdrant y no representa un fallo.

### Planner NBA

Comando:

```powershell
python scripts/evaluate_nba_planner.py
```

Resultado observado:

- accuracy: 22/22, 100 %;
- cobertura: 14/14 intents registrados;
- latencia media: 18.7 ms;
- p95: 27.5 ms;
- maximo observado: 72.9 ms.

La evaluacion no llama a NBA Stats: valida la interpretacion determinista de la
pregunta antes de cualquier acceso externo.

### Ingesta oficial en seco

Comando:

```powershell
python scripts/ingest_docs.py --dry-run --vector-backend sqlite
```

Resultado observado:

- modelo resuelto en el entorno: `nomic-embed-text`;
- CBA detectado como documento nuevo;
- reglas 2025-26 detectadas como documento nuevo;
- ninguna escritura ni llamada de embeddings realizada.

### Contratos y sintaxis

- `compileall` de `src`, `scripts` y `tests`: OK;
- sintaxis JavaScript con `node --check`: OK;
- OpenAPI generado en la validacion historica: 5 rutas; la version de entrega
  incorpora ademas `GET /api/health`, pendiente de regenerar la evidencia final;
- `git diff --check`: sin errores de whitespace.

## Prueba de interfaz

La API se arranco de forma aislada en `127.0.0.1:8765` y se comprobo mediante un
navegador real:

- carga completa de la pagina y ausencia de errores de consola;
- estado visible `SQLite (0 chunks)` coherente con el entorno;
- selector de fuente con `auto`, reglas, CBA y documentos subidos;
- selector multiple con PDF, TXT, Markdown y DOCX;
- cambios efectivos de perfil, modo, fuente y tema;
- formulario recuperable despues de un error;
- mensaje comprensible cuando Ollama no esta disponible;
- correccion de la linea de progreso a `Consulta no completada` tras el error.

## Procedimiento para validar el despliegue completo

Con Qdrant, Ollama y el indice real activos, ejecutar en este orden:

```powershell
python -m unittest discover -s tests
python scripts/evaluate_nba_planner.py
python scripts/evaluate_retrieval.py --vector-backend qdrant --compare-fts `
  --request-delay 0 --json-out data/benchmark_retrieval.json `
  --markdown-out data/benchmark_retrieval.md
python scripts/evaluate_answers.py --vector-backend qdrant --retrieval-only --request-delay 0
python scripts/evaluate_answers.py --vector-backend qdrant --profile precise --request-delay 0
python scripts/evaluate_determinism.py --vector-backend qdrant --profile precise --runs 3 --request-delay 0
```

Despues debe comprobarse manualmente:

1. una pregunta del reglamento;
2. una pregunta del CBA;
3. una pregunta de datos vivos;
4. una pregunta mixta;
5. la subida y consulta de un documento ajeno a NBA;
6. la sustitucion del mismo archivo por una version nueva;
7. la repeticion del mismo archivo, que debe aparecer como `sin cambios`.

## Criterios de aceptacion para la memoria

El sistema puede considerarse listo para documentar como resultado final cuando:

- la suite automatizada permanece al 100 %;
- el planner mantiene la matriz esperada;
- retrieval y QA se ejecutan sobre el indice real sin errores de infraestructura;
- los informes JSON/Markdown quedan archivados con fecha, modelos y parametros;
- las capturas de la memoria corresponden al mismo commit y configuracion;
- cualquier metrica historica se etiqueta como historica y no se mezcla con una
  ejecucion nueva.

## Limitaciones y amenazas a la validez

- El benchmark local es pequeno y especifico del corpus; no demuestra
  generalizacion universal.
- Los terminos esperados son proxies de relevancia y no sustituyen anotacion
  humana completa.
- La NBA API es externa y puede cambiar disponibilidad o esquema.
- Los modelos locales pueden variar por version, cuantizacion y hardware.
- Una prueba Qdrant en memoria valida semantica de operaciones, pero no mide
  latencia, concurrencia ni persistencia del servidor desplegado.
- Las cifras de impacto ambiental son estimaciones configurables, no mediciones
  electricas directas.

Estas limitaciones deben aparecer junto a los resultados para que la memoria sea
tecnicamente rigurosa y reproducible.
