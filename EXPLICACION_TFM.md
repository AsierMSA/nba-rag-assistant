# Explicacion sencilla de los avances del TFM

Este documento resume el estado actual del proyecto y los cambios realizados,
con lenguaje sencillo para poder explicarlo en una reunion o defensa tecnica.

## 1. Idea general del proyecto

El proyecto es un asistente RAG sobre documentos de la NBA.

RAG significa "Retrieval-Augmented Generation". En terminos simples:

1. Primero se buscan fragmentos relevantes en documentos reales.
2. Luego se pasan esos fragmentos al modelo de lenguaje.
3. El modelo responde usando ese contexto, en vez de responder solo con su
   conocimiento interno.

En este caso, los documentos son PDFs normativos de la NBA:

- El CBA, relacionado con contratos, salary cap, luxury tax, traspasos, etc.
- El reglamento oficial de juego, relacionado con faltas, pasos, reloj de tiro,
  arbitraje, violaciones, etc.

La idea principal es que el asistente no "invente" la respuesta, sino que busque
primero en las fuentes cargadas y cite de donde ha sacado la informacion.

## 2. Estado inicial del proyecto

El proyecto ya tenia una primera version funcional:

- Scripts basicos para hablar con un modelo local mediante Ollama.
- Una carpeta `docs/` con PDFs de normativa NBA.
- Un script de indexacion para convertir PDFs en fragmentos.
- Un script de pregunta-respuesta para consultar los documentos indexados.
- Una base SQLite local para guardar fragmentos y embeddings.

Es decir, ya existia un MVP de RAG local, pero todavia era bastante basico y
necesitaba mejoras de reproducibilidad, control y evaluacion.

## 3. Que hace ahora el flujo RAG

El flujo actual funciona asi:

1. Se leen los PDFs de la carpeta `docs/`.
2. Se extrae el texto de cada PDF con `pdftotext`.
3. El texto se divide en fragmentos mas pequenos, llamados chunks.
4. Cada chunk se transforma en un embedding.
5. Los chunks y sus embeddings se guardan en SQLite.
6. Cuando el usuario hace una pregunta, tambien se calcula un embedding de la
   pregunta.
7. El sistema busca los chunks mas parecidos a la pregunta.
8. Esos chunks se envian al modelo de lenguaje como contexto.
9. El modelo genera una respuesta citando las fuentes recuperadas.

Una forma sencilla de explicarlo:

> El sistema primero busca en los PDFs las partes mas relacionadas con la
> pregunta y luego le pide al modelo que responda solo con esa informacion.

## 4. Mejoras realizadas en la ingesta de documentos

La ingesta es el proceso de preparar los PDFs para que el asistente pueda
consultarlos.

Antes, el script de ingesta era mas limitado. Ahora se ha mejorado bastante.

### 4.1. CLI real para la ingesta

Ahora `scripts/ingest_docs.py` tiene una interfaz de comandos mas completa.

Ejemplos:

```bash
python3 scripts/ingest_docs.py --help
python3 scripts/ingest_docs.py --dry-run
python3 scripts/ingest_docs.py --force
python3 scripts/ingest_docs.py --reset
python3 scripts/ingest_docs.py --chunk-size 1000 --overlap 250
python3 scripts/ingest_docs.py --embedding-model nomic-embed-text
```

Esto permite controlar mejor la indexacion desde terminal.

### 4.2. Modo dry-run

Se ha anadido `--dry-run`.

Sirve para ver que documentos se reindexarian sin llamar a Ollama y sin cambiar
la base de datos.

Esto es util porque generar embeddings puede tardar. Con `--dry-run` se puede
comprobar antes si realmente hace falta recalcular algo.

Ejemplo:

```bash
python3 scripts/ingest_docs.py --dry-run
```

### 4.3. Reindexacion incremental mas controlada

El sistema ahora guarda mas informacion sobre cada PDF indexado:

- Nombre del archivo.
- Tamano del archivo.
- Fecha de modificacion.
- Version del indice.
- Modelo de embeddings usado.
- Tamano de chunk.
- Solapamiento entre chunks.

Esto significa que el sistema puede decidir mejor si un documento necesita ser
reindexado.

Por ejemplo, si se cambia el `chunk-size`, ya no se reutiliza un indice antiguo
que fue creado con otra configuracion.

### 4.4. Reemplazo mas seguro de chunks

Se ha cambiado la logica para que la reindexacion sea mas segura.

Antes, un riesgo tipico era borrar chunks antiguos y que luego fallase Ollama a
mitad del proceso. Eso podia dejar el indice incompleto.

Ahora se preparan los nuevos registros y se reemplazan de forma mas controlada.
La idea es reducir el riesgo de dejar la base en un estado inconsistente.

### 4.5. Limpieza de documentos eliminados

Si un PDF desaparece de `docs/`, el sistema puede eliminar tambien sus registros
antiguos de SQLite.

Esto evita que el asistente responda usando documentos que ya no forman parte
del corpus actual.

## 5. Mejoras en las preguntas al RAG

El script principal de consulta es:

```bash
python3 scripts/ask_docs.py "pregunta"
```

Se han anadido varias mejoras.

### 5.1. Modo context-only

Ahora existe:

```bash
python3 scripts/ask_docs.py "What is a traveling violation?" --source rules --top-k 1 --context-only
```

Este modo solo muestra los fragmentos recuperados, sin pedir al modelo que
genere una respuesta final.

Es muy util para depurar RAG, porque permite separar dos problemas:

- Si la recuperacion es mala, el sistema no esta encontrando buenos fragmentos.
- Si la recuperacion es buena pero la respuesta es mala, el problema esta mas en
  la generacion del modelo.

En otras palabras:

> `--context-only` permite comprobar si el buscador documental esta trayendo la
> informacion correcta antes de juzgar la respuesta del modelo.

### 5.2. Seleccion del modelo de embeddings

Ahora se puede indicar que modelo de embeddings usar para la pregunta:

```bash
python3 scripts/ask_docs.py "What is the salary cap?" --embedding-model nomic-embed-text
```

Esto deja el sistema preparado para comparar modelos de embeddings en el futuro.

### 5.3. Validaciones de parametros

Se han anadido validaciones para evitar parametros invalidos, por ejemplo:

- `--top-k` debe ser mayor que cero.
- `--max-chunk-chars` debe ser mayor que cero.

Esto mejora la robustez del script y evita errores confusos.

## 6. Como recupera informacion el sistema

La recuperacion no se basa solo en buscar palabras exactas.

Combina varias senales:

1. Similitud semantica con embeddings.
2. Coincidencias lexicas con palabras importantes.
3. Heuristicas para detectar si una pregunta parece del CBA o del reglamento.
4. Alias terminologicos entre espanol e ingles.
5. Busqueda especial de definiciones cuando la pregunta es del tipo "que es X".

Ejemplo:

Si el usuario pregunta por "pasos", el sistema puede expandir la busqueda con
terminos como:

- `steps`
- `pivot foot`
- `traveling`
- `traveling violation`

Esto es importante porque los documentos oficiales estan en ingles, pero el
usuario puede preguntar en espanol.

## 7. Pruebas anadidas

Se ha creado una carpeta `tests/` con pruebas unitarias del core RAG.

Se ejecutan con:

```bash
python3 -m unittest discover -s tests
```

Estas pruebas no dependen de Ollama ni de los PDFs reales. Por eso son rapidas y
sirven para comprobar logica interna.

Cubren aspectos como:

- Division de texto en chunks.
- Deteccion de fuente preferida: CBA o reglas.
- Expansion de terminos en espanol a terminos en ingles.
- Ranking de chunks respetando la fuente preferida.
- Compatibilidad con esquemas antiguos de SQLite.
- Guardado y reemplazo de chunks en la base de datos.

Esto es importante para el TFM porque empieza a convertir el proyecto en algo
mas reproducible y menos artesanal.

## 8. README actualizado

Se ha actualizado el `README.md` para documentar:

- Como indexar documentos.
- Como usar las nuevas opciones de ingesta.
- Como hacer preguntas.
- Como usar `--context-only`.
- Como ejecutar los tests.
- Cual es el siguiente paso recomendado.

Esto ayuda a que otra persona pueda ejecutar el proyecto sin depender de
explicaciones externas.

## 9. Comandos usados para verificar

Se verifico que el codigo compila:

```bash
python3 -m py_compile src/rag_core.py scripts/*.py
```

Se ejecutaron los tests:

```bash
python3 -m unittest discover -s tests
```

Se comprobo la ayuda de la ingesta:

```bash
python3 scripts/ingest_docs.py --help
```

Se probo la recuperacion sin generacion:

```bash
python3 scripts/ask_docs.py "What is a traveling violation?" --source rules --top-k 1 --context-only
```

Tambien se comprobo que no hubiera problemas de formato en el diff:

```bash
git diff --check
```

## 10. Como explicarlo al profesor en pocas frases

Una explicacion corta podria ser:

> He construido una primera version local de un asistente RAG para consultar
> normativa NBA. El sistema indexa PDFs oficiales, los divide en fragmentos,
> genera embeddings con Ollama y guarda todo en SQLite. Cuando se hace una
> pregunta, recupera los fragmentos mas relevantes y genera una respuesta basada
> en esas fuentes.

Otra explicacion un poco mas tecnica:

> La mejora principal ha sido hacer la pipeline mas reproducible: la ingesta es
> incremental, guarda metadatos de configuracion, permite dry-run, reindexacion
> forzada y control del chunking. Ademas, he anadido un modo para inspeccionar
> solo el contexto recuperado y tests unitarios para validar partes clave del
> sistema.

## 11. Por que estas mejoras son importantes para un TFM

Estas mejoras son importantes porque un TFM no deberia limitarse a que "funcione
una vez". Tiene que poder explicarse, repetirse y evaluarse.

Con estos cambios:

- Se puede saber cuando se ha reindexado un documento y por que.
- Se puede cambiar la configuracion de chunks de forma controlada.
- Se puede inspeccionar la recuperacion antes de mirar la respuesta generada.
- Se puede comprobar parte del sistema con tests automaticos.
- Se puede documentar mejor el proceso experimental.

Esto prepara el proyecto para la siguiente fase: evaluacion.

## 12. Limitaciones actuales

Aunque el sistema ya funciona, todavia hay limitaciones:

- La calidad depende mucho del modelo local usado en Ollama.
- La recuperacion todavia se basa en heuristicas simples.
- No hay todavia un conjunto formal de preguntas de evaluacion.
- No se calculan metricas como precision@k o recall@k.
- La respuesta generada puede variar segun el modelo y la configuracion.

Estas limitaciones no son necesariamente un problema. De hecho, ayudan a definir
los siguientes pasos del TFM.

## 13. Siguiente paso recomendado

El siguiente paso mas natural es crear un conjunto de evaluacion.

Por ejemplo, un archivo con preguntas como:

- Pregunta del usuario.
- Documento correcto esperado.
- Pagina o fragmento esperado.
- Respuesta esperada o resumen de referencia.

Con eso se podrian comparar configuraciones:

- Diferentes tamanos de chunk.
- Diferentes valores de `top-k`.
- Diferentes modelos de embeddings.
- Diferentes modelos generativos.

Asi el TFM pasaria de "he construido un sistema RAG" a "he construido y evaluado
un sistema RAG bajo varias configuraciones".

## 14. Nueva mejora: UI web tipo chatbot y optimizacion

Se ha anadido una interfaz web local para consultar el sistema como un chatbot:

```bash
python3 scripts/web_chat.py
```

La aplicacion queda disponible en:

```text
http://127.0.0.1:8000
```

La UI no sustituye al script de terminal, sino que usa el mismo nucleo RAG. Esto
es importante porque evita tener dos implementaciones distintas de la misma
logica.

Funcionalidades nuevas de la interfaz:

- Modo respuesta normal con citas.
- Modo "solo fuentes" para inspeccionar la recuperacion sin generacion.
- Modo comparacion entre reglas NBA y CBA.
- Seleccion de fuente: automatico, reglas o CBA.
- Ajuste de `top-k` y longitud maxima de contexto.
- Cambio de modelo generativo y modelo de embeddings desde la propia interfaz.
- Panel de estado del indice con numero de documentos y chunks.

Tambien se ha optimizado el programa:

- Se ha creado `retrieve_context` en `src/rag_core.py` para centralizar la
  recuperacion.
- `scripts/ask_docs.py` ahora reutiliza esa funcion en vez de repetir la logica.
- Las consultas usan cache del indice SQLite mientras la base de datos no cambie.
- La ingesta usa embeddings por lotes con `embed_texts`, reduciendo llamadas HTTP
  a Ollama.
- El servidor web usa streaming para mostrar la respuesta mientras se genera.

Como explicacion breve para la memoria:

> La incorporacion de una UI tipo chatbot mejora la usabilidad del prototipo y
> permite probar el RAG de forma mas cercana a un producto real. Al mismo tiempo,
> la logica de recuperacion se ha centralizado y optimizado, reduciendo
> duplicacion de codigo y llamadas innecesarias durante la ingesta y consulta.
