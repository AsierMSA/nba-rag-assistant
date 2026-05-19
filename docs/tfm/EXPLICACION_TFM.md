# Explicacion para presentar el TFM en 15 minutos

Este documento esta pensado como guion oral para una presentacion tecnica corta.
La idea no es leerlo literalmente, sino usarlo para contar la historia del
proyecto de forma clara: como empezo, que decisiones tecnicas se fueron tomando,
como funciona ahora, que falta por mejorar y como se puede evaluar.

## 1. Resumen en una frase

El proyecto es un asistente RAG sobre normativa y datos de la NBA que combina
documentos oficiales, embeddings, un modelo generativo local y, ademas, consultas
vivas a la NBA API cuando la pregunta lo requiere.

## 2. Como empezamos

La primera version del proyecto era bastante simple: queriamos un sistema local
que pudiese responder preguntas sobre la NBA sin depender de internet ni de un
chatbot generalista que inventara respuestas.

En esa fase inicial trabajamos con:

- LLMs locales mediante Ollama.
- SQLite como almacenamiento sencillo para fragmentos y metadatos.
- PDFs normativos de la NBA como fuente principal.
- Un flujo basico de ingesta y consulta.

En ese momento el objetivo era validar la idea, no construir aun una solucion
perfecta. Lo importante era demostrar que podiamos extraer texto, dividirlo en
fragmentos, recuperar contexto relevante y generar una respuesta util.

## 3. Cronologia real del proyecto

Mirando el historial del README, la evolucion se ve bastante clara:

### 3.1. Arranque inicial

Al principio solo habia scripts para hablar con Ollama desde terminal. Era una
prueba de concepto muy pequeña para verificar que un modelo local podia servir
como base del TFM.

### 3.2. Primer MVP RAG

Despues se anadio el primer flujo documental: carpetas `docs/`, scripts de
ingesta y consulta, y SQLite como almacenamiento local. En esa fase el proyecto
ya podia responder preguntas sobre PDFs de normativa NBA, pero todavia era un
MVP bastante simple.

### 3.3. Mejora de la ingesta y la consulta

Mas adelante se reforzo la parte documental con una ingesta incremental mas
controlada, opciones como `--dry-run`, `--force`, `--reset`, control del
chunking y mejoras en `ask_docs.py` para inspeccionar solo el contexto
recuperado.

Este paso fue importante porque el proyecto dejo de ser solo una prueba para
convertirse en una pipeline que ya se podia repetir y depurar.

### 3.4. Cambio de embeddings

Despues llegaron los cambios de embeddings. Primero se incorporaron opciones
locales, y luego Gemini con una estrategia de fallback. Eso mejoro bastante la
calidad de la recuperacion, porque el sistema empezo a distinguir mejor entre
preguntas parecidas pero no identicas.

### 3.5. Integracion de Qdrant

Cuando el volumen y la ambicion del proyecto crecieron, pasamos a Qdrant como
back-end vectorial. Ese fue el punto en el que la arquitectura dejo de depender
solo de SQLite para la recuperacion principal.

### 3.6. Añadir consultas vivas con nba_api

Despues se incorporo la NBA API para que el sistema pudiese responder tambien
con datos estructurados y actuales. Eso dio al proyecto una segunda capa: ya no
solo consultaba documentos, tambien podia usar funciones predefinidas.

### 3.7. Empaquetado y experiencia de uso

Mas tarde llegaron Docker, Docker Compose, la UI web tipo chatbot y finalmente
la API FastAPI. Con eso el proyecto gano reproducibilidad, mejor demo y un flujo
de uso mucho mas cercano a un producto real.

## 4. La evolucion del proyecto

El proyecto fue evolucionando por capas, y cada cambio soluciono una limitacion
concreta.

### 3.1. Primer paso: LLMs locales y SQLite

Empezamos con una arquitectura muy sencilla: un modelo local que respondia a
preguntas y una base SQLite para guardar la informacion de los documentos.

Esto tenia una ventaja clara: era facil de montar, facil de entender y muy util
para prototipar. Pero tambien tenia limitaciones:

- La recuperacion era todavia bastante basica.
- SQLite servia para empezar, pero no era la mejor opcion si queriamos escalar
  o separar claramente el indice vectorial del resto de datos.
- La experimentacion era poco reproducible si cambiabamos parametros sin control.

### 3.2. Segundo paso: mejora de embeddings

Despues mejoramos la parte de embeddings, porque entendimos que la calidad del
sistema dependia mucho de como representabamos semantica y contexto.

En un RAG, no basta con partir el texto y guardarlo: hay que convertir cada
fragmento en una representacion que permita buscar por significado, no solo por
palabras literales. Esa fue la base de todo el salto posterior hacia mejores
embeddings y una recuperacion mas fiable.

Esa fase fue importante porque nos enseño que el rendimiento del sistema no lo
da solo el LLM; tambien depende mucho de la recuperacion.

### 3.3. Tercer paso: cambio a Qwen como modelo generativo

Mas adelante adoptamos Qwen como modelo generativo principal.

Esto fue un cambio importante porque nos permitio trabajar con un modelo local
robusto, adecuado para respuestas en lenguaje natural y compatible con el
planteamiento offline del proyecto.

La idea no era solo cambiar un modelo por otro, sino buscar una configuracion
mas estable para el flujo completo: mejor respuesta, menos dependencia externa y
una base mas seria para evaluar resultados.

### 3.4. Cuarto paso: migracion de SQLite a Qdrant

Cuando el sistema empezo a crecer, SQLite se quedo corto para la parte vectorial.
Por eso migramos a Qdrant como backend vectorial.

Qdrant aporta varias ventajas:

- Indexado vectorial mas adecuado para RAG.
- Mejor estructura para consultas por similitud.
- Persistencia y separacion clara entre datos y embeddings.
- Mejor base para experimentar con recuperacion semantica.

Este cambio marca el paso de un prototipo muy sencillo a una arquitectura mas
realista y mas cercana a un sistema que podria mantenerse en el tiempo.

### 3.5. Quinto paso: Docker

Tambien dockerizamos el proyecto.

Docker se usa para que el sistema sea reproducible: que otra persona pueda
levantarlo sin tener que reconstruir manualmente todo el entorno, las versiones
de dependencias o los servicios auxiliares.

En la practica, Docker sirve para:

- Unificar el entorno de ejecucion.
- Evitar problemas de dependencias locales.
- Levantar facilmente la API, el frontend, Qdrant y los servicios asociados.
- Poder demostrar el proyecto de forma consistente en cualquier equipo.

En un TFM esto es importante porque no basta con que el codigo funcione en tu
ordenador; tiene que poder presentarse, repetirse y justificarse.

### 3.6. Sexto paso: uso de la NBA API

Ademas de los documentos, el sistema ya es capaz de consultar la NBA API.

Esto cambia el proyecto porque deja de ser solo un buscador sobre PDFs y pasa a
ser un sistema hibrido:

- Parte documental: consulta normativa, reglamentos y documentos cargados.
- Parte funcional: consulta datos vivos a traves de funciones predefinidas.

La idea es que el LLM no tenga que inventar una llamada a la API. En su lugar,
el sistema detecta la intencion de la pregunta, decide si necesita una funcion
especifica y mezcla la respuesta del modelo con resultados estructurados.

Eso permite preguntas del tipo:

- "Quien gano el ultimo partido de tal equipo?"
- "Como va la estadistica de tal jugador?"
- "Que dice la normativa sobre tal caso?"

Con esto, el sistema ya no responde solo con documentos, sino con una mezcla de
razonamiento linguistico y herramientas concretas.

## 5. Como funciona actualmente

Hoy el sistema puede explicarse como una tuberia con varias piezas conectadas.

### 5.1. Ingesta de documentos

Primero se leen los PDFs de la carpeta de documentacion.
Despues se extrae el texto, se divide en chunks y se genera un embedding para
cada fragmento.

Esos fragmentos se guardan junto con su metadato y su representacion vectorial.
La ingesta es incremental, asi que no hace falta recalcular todo si los
documentos no han cambiado.

### 5.2. Recuperacion de contexto

Cuando el usuario hace una pregunta, el sistema busca primero los fragmentos mas
relevantes.

La recuperacion no depende solo de coincidencia literal. Combina varias señales:

- Similitud semantica.
- Coincidencias de palabras clave.
- Heuristicas sobre si la pregunta pertenece mas a reglamento o a CBA.
- Alias terminologicos entre espanol e ingles.
- Busqueda de definiciones cuando la pregunta pide una explicacion de un concepto.

Eso es importante porque la documentacion oficial esta en ingles, pero el usuario
puede preguntar en espanol.

### 5.3. Generacion de respuesta

Una vez recuperado el contexto, el modelo generativo responde usando esos
fragmentos.

El sistema intenta que la respuesta sea apoyada en fuentes y no en suposiciones.
La filosofia es simple: primero recuperar bien, luego generar mejor.

### 5.4. Uso de herramientas para nba_api

Cuando la pregunta no es documental, el sistema puede activar funciones
predefinidas conectadas con nba_api.

Ese enfoque es importante porque evita pedirle al LLM que improvise datos que
deberian salir de una fuente estructurada. En la practica, el sistema mezcla:

- razonamiento del modelo,
- recuperacion documental,
- y llamadas a funciones concretas.

## 6. Que tiene de especial la version actual

La version actual no es solo un prototipo que responde preguntas. Ya tiene una
base tecnica bastante mas solida.

Lo mas importante es que ahora el proyecto:

- usa una arquitectura hibrida entre RAG y herramientas externas,
- esta preparado para consultar documentos y datos vivos,
- separa mejor almacenamiento, recuperacion y generacion,
- es reproducible con Docker,
- y puede evaluarse de forma mas seria.

En otras palabras, ya no es solo "un chat con PDFs", sino una plataforma para
experimentar con consulta documental y consulta estructurada de datos NBA.

## 7. Potencial del sistema

El potencial del proyecto esta en que puede crecer en varias direcciones sin
romper la base actual.

### 7.1. Mejoras en el dominio documental

Se puede ampliar el corpus con mas documentos NBA, historicos o de analisis.
Tambien se pueden mejorar los chunkings, los rankings y la deteccion de fuente
preferente.

### 7.2. Mejoras en consultas vivas

La integracion con nba_api permite dar respuestas mas utiles y actuales.
Eso abre la puerta a crear asistentes que no solo expliquen reglas, sino que
tambien consulten estadisticas, partidos y contexto de competiciones.

### 7.3. Mejoras en experiencia de uso

La interfaz web tipo chatbot hace que el sistema sea mas demostrable y mas
facil de usar en una defensa o demo.

### 7.4. Mejoras en calidad de respuesta

Todavia se puede refinar la calidad del modelo, la estrategia de recuperacion y
la combinacion entre documentos y herramientas.

## 8. Evaluacion

Una parte importante del TFM no es solo construir el sistema, sino poder
evaluarlo.

La evaluacion que tiene sentido aqui deberia mirar varias capas:

### 8.1. Evaluacion de recuperacion

Comprobar si el sistema trae los fragmentos correctos antes de generar la
respuesta.

Aqui se pueden medir cosas como:

- precision en top-k,
- recall de fragmentos relevantes,
- calidad del ranking,
- efecto del chunk size,
- efecto del overlap,
- diferencia entre embeddings.

### 8.2. Evaluacion de generacion

Una vez que el contexto es correcto, se puede evaluar si la respuesta:

- esta bien explicada,
- se apoya en las fuentes,
- evita alucinaciones,
- y responde de forma util.

### 8.3. Evaluacion de la parte hibrida

En las consultas con nba_api, la evaluacion debe comprobar si el sistema elige
bien entre:

- responder con documentos,
- responder con funciones,
- o combinar ambas cosas.

### 8.4. Evaluacion comparativa

Tambien tiene mucho sentido comparar configuraciones:

- distintos modelos generativos,
- distintos embeddings,
- distintos valores de top-k,
- distintos chunks,
- SQLite frente a Qdrant,
- consultas solo documentales frente a consultas hibridas.

Eso da una parte experimental mucho mas fuerte para el TFM.

## 9. Como contarlo en una presentacion de 15 minutos

Una forma natural de explicarlo seria esta:

### Minutos 0-2: problema y objetivo

Explicar que queriamos un asistente sobre la NBA que no dependiera solo de
memoria generativa, sino de fuentes reales y consultas de datos.

### Minutos 2-5: primeros pasos

Contar que empezamos con LLMs locales y SQLite, con un MVP sencillo para validar
la idea.

### Minutos 5-8: evolucion tecnica

Explicar el cambio de embeddings, el uso de Qwen, la migracion a Qdrant y por
que Docker fue necesario para reproducibilidad.

### Minutos 8-11: sistema actual

Detallar como funciona ahora la parte RAG y como se integra nba_api con
funciones predefinidas.

### Minutos 11-13: evaluacion

Hablar de como se puede medir recuperacion, calidad de respuesta y comparacion
entre configuraciones.

### Minutos 13-15: potencial y cierre

Cerrar con lo que ya funciona, lo que falta y por que el proyecto tiene recorrido
como asistente hibrido de documentos y datos.

## 10. Frase corta para defensa

Si necesitas resumirlo en una frase, puedes decir algo como esto:

> Empecé con un prototipo RAG sencillo sobre SQLite y documentos NBA, y el
> proyecto ha ido evolucionando hacia un sistema hibrido mas robusto: usa
> Qwen como modelo generativo, Qdrant como base vectorial, Docker para hacerlo
> reproducible, y nba_api para combinar respuestas documentales con consultas
> vivas a funciones predefinidas.

## 11. Frase de cierre

La idea final del proyecto no es solo responder preguntas, sino construir un
asistente NBA que mezcle conocimiento documental, datos actualizados y una
evaluacion que permita justificar tecnicamente cada mejora.
