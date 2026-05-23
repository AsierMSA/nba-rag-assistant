# Guion natural para presentar avances del TFM en 15 minutos

Este documento esta pensado para una reunion breve con el tutor y para una
presentacion pequena tipo PowerPoint. La idea no es explicar codigo ni entrar en
archivos concretos, sino contar bien que se ha construido, por que se han tomado
ciertas decisiones y que falta por cerrar en la memoria.

## Idea principal

El proyecto es un asistente sobre la NBA que intenta responder con fuentes
reales. Por un lado usa documentos oficiales, como reglamento y CBA, y por otro
puede consultar datos vivos de la NBA API cuando la pregunta es sobre partidos,
clasificaciones, jugadores o plantillas.

La diferencia frente a preguntarle directamente a un LLM generalista es que aqui
no se espera que el modelo "se lo sepa todo". El sistema primero busca la
informacion adecuada y despues el modelo redacta la respuesta apoyandose en esa
informacion.

Dicho de forma sencilla:

> No es un chatbot que responde solo de memoria, sino un asistente que primero
> consulta sus fuentes y luego contesta.

## Como explicaria RAG sin ponerme demasiado tecnico

RAG significa Retrieval-Augmented Generation. Traducido a lenguaje normal: antes
de pedirle al modelo que escriba una respuesta, el sistema le busca los trozos de
documentacion que parecen relevantes.

Es parecido a cuando una persona tiene que contestar una pregunta sobre normativa:
primero abre el reglamento, encuentra la pagina adecuada y luego explica la
respuesta con sus palabras. El LLM hace la parte de redaccion, pero la base de la
respuesta viene de documentos recuperados previamente.

Esto tiene sentido en este TFM porque la NBA tiene mucha informacion normativa y
estadistica. Si se usa un modelo generativo sin fuentes, puede sonar convincente
pero equivocarse. Con RAG se reduce ese riesgo porque la respuesta se apoya en
fragmentos concretos.

## Por que he usado modelos pequenos, tipo 3B o 4B

Una decision importante ha sido trabajar con modelos locales relativamente
pequenos, como Qwen o Gemma en tamanos de pocos miles de millones de parametros.

La razon no es que sean los modelos mas potentes del mundo, sino que encajan con
el objetivo del proyecto:

- se pueden ejecutar en local con recursos razonables;
- no dependen de una API de pago para cada respuesta;
- permiten hacer demos y pruebas de forma reproducible;
- reducen coste, latencia y dependencia externa;
- son suficientes si la recuperacion documental es buena.

La clave es que el modelo no tiene que memorizar todo el reglamento ni todo el
CBA. Su papel principal es leer el contexto que el sistema le proporciona y
redactar una respuesta clara. Por eso tiene sentido usar un LLM pequeno: el peso
del conocimiento no esta solo en el modelo, sino en la recuperacion de fuentes.

Una frase natural para decirlo:

> He preferido un modelo local mas pequeno porque el objetivo no era tener el
> modelo mas grande, sino demostrar que con buena recuperacion se puede obtener
> una respuesta util, trazable y ejecutable en mi propio entorno.

## Por que he usado embeddings de Google

Los embeddings son la forma en la que el sistema convierte texto en una
representacion numerica de su significado. No guardamos solo palabras: intentamos
guardar una especie de "huella semantica" de cada fragmento.

Esto sirve para que, si pregunto en espanol "que es hacer pasos", el sistema
pueda encontrar un fragmento en ingles que habla de "traveling violation", aunque
las palabras no coincidan exactamente.

He usado embeddings de Google/Gemini porque ofrecen buena calidad semantica,
funcionan bien en escenarios multilingues y ayudan a mejorar la recuperacion
frente a embeddings locales mas basicos. Ademas, el proyecto mantiene fallback
local, de forma que si no se puede usar Google, el sistema puede seguir
funcionando con modelos locales de embeddings.

La idea a transmitir no es "uso Google porque si", sino:

> En un RAG la calidad de la respuesta empieza antes del LLM: empieza en si el
> sistema encuentra o no el fragmento correcto. Por eso elegi embeddings de mayor
> calidad para mejorar la busqueda semantica.

## Que hace Qdrant y por que tiene sentido una base vectorial

Qdrant es la base de datos vectorial. Su trabajo es guardar esos embeddings y
permitir buscar por similitud semantica.

Una base de datos tradicional es muy buena si preguntas por coincidencias
exactas: una palabra, un identificador, un registro concreto. Pero en este
proyecto muchas preguntas no tienen la misma forma que el texto original:

- el usuario puede preguntar en espanol y los documentos estan en ingles;
- puede usar sinonimos o expresiones coloquiales;
- puede preguntar por un concepto sin conocer el nombre exacto del articulo;
- puede mezclar normativa, estadisticas y contexto NBA.

Por eso tiene sentido una base vectorial: permite buscar por cercania de
significado, no solo por coincidencia literal de palabras.

SQLite sigue teniendo utilidad para almacenamiento simple y busqueda textual,
pero Qdrant encaja mejor como motor principal de recuperacion semantica cuando
el proyecto empieza a parecerse a un RAG real.

Una forma clara de explicarlo:

> Qdrant funciona como el indice semantico del proyecto. No guarda solo texto:
> guarda representaciones del significado para encontrar documentos relacionados
> aunque la pregunta este formulada de otra manera.

## Como se conecta con la NBA API

La NBA API se usa para las preguntas que no deberian responderse desde los PDFs,
sino desde datos estructurados y actualizados. Por ejemplo, una clasificacion,
una plantilla, los partidos de un equipo o las estadisticas de un jugador.

La idea importante es que no se deja al LLM inventarse esos datos. El sistema
primero intenta entender que tipo de pregunta ha hecho el usuario. Si parece una
pregunta documental, busca en Qdrant y responde con contexto del reglamento o del
CBA. Si parece una pregunta de datos vivos, activa una consulta a la NBA API y
usa esa informacion para construir la respuesta.

Esto convierte el proyecto en un asistente hibrido:

- para normativa, usa RAG sobre documentos oficiales;
- para datos actuales, usa la NBA API;
- para preguntas mixtas, puede combinar las dos fuentes.

En la presentacion lo explicaria asi:

> El LLM no esta solo. Cuando la pregunta es sobre normativa, le damos fragmentos
> de documentos. Cuando es sobre datos actuales, consultamos una fuente externa.
> Asi evitamos que el modelo tenga que adivinar resultados, clasificaciones o
> estadisticas.

## Evolucion del proyecto

El proyecto ha ido creciendo por capas.

Primero empezo como una prueba muy sencilla: un modelo local con Ollama, PDFs de
normativa y una base SQLite para guardar fragmentos. El objetivo en esa fase era
validar si la idea funcionaba: extraer texto, dividirlo, buscar contexto y
generar una respuesta.

Despues se mejoro la ingesta documental. Ya no se trataba solo de partir PDFs,
sino de conservar metadatos utiles: documento de origen, paginas, secciones y
tipo de fuente. Esto es importante porque en una respuesta no basta con sonar
bien; tambien hay que poder justificar de donde sale la informacion.

Luego llegaron los embeddings y la migracion hacia Qdrant. Esta parte fue clave
porque el proyecto paso de ser un prototipo simple a un sistema con recuperacion
semantica mas seria.

Mas adelante se incorporo la NBA API. Con eso el asistente dejo de ser solo un
"chat con PDFs" y se convirtio en un sistema hibrido: puede responder sobre
documentos oficiales y tambien sobre datos actuales.

Finalmente se trabajo la experiencia de uso: Docker para reproducibilidad, una
interfaz web tipo chatbot y perfiles de respuesta para poder demostrar el
proyecto de forma mas limpia.

## Que ensenaria en la presentacion

Para una reunion con el tutor no hace falta una demo en vivo larga. Es mejor
llevar capturas claras o un video corto para no depender de que el ordenador este
ejecutando Ollama, Qdrant y la interfaz sin retrasos.

Propuesta de diapositivas:

1. Portada: titulo del proyecto y objetivo en una frase.
2. Problema: los LLMs pueden alucinar en normativa y no tienen datos actuales.
3. Solucion: RAG local + documentos oficiales + NBA API.
4. Explicacion simple de RAG, embeddings y Qdrant.
5. Evolucion: SQLite, mejores embeddings, Qdrant, Docker, UI y NBA API.
6. Captura 1: pregunta documental sobre reglamento, por ejemplo traveling.
7. Captura 2: pregunta sobre datos vivos, por ejemplo clasificacion o jugador.
8. Captura 3: pregunta mixta, combinando normativa y datos actuales.
9. Evaluacion actual y siguiente paso: dataset de preguntas y metricas.
10. Cierre: que ya funciona, que falta documentar y que valor aporta el TFM.

## Preguntas buenas para capturas

Documental:

- "What is a traveling violation?"
- "Que dice el reglamento sobre una infraccion por pasos?"
- "Que limitaciones impone el CBA sobre el salary cap y el second apron?"

Datos vivos:

- "Clasificacion actual de la Conferencia Oeste"
- "Estadisticas de LeBron James esta temporada"
- "Plantilla actual de los Lakers"

Mixta:

- "Como va la clasificacion de la Division Atlantico y que dice el CBA sobre el
  limite salarial?"
- "Que dice el reglamento sobre una falta tecnica y que partidos juegan hoy?"

Con estas capturas se puede mostrar que el sistema no solo contesta, sino que
distingue entre preguntas de documento, preguntas de datos vivos y preguntas que
mezclan ambas cosas.

## Guion de 15 minutos

### Minutos 0-2: problema y objetivo

Empezaria diciendo que el proyecto nace de un problema concreto: los modelos
generativos responden muy bien en lenguaje natural, pero en temas especificos
como normativa NBA pueden inventar detalles o mezclar informacion. Ademas, no
siempre tienen datos actualizados.

El objetivo ha sido construir un asistente que consulte fuentes reales antes de
responder: documentos oficiales para normativa y NBA API para datos vivos.

### Minutos 2-5: que es RAG y por que encaja

Aqui explicaria RAG con una analogia sencilla: el sistema primero busca las
paginas relevantes y luego redacta. Esto permite que el LLM no dependa solo de
su memoria interna.

Tambien introduciria embeddings y Qdrant sin profundizar demasiado:

- embeddings: convierten texto en significado buscable;
- Qdrant: guarda esos significados y permite encontrar fragmentos parecidos;
- esto es util porque el usuario puede preguntar en espanol sobre documentos en
  ingles o usar palabras distintas a las del reglamento.

### Minutos 5-8: decisiones tecnicas principales

Explicaria cuatro decisiones:

- Modelos locales pequenos: suficientes para redactar si el contexto recuperado
  es bueno, y ademas son reproducibles, baratos y ejecutables en local.
- Embeddings de Google: mejoran la recuperacion semantica y multilingue, con
  fallback local para no dejar el sistema bloqueado.
- Qdrant: tiene sentido porque el nucleo del proyecto es buscar por significado.
- Docker: permite levantar el sistema de forma consistente para pruebas y demo.

La idea es no entrar en funciones ni archivos, sino explicar la razon de cada
pieza.

### Minutos 8-11: estado actual del sistema

Aqui mostraria capturas.

Primero una pregunta documental, para ensenar que recupera informacion del
reglamento o del CBA. Despues una pregunta de datos vivos, para ensenar la NBA
API. Y por ultimo una pregunta mixta, para mostrar que el sistema puede combinar
ambas fuentes.

El mensaje importante es:

> El proyecto ya no es solo un buscador de PDFs: es un asistente hibrido que
> decide cuando usar documentos y cuando usar datos estructurados.

### Minutos 11-13: evaluacion y metricas

Ahora mismo la parte importante que falta cerrar es documentar bien la evaluacion
en la memoria.

Estoy creando un dataset de preguntas para medir el sistema de forma mas seria:
preguntas documentales, preguntas de datos vivos y preguntas mixtas. Para cada
pregunta se puede guardar que fuente deberia recuperar, que tipo de respuesta se
espera y si la respuesta final cita o usa correctamente la informacion.

Las metricas que tienen sentido son:

- si recupera los fragmentos correctos;
- si elige bien entre documento, API o respuesta mixta;
- si la respuesta es fiel a las fuentes;
- si mejora al cambiar embeddings, modelo, top-k o estrategia de recuperacion.

Esto permite que el TFM no sea solo "he construido una app", sino "he construido
un sistema y puedo evaluar que decisiones lo mejoran".

### Minutos 13-15: cierre

Cerraria con una frase de resumen:

> Empece con un prototipo local muy sencillo sobre PDFs y SQLite, y ahora tengo
> un asistente NBA hibrido que combina RAG documental, Qdrant, embeddings de
> Google con fallback local, modelos pequenos ejecutados en local, Docker y
> consultas a la NBA API.

Y despues anadiria lo que falta:

> El siguiente paso no es tanto meter mas funcionalidades, sino cerrar la memoria:
> explicar bien las decisiones, preparar el dataset de preguntas, ejecutar las
> metricas y presentar los resultados de forma ordenada.

## Cierre natural para decir al tutor

Una forma natural de cerrar la reunion podria ser:

> Ahora mismo el proyecto ya tiene una base funcional bastante completa. Lo que
> quiero hacer en esta fase es ordenar la explicacion para la memoria y reforzar
> la evaluacion con un dataset de preguntas. Asi puedo justificar no solo que el
> asistente funciona, sino por que las decisiones que he tomado, como Qdrant,
> embeddings de Google o modelos locales pequenos, tienen sentido dentro del
> problema.
