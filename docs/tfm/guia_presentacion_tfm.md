# Guía de Diapositivas y Demo: NBA RAG Assistant

Esta guía te ayudará a estructurar tu presentación del TFM y a preparar el material visual (capturas de pantalla y demostración en la UI) basándose en el guion de [speech.txt](file:///home/asier/Documentos/nba-rag-assistant/docs/tfm/speech.txt) y el estado técnico detallado en el [README.md](file:///home/asier/Documentos/nba-rag-assistant/README.md).

---

## 1. Preguntas Recomendadas para las Capturas de Pantalla (Demo Estática)

Dado que ejecutar Ollama y Qdrant en local consume bastantes recursos, te recomendamos realizar estas preguntas previamente en la interfaz y tomar capturas de pantalla limpias o grabar un vídeo/GIF corto en bucle para mostrarlas en la presentación. Esto asegurará fluidez total en tu ordenador durante la defensa:

### Categoría A: Consultas Documentales (Reglamento y CBA)
*Demuestra la potencia del RAG vectorial local y la precisión en citas.*
1. **Pregunta**: `What is a traveling violation?` (o en español: `¿Qué es una infracción por pasos según el reglamento?`)
   * **Propósito**: Comprobar la extracción limpia del PDF de reglas (`rules`). Muestra cómo el modelo no alucina y cita la sección y página exacta.
   * **Configuración sugerida en la UI**: Perfil **Normal** o **Rápido**, fuente **Rules**.
2. **Pregunta**: `¿Qué limitaciones impone el CBA sobre el Salary Cap y el Second Apron?`
   * **Propósito**: Mostrar la capacidad de responder normativa legal-financiera compleja del Collective Bargaining Agreement (CBA).
   * **Configuración sugerida en la UI**: Perfil **Técnico** o **Preciso** (para obtener más contexto y detalles de las penalizaciones del Second Apron), fuente **CBA**.

### Categoría B: Consultas de Datos en Vivo (NBA API)
*Demuestra el funcionamiento del Planner Semántico que evita que el LLM invente llamadas a APIs.*
3. **Pregunta**: `Clasificación actual de la Conferencia Oeste`
   * **Propósito**: Ver cómo el sistema reconoce la intención `standings`, consulta `nba_api` y devuelve una tabla/tarjeta limpia sin buscar en los PDFs de reglas.
4. **Pregunta**: `Estadísticas de LeBron James esta temporada y plantilla de los Lakers`
   * **Propósito**: Demostrar la resolución de entidades (jugador, equipo) y la agregación de estadísticas dinámicas.

### Categoría C: Consultas Mixtas (Documentación + Datos en Vivo)
*La característica más avanzada y diferencial del asistente híbrido.*
5. **Pregunta**: `¿Cómo va la clasificación de la División Atlántico y qué dice el CBA sobre cómo se calcula el límite salarial para los equipos?`
   * **Propósito**: Ver en una sola respuesta la combinación de la tarjeta de datos en tiempo real de la API y el contexto normativo del CBA recuperado de Qdrant.

### Categoría D: Características Especiales (Sostenibilidad e Impacto)
6. **Cualquier consulta con perfil Técnico activa**:
   * **Propósito**: Mostrar al final de la respuesta el bloque de **Impacto Ambiental** (Wh consumidos, gramos de $CO_2$, agua y ahorro vs. Cloud). Es un punto muy fuerte y original para la defensa de un TFM.

---

## 2. Estructura de Diapositivas de la Presentación

A continuación se detalla la propuesta de diapositivas alineada con los tiempos de tu exposición.

```mermaid
graph TD
    S1[Slide 1: Portada] --> S2[Slide 2: Motivación / RAG]
    S2 --> S3[Slide 3: Evolución MVP]
    S3 --> S4[Slide 4: Arquitectura Ingesta/Recuperación]
    S4 --> S5[Slide 5: Generación y Planner NBA]
    S5 --> S6[Slide 6: Demostración Visual]
    S6 --> S7[Slide 7: Evaluación y Métricas]
    S7 --> S8[Slide 8: Impacto y Sostenibilidad]
    S8 --> S9[Slide 9: Conclusión y Futuro]
```

### Diapositiva 1: Portada y Título
* **Título**: NBA RAG Assistant: Asistente Híbrido Local para Normativa y Estadísticas NBA.
* **Subtítulo**: Defensa de Trabajo de Fin de Máster.
* **Elementos en pantalla**: Nombre del autor, tutor, fecha, logos de la institución.
* **Sugerencia Visual**: Logo/Branding del proyecto (ubicado en `assets/branding/`).

---

### Diapositiva 2: Introducción y Motivación (Minutos 0–2)
* **Puntos Clave**:
  * **El Problema**: Los LLMs comerciales (como ChatGPT o Claude) alucinan con normativa altamente específica (CBA, reglas de juego) y carecen de datos en tiempo real (resultados de anoche, clasificaciones).
  * **La Solución**: Sistema RAG (Retrieval-Augmented Generation) local, offline, auditable (con citas a fuentes originales) e híbrido (documentos + API en tiempo real).
* **Sugerencia de Captura**: Una captura de la **interfaz web del Chatbot** limpia y moderna con una respuesta corta ya generada, mostrando que el diseño es premium y profesional.

---

### Diapositiva 3: Evolución del Proyecto (Minutos 2–5)
* **Puntos Clave**:
  * **Fase 1 (MVP)**: Script de terminal, almacenamiento básico en SQLite, embeddings locales simples.
  * **Fase 2 (Escalado e Infraestructura)**:
    * Migración de base vectorial de SQLite a **Qdrant** (búsqueda vectorial eficiente, persistencia).
    * Embeddings avanzados (Gemini API con fallback local bge-m3).
    * LLM local: **Qwen 2.5 (3B/1.5B)** y **Gemma 3** vía Ollama.
    * Orquestación reproducible mediante **Docker Compose**.
* **Sugerencia de Captura**: Diagrama simple que muestre el paso de "Monolito SQLite en Terminal" a "Arquitectura Multi-contenedor en Docker Compose" (puedes incluir el árbol de directorios simplificado del `README.md`).

---

### Diapositiva 4: Arquitectura Técnica: Ingesta y Recuperación (Minutos 5–7)
* **Puntos Clave**:
  * **Ingesta Inteligente**: Chunking incremental respetando estructura de los PDFs (reglas, artículos) eliminando cabeceras y agregando metadatos de origen (documento, página, sección).
  * **Recuperación Híbrida**:
    * Búsqueda semántica densa (Qdrant).
    * Búsqueda léxica exacta (SQLite FTS5) para términos precisos ("Rule No. 10", "Article VII").
    * Fusión mediante **RRF (Reciprocal Rank Fusion)**.
    * Alias bilingües y heurísticas de fuente.
* **Sugerencia de Captura**: Diagrama de flujo de datos del proceso de consulta (desde que el usuario pregunta hasta que se genera el contexto fusionado con RRF).
> [!NOTE]
> Puedes usar este diagrama en la diapositiva:
> ```mermaid
> graph LR
>     Pregunta[Pregunta Usuario] --> Sem[Búsqueda Semántica Qdrant]
>     Pregunta --> Lex[Búsqueda FTS5 SQLite]
>     Sem --> RRF[Fusión RRF]
>     Lex --> RRF
>     RRF --> Contexto[Contexto Enriquecido]
> ```

---

### Diapositiva 5: Generación y Capa Híbrida (NBA API) (Minutos 7–9)
* **Puntos Clave**:
  * **Generación controlada**: Prompts específicos según perfiles de usuario (Rápida, Normal, Precisa, Técnica) que instruyen al LLM a no alucinar y a citar de forma rigurosa.
  * **Planner Semántico (NBA API)**:
    * Clasificación semántica de la consulta (intents).
    * Si es una consulta de datos vivos, se delega a un planificador determinista (`nba_api`).
    * El LLM no decide el endpoint directamente, previniendo fallos de llamadas de API inexistentes.
* **Sugerencia de Captura**: Captura del archivo de mapeo semántico `config/nba_semantics.json` o un flujo gráfico del Planner Semántico detectando un intent de clasificación o jugador.

---

### Diapositiva 6: Demostración Visual (Casos de Uso en UI)
* **Puntos Clave**:
  * Para garantizar el rendimiento del PC durante la defensa del TFM, se presentan capturas de pantalla de alta resolución o un vídeo corto precargado en lugar de una demo en tiempo real.
  * Explicación de los resultados de tres tipos de interacción: documental, datos en vivo y consulta híbrida.
* **Sugerencia de Captura / Contenido**:
  * **Visual 1**: Pregunta documental (por ejemplo, *traveling violation*) mostrando las fuentes referenciadas y el texto legal recuperado.
  * **Visual 2**: Pregunta de datos en vivo (clasificación o estadísticas) mostrando el diseño moderno y la tarjeta de la API.
  * **Visual 3**: Pregunta híbrida combinando la normativa salarial con los datos actuales.

---

### Diapositiva 7: Evaluación y Datos Experimentales (Minutos 9–12)
* **Puntos Clave**:
  * La diferencia entre un proyecto escolar y un TFM riguroso: **Evaluación cuantitativa** y experimentación reproducible.
  * **Resultados Reales de tu Ejecución (¡Puedes copiar esta tabla en la diapositiva!)**:

| Script de Evaluación | Casos Evaluados | Éxito / Precisión | Latencia / Tiempo Total | ¿Qué se evalúa? |
| :--- | :---: | :---: | :---: | :--- |
| `evaluate_nba_planner.py` | 16 | **100.0% (16/16)** | avg: **12.7 ms** / p95: **17.2 ms** | Clasificación semántica de intenciones (intents) y mapeo a endpoints de la API de la NBA sin alucinaciones del LLM. |
| `evaluate_retrieval.py` | 8 | **100.0% (8/8)** | **16.24 s** total | Precisión en Top-K y Recall semántico denso contra Qdrant y léxico SQLite FTS5 (CBA y reglas de juego). |
| `evaluate_answers.py` | 4 | **100.0% (4/4)** | **8.70 s** (retrieval-only) | Solapamiento correcto de páginas y recuperación de fuentes específicas para preguntas de QA predefinidas. |

* **Sugerencia de Captura**: Captura de pantalla de la salida limpia de la terminal al ejecutar `python3 scripts/evaluate_nba_planner.py` (que muestra la precisión por intención y la matriz de confusión de intents).

---

### Diapositiva 8: Sostenibilidad e Impacto Ambiental (Minutos 12–14)
* **Puntos Clave**:
  * Defensa del enfoque **Offline-First / Local** no solo por privacidad y costes, sino por ecología.
  * Cálculo dinámico de huella de carbono y consumo energético (Wh, $CO_2$, Litros de agua).
  * Comparación con un modelo comercial grande en el Cloud.
* **Sugerencia de Captura**: Captura de pantalla en primer plano de la tarjeta **"Impacto Estimado"** al pie de una respuesta del chatbot, donde se vea el gráfico de ahorro ecológico del modelo local.

---

### Diapositiva 9: Conclusiones y Trabajo Futuro (Minutos 14–15)
* **Conclusiones**:
  * Se ha validado que un sistema RAG local pequeño (Qwen 3B/Gemma 4B) con una recuperación híbrida de alta calidad puede competir en precisión normativa con modelos grandes comerciales.
  * La separación del planner semántico blinda al sistema contra fallos de ejecución.
* **Trabajo Futuro**:
  * Incorporar re-ranking avanzado mediante Cross-Encoders locales.
  * Ampliar herramientas de la NBA API (comparativas gráficas de jugadores en tiempo real).
  * Ajuste fino (Fine-tuning) con el corpus normativo estructurado durante el proyecto.

---

## 3. Guía Visual: Qué Capturas Poner y Dónde Obtenerlas

Para que prepares tus diapositivas hoy mismo, estas son las capturas específicas que deberías tomar de tu entorno de desarrollo:

| Diapositiva | Qué Capturar | Comando / Ruta de Origen |
| :--- | :--- | :--- |
| **Slide 2** | UI de Bienvenida del Chatbot | Abre [http://localhost:8080](http://localhost:8080) tras lanzar Docker. Captura el layout general. |
| **Slide 3** | Estructura del Proyecto y Docker | Captura el archivo [docker-compose.yml](file:///home/asier/Documentos/nba-rag-assistant/docker-compose.yml) o haz una captura en terminal de `docker compose ps` mostrando los contenedores corriendo (api, qdrant, frontend, ollama). |
| **Slide 4** | Ingesta y Base Vectorial | Captura el panel web administrativo de Qdrant en `http://localhost:6333/dashboard` mostrando la colección `nba_chunks` y sus vectores. |
| **Slide 5** | Planner Semántico | Captura una porción de código del mapeador de intenciones en [src/ragcore/](file:///home/asier/Documentos/nba-rag-assistant/src/) o el archivo de semántica en `config/nba_semantics.json`. |
| **Slide 7** | Output de Evaluación | Abre una terminal en tu entorno virtual y ejecuta:<br>`python3 scripts/evaluate_nba_planner.py`<br>Captura la tabla resumida con métricas de exactitud y latencia. |
| **Slide 8** | Bloque de Impacto Ambiental | Envía una consulta larga con perfil **Técnico** en la UI y captura detalladamente el pie de la respuesta donde aparece la huella ecológica local vs. nube. |

> [!TIP]
> Durante la presentación, haz hincapié en que **todo el procesamiento corre en tu hardware local** (CPU/GPU local) y que las únicas peticiones externas son a la API pública de estadísticas de la NBA y (opcionalmente) los embeddings gratuitos de Gemini, manteniendo el coste operativo y la huella ecológica al mínimo.
