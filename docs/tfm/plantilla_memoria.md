# Plantilla de memoria — NBA RAG Assistant

> Documento de trabajo. Sustituir todos los marcadores `[PENDIENTE]` antes de entregar y adaptar la estructura a la normativa de la universidad.

## Portada y resumen

- Título definitivo: `[PENDIENTE]`
- Autor, tutor, titulación y convocatoria: `[PENDIENTE]`
- Resumen (150–250 palabras): problema, solución, método, principal resultado y conclusión.
- Palabras clave: RAG, modelos de lenguaje, recuperación de información, NBA, Qdrant.
- Abstract y keywords en inglés.

## 1. Introducción

Presentar el problema: consultar normativa extensa y combinarla con datos deportivos actuales sin perder trazabilidad. Delimitar usuarios, contexto académico y alcance. Cerrar el capítulo con la estructura de la memoria.

## 2. Objetivos y alcance

### Objetivo general

Diseñar e implementar un asistente local capaz de responder consultas sobre normativa NBA y datos vivos, aportando fuentes y un proceso reproducible.

### Objetivos específicos

- Construir una ingesta documental estructurada e incremental.
- Combinar recuperación vectorial y léxica.
- Integrar datos vivos mediante herramientas controladas.
- Exponer API, interfaz web y despliegue reproducible.
- Evaluar retrieval, respuestas, planner y comportamiento funcional.

Indicar explícitamente fuera de alcance: garantía jurídica, disponibilidad de servicios externos, entrenamiento de un LLM propio y medición eléctrica certificada.

## 3. Estado del arte y fundamentos

Explicar LLM, embeddings, RAG, búsqueda vectorial, búsqueda léxica, RRF, MMR, reranking y generación con citas. Comparar brevemente alternativas y justificar Ollama, Qdrant, SQLite FTS5, FastAPI y `nba_api`. Añadir referencias académicas y documentación oficial con el formato bibliográfico requerido.

## 4. Requisitos y metodología

Separar requisitos funcionales y no funcionales. Describir iteraciones, criterios de aceptación, conjunto de pruebas y control de versiones. Incluir una tabla que relacione requisito, componente, prueba y evidencia, basada en `validacion_funcional.md`.

## 5. Análisis y diseño

Incluir:

- diagrama de arquitectura y flujo de una consulta;
- modelo de datos de documentos, chunks, metadatos y versiones;
- decisión entre consulta documental, viva o mixta;
- estrategia de errores, límites de subida y seguridad local;
- perfiles de respuesta y configuración.

Las fuentes técnicas están en `EXPLICACION_TFM.md`, `escalabilidad_documental.md` e `inteligencia_enrutado_nba.md`.

## 6. Implementación

Explicar los módulos por responsabilidad, no archivo por archivo. Describir ingesta, retrieval híbrido, construcción del prompt, validación de citas, planner NBA, streaming NDJSON, frontend y Docker. Añadir fragmentos pequeños solo cuando aclaren una decisión relevante.

## 7. Evaluación y resultados

Registrar antes de medir:

| Campo | Valor |
|---|---|
| Fecha y commit | `[PENDIENTE]` |
| Hardware y sistema | `[PENDIENTE]` |
| Modelos y versiones | `[PENDIENTE]` |
| Backend y parámetros | `[PENDIENTE]` |
| Tamaño del corpus | `[PENDIENTE]` |

Presentar por separado pruebas unitarias, planner, retrieval, calidad de respuesta, determinismo, latencia y validación manual. Para cada tabla indicar dataset, comando, métrica y limitaciones. Usar `evaluacion_rag.md` y `validacion_funcional.md` como protocolos.

## 8. Sostenibilidad, privacidad y seguridad

Explicar que el procesamiento local reduce la exposición de consultas, pero que Gemini y NBA Stats son servicios externos cuando se activan. Documentar secretos mediante `.env`, límites de archivo, saneado de nombres y ausencia de autenticación para exposición pública. Presentar energía, CO2e y agua como estimaciones configurables, no mediciones.

## 9. Planificación y costes

Añadir fases, dedicación real, desviaciones, recursos y costes directos. Diferenciar coste económico de coste computacional. Incluir un Gantt solo si refleja el trabajo realmente realizado.

## 10. Conclusiones y trabajo futuro

Responder uno por uno a los objetivos, resumir los resultados cuantitativos sin introducir datos nuevos y explicar las principales limitaciones. Priorizar el trabajo futuro con `mejoras_futuras.md`.

## Bibliografía y anexos

Incluir bibliografía normalizada, manual de despliegue, contrato OpenAPI, matriz de pruebas, casos de evaluación y capturas adicionales. No adjuntar claves, bases de datos locales ni logs con información sensible.

## Lista de control editorial

- No quedan `[PENDIENTE]` ni métricas sin fecha.
- Todas las figuras y tablas se citan en el texto y tienen fuente.
- Siglas como RAG, RRF y MMR se definen en su primera aparición.
- Objetivos, resultados y conclusiones usan la misma terminología.
- Las afirmaciones externas tienen referencia.
- Se distingue claramente dato medido, estimado e histórico.
- Los comandos y rutas coinciden con la versión entregada.
