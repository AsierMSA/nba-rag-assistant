# Índice de documentación del TFM

La documentación se divide por finalidad para evitar duplicar información:

| Documento | Uso principal |
|---|---|
| `plantilla_memoria.md` | Esqueleto de la memoria y datos que todavía deben completarse |
| `EXPLICACION_TFM.md` | Explicación técnica global del sistema |
| `validacion_funcional.md` | Evidencias, trazabilidad, resultados y limitaciones |
| `evaluacion_rag.md` | Metodología y métricas de recuperación y respuesta |
| `escalabilidad_documental.md` | Ingesta incremental y documentos de usuario |
| `inteligencia_enrutado_nba.md` | Planner, intents y separación entre RAG y NBA Stats |
| `mejoras_futuras.md` | Trabajo futuro priorizado |
| `guia_presentacion_tfm.md` | Preparación de diapositivas, demo y defensa |
| `speech.txt` | Borrador breve de exposición oral |

## Orden recomendado de trabajo

1. Congelar una versión del código y anotar el commit.
2. Ejecutar `validacion_funcional.md` en el entorno definitivo.
3. Completar `plantilla_memoria.md` reutilizando las evidencias, no copiando texto sin contexto.
4. Incorporar diagramas, tablas y capturas con número, título y fuente.
5. Revisar coherencia entre objetivos, metodología, resultados y conclusiones.
6. Preparar la defensa con `guia_presentacion_tfm.md` y actualizar `speech.txt`.

Las cifras deben indicar siempre si son mediciones, estimaciones o resultados históricos. Las capturas y benchmarks finales deben corresponder al mismo commit y configuración.
