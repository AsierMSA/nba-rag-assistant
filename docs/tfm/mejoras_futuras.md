# Mejoras futuras del NBA RAG Assistant

Este listado esta pensado para la memoria y la defensa del TFM. La idea no es
presentar el proyecto como incompleto, sino demostrar capacidad critica: el
sistema ya valida una arquitectura RAG hibrida, pero hay lineas claras de mejora
para hacerlo mas robusto, evaluable y mantenible.

## Estado de implementacion

Ya se han aplicado tres medidas del bloque prioritario: los perfiles de respuesta
usan temperatura `0.0`, la salida se valida antes de publicarse para detectar
respuestas vacias, truncadas y citas ausentes o fuera de rango, y el sistema
regenera automaticamente una vez cuando falla esa validacion. El numero de
reintentos se puede ajustar con `RAG_ANSWER_REGENERATION_ATTEMPTS` (entre 0 y 2).
Quedan como trabajo futuro la comparativa experimental de modelos y una
comprobacion semantica capaz de detectar contradicciones, no solo defectos
estructurales.

## Prioridad alta: mejorar la generacion final

La evaluacion muestra que la recuperacion documental funciona de forma muy
solida, mientras que los fallos aparecen sobre todo en la etapa generativa. Por
eso la mejora mas importante seria reforzar el ultimo paso del pipeline:

- Probar modelos locales mas fuertes que `gemma3:4b`, manteniendo una comparativa
  con modelos pequenos para medir la relacion entre calidad, coste y latencia.
- Fijar configuraciones mas deterministas, por ejemplo temperatura `0.0`,
  limites de tokens mas amplios y prompts mas estrictos para evitar respuestas
  truncadas.
- Anadir una etapa de validacion posterior que compruebe si la respuesta contiene
  citas, terminos obligatorios y ausencia de contradicciones con el contexto.
- Regenerar automaticamente la respuesta cuando el validador detecte que faltan
  citas, conceptos clave o referencias a la fuente recuperada.

Justificacion para la memoria: el cuello de botella no esta en encontrar la
informacion, sino en conseguir que el LLM la use siempre con fidelidad. Esto
permite defender que el RAG esta bien planteado y que el trabajo futuro se centra
en fiabilidad de generacion.

## Ampliar la evaluacion experimental

Actualmente existen benchmarks locales para retrieval, QA, determinismo y planner
NBA. Una mejora natural seria ampliar el dataset y automatizar mas la evaluacion:

- Aumentar el numero de preguntas de `config/retrieval_eval.json` y
  `config/qa_eval.json`, cubriendo mas secciones del CBA y del reglamento.
- Separar claramente preguntas faciles, reformuladas, bilingues y adversariales.
- Incluir mas preguntas mixtas que combinen normativa documental y datos vivos de
  la NBA API.
- Medir resultados con diferentes valores de `top_k`, MMR, RRF, reranking y
  perfiles de respuesta.
- Incorporar metricas inspiradas en RAGAS, como fidelidad a la fuente, relevancia
  de la respuesta, precision del contexto y recall del contexto.

Justificacion para la memoria: en un TFM no basta con que el sistema funcione en
demo. Una evaluacion mas amplia permite justificar con datos que decisiones como
Qdrant, embeddings semanticos o recuperacion hibrida mejoran el resultado.

## Mejorar el reranking y la seleccion de contexto

El sistema ya combina busqueda vectorial y FTS5 mediante fusion de ranking, pero
se podria afinar mas la seleccion final de fragmentos:

- Evaluar un reranker CrossEncoder local para reordenar los chunks antes de
  pasarlos al LLM.
- Ajustar dinamicamente el numero de chunks segun la complejidad de la pregunta.
- Penalizar chunks redundantes para evitar que varias fuentes aporten la misma
  informacion.
- Priorizar fragmentos con metadatos mas precisos, como pagina, articulo, regla o
  seccion.
- Comparar recuperacion solo vectorial, solo lexical e hibrida en mas escenarios.

Justificacion para la memoria: aunque las metricas actuales de retrieval son muy
buenas, una mejora de reranking puede reducir ruido, bajar tokens enviados al LLM
y mejorar la calidad de respuestas largas o preguntas complejas.

## Versionado y actualizacion de fuentes

El dominio NBA cambia con el tiempo: temporadas, plantillas, reglas, convenios y
datos estadisticos. Para convertir el prototipo en un sistema mantenible, seria
conveniente:

- Versionar los documentos indexados, indicando temporada, fecha de descarga y
  fuente oficial.
- Automatizar la reingesta cuando se incorporen nuevos PDFs o versiones del CBA.
- Guardar trazabilidad entre respuesta, chunks recuperados y version exacta del
  corpus.
- Crear pruebas de regresion despues de cada reindexado para comprobar que las
  respuestas importantes siguen funcionando.

Justificacion para la memoria: esta linea refuerza la idea de sistema auditable.
El asistente no solo responde con fuentes, sino que podria indicar con que version
documental se genero cada respuesta.

## Mejoras en la capa NBA API

La integracion con `nba_api` aporta datos vivos y diferencia el proyecto de un
simple chat con PDFs. Algunas mejoras posibles son:

- Ampliar intents para lesiones, traspasos, comparativas historicas y splits por
  temporada.
- Anadir cache temporal para reducir latencia y evitar llamadas repetidas a la
  API.
- Mostrar fecha y hora de actualizacion de cada dato vivo.
- Gestionar mejor errores externos, limites de la API y respuestas vacias.
- Normalizar nombres ambiguos de jugadores y equipos con un sistema de
  desambiguacion.

Justificacion para la memoria: al separar datos vivos de normativa documental, el
sistema evita que el LLM invente informacion actual. Mejorar esta capa aumenta la
utilidad practica del asistente.

## Observabilidad y trazabilidad

Para depurar y explicar mejor el sistema, seria util registrar mas informacion de
cada consulta:

- Query original y query normalizada.
- Intencion detectada por el planner.
- Chunks recuperados, puntuaciones y fuente de cada resultado.
- Prompt final enviado al modelo.
- Modelo, perfil, latencia, tokens aproximados e impacto estimado.
- Resultado del validador de citas y fidelidad.

Justificacion para la memoria: la trazabilidad convierte una respuesta del
chatbot en un experimento reproducible. Esto ayuda tanto a depurar errores como a
explicar el funcionamiento interno durante la defensa.

## Experiencia de usuario

La interfaz web ya permite demostrar el asistente, pero se podria hacer mas util
para usuarios reales:

- Mostrar las fuentes recuperadas como panel desplegable con documento, pagina y
  extracto.
- Permitir cambiar facilmente entre perfiles rapido, normal, preciso y tecnico.
- Mostrar avisos cuando la respuesta use datos vivos y cuando use documentos.
- Incluir un modo comparacion para ver respuesta con y sin RAG.
- Permitir feedback del usuario para marcar respuestas utiles, incompletas o
  incorrectas.

Justificacion para la memoria: una buena UX no es solo estetica. En sistemas RAG,
ensenar fuentes, confianza y trazabilidad ayuda a que el usuario entienda por que
deberia fiarse de la respuesta.

## Seguridad, privacidad y despliegue

Como el proyecto se plantea como asistente local, hay mejoras relacionadas con
robustez operacional:

- Gestionar secretos y claves API con mayor control en despliegues reales.
- Preparar perfiles Docker separados para desarrollo, demo y produccion.
- Anadir autenticacion si el servicio se expone fuera de localhost.
- Limitar tamano de preguntas y controlar posibles prompts maliciosos.
- Documentar requisitos de hardware y consumo esperado por modelo.

Justificacion para la memoria: estas mejoras muestran que el trabajo podria
evolucionar desde prototipo academico hacia una herramienta desplegable con
criterios basicos de seguridad.

## Posible parrafo para la memoria

Como trabajo futuro, se propone reforzar principalmente la fase de generacion y
validacion de respuestas. Los resultados experimentales indican que el componente
de recuperacion documental es estable y obtiene buenos resultados en el benchmark
local, mientras que los errores residuales se concentran en la redaccion final
del LLM. Por ello, las mejoras mas relevantes serian comparar modelos locales de
mayor capacidad, incorporar un validador automatico de fidelidad y citas, ampliar
el conjunto de evaluacion y optimizar la seleccion de contexto mediante reranking.
Adicionalmente, el sistema podria evolucionar mediante versionado de fuentes,
mejor observabilidad, cache para la NBA API y una interfaz que haga mas visible
la trazabilidad de cada respuesta.

## Propuesta para llevar el TFM al estado del arte

La aportacion mas defendible no seria sumar componentes sin medirlos, sino
convertir el proyecto en un estudio reproducible de RAG juridico-deportivo. Se
propone esta hoja de ruta, ordenada por valor experimental:

1. **Benchmark NBA experto y descomposicion de errores.** Construir entre 100 y
   200 preguntas anotadas con respuesta, articulos/paginas de evidencia, tipo de
   razonamiento y dificultad. Medir retrieval (`Recall@k`, `MRR`, `nDCG`),
   generacion (correccion, completitud y fidelidad), citas (precision y recall de
   afirmaciones) y abstencion. Usar intervalos de confianza y separar fallos de
   recuperacion de fallos del LLM.
2. **RAG adaptativo y correctivo.** Incorporar un estimador de calidad de la
   evidencia. Si la confianza es alta, responder; si es intermedia, reformular la
   consulta y recuperar de nuevo; si es baja, abstenerse de forma explicita. Esta
   linea adapta Self-RAG y CRAG al dominio cerrado NBA sin recurrir a busqueda web.
3. **Verificacion de citas a nivel de afirmacion.** Segmentar la respuesta en
   claims y usar un modelo NLI local para clasificar cada pareja
   `afirmacion-evidencia` como soportada, contradictoria o no demostrada. Solo se
   publica una respuesta cuando todas las afirmaciones verificables tienen apoyo;
   en caso contrario, se corrige o se abstiene.
4. **Chunking enriquecido con estructura juridica.** Representar explicitamente
   `documento > articulo/regla > seccion > apartado > temporada/version` y anadir
   a cada chunk un resumen breve del documento o seccion. Compararlo con el
   chunking actual mediante una ablacion. Esta variante es especialmente
   adecuada para evitar recuperar una regla parecida del documento equivocado.
5. **Recuperacion jerarquica o grafo para preguntas multihop.** Crear un grafo de
   conceptos NBA (Salary Cap, Tax Level, aprons, excepciones, temporadas) y sus
   relaciones con articulos y reglas. Activarlo solo para preguntas que exijan
   conectar varias secciones; mantener el RAG hibrido para consultas locales.
6. **Comprension multimodal de PDFs.** Indexar tablas y figuras conservando
   coordenadas y estructura, no solo el texto extraido. Comparar texto, imagen y
   fusion texto-imagen en preguntas sobre umbrales, calendarios o tablas del CBA.
7. **Seguridad y robustez adversarial.** Crear casos con instrucciones maliciosas
   dentro de documentos, evidencia contradictoria, chunks irrelevantes muy
   similares y versiones antiguas. Medir si el sistema respeta la jerarquia de
   fuentes y mantiene su capacidad de abstencion.

### Experimento central recomendado

El nucleo de la memoria podria ser una comparacion factorial con cuatro sistemas:

- Baseline vectorial.
- Recuperacion hibrida (dense + FTS5 + RRF).
- Hibrida + reranker.
- Hibrida + reranker + controlador adaptativo + verificador de citas.

Se mantendrian fijos el corpus y el modelo generador. Despues se repetiria el
mejor pipeline con dos modelos locales para separar el efecto de retrieval del
efecto del LLM. La hipotesis principal seria que el controlador adaptativo y la
verificacion aumentan fidelidad y precision de citas, a cambio de una latencia
moderada, sin degradar significativamente la relevancia de respuesta.

### Referencias de partida

- [Self-RAG](https://arxiv.org/abs/2310.11511)
- [Corrective RAG](https://arxiv.org/abs/2401.15884)
- [RAPTOR](https://arxiv.org/abs/2401.18059)
- [GraphRAG](https://www.microsoft.com/en-us/research/project/graphrag/publications/)
- [RAGAS](https://aclanthology.org/2024.eacl-demo.16/)
- [ARES](https://aclanthology.org/2024.naacl-long.20/)
- [VeriCite](https://arxiv.org/abs/2510.11394)
- [Legal RAG Bench](https://arxiv.org/abs/2603.01710)
- [Summary-Augmented Chunking juridico](https://aclanthology.org/2025.nllp-1.3/)
- [SafeRAG](https://aclanthology.org/2025.acl-long.230/)
