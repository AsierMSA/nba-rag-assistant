# Escalabilidad y robustez del corpus documental

## Objetivo

El corpus inicial contiene el CBA y el reglamento NBA, pero la arquitectura
permite incorporar documentos de otros temas sin reconstruir ni poner en riesgo
ese indice ya validado. La ampliacion se ha disenado con cuatro propiedades:
compatibilidad, idempotencia, sustitucion segura y aislamiento del dominio.

## Flujo de ingesta

Cada archivo sigue este pipeline:

1. La API recibe el contenido por streaming en bloques de 1 MB y aplica un limite
   de 15 MB por documento.
2. Mientras escribe en un area temporal calcula SHA-256, que identifica la
   version exacta del contenido.
3. Extrae texto de PDF, TXT, Markdown o DOCX y aplica chunking estructural.
4. Construye una version de indice a partir de hash, modelo, version de pipeline,
   tamano de chunk y solapamiento, y comprueba si esta completa en Qdrant.
5. Si existe, no vuelve a consumir cuota de embeddings.
6. Si es nueva, genera embeddings por lotes y escribe puntos versionados.
7. Solo cuando Qdrant confirma la nueva version elimina los puntos antiguos del
   mismo nombre de archivo.

Este orden evita borrar la version funcional si la extraccion, el proveedor de
embeddings o Qdrant fallan a mitad de la operacion.

## Compatibilidad con el corpus NBA

Los IDs historicos del CBA y las reglas mantienen exactamente el algoritmo
anterior. El identificador de version solo se incorpora a documentos subidos por
el usuario. Una reingesta del corpus oficial actualiza los mismos puntos y no
duplica el indice existente.

La coleccion separa fuentes mediante `source_kind`: `cba`, `rules`, `user` y
`other`. Las consultas con fuente `user` se filtran en Qdrant y no ejecutan
expansiones especificas de NBA.

## Recuperacion multi-documento

Qdrant devuelve el vector de cada candidato junto con su payload. Maximal
Marginal Relevance puede combinar asi relevancia y diversidad real, evitando
varios fragmentos semanticamente casi identicos cuando el corpus crece. El
reranking opera sobre un numero limitado de candidatos, no sobre todo el corpus.

## Generacion independiente del tema

Cuando las fuentes son documentos del usuario, el generador cambia a un prompt
documental de proposito general. Este prompt:

- no presupone NBA, deporte o normativa;
- mantiene idioma, nombres propios, unidades y terminologia original;
- exige citas y rechaza cifras no presentes en la evidencia;
- explicita discrepancias entre documentos;
- reconoce cuando el corpus no basta para responder.

El prompt NBA/CBA original permanece intacto para el corpus oficial.

## Fallos parciales y observabilidad

La subida por lotes procesa documentos secuencialmente para no saturar memoria
ni cuotas. Un archivo defectuoso no revierte los ya indexados: la respuesta
separa exitos y errores. Los payloads guardan version SHA-256, modelo,
configuracion de chunking y fecha UTC.

Las copias locales viven en `data/uploads/` y estan excluidas de Git para reducir
el riesgo de publicar documentos privados.

## Pruebas de regresion

Las pruebas cubren extraccion DOCX, consultas de dominio abierto, prompt generico,
idempotencia, orden seguro de sustitucion, compatibilidad de IDs, vectores para
MMR, streaming con hash y endpoints individual y por lotes.
