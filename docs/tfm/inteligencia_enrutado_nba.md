# Inteligencia de enrutado y respuesta NBA

## Objetivo

La capa de enrutado decide si una pregunta debe resolverse con datos vivos de
NBA Stats, con recuperacion documental o combinando ambas fuentes. El objetivo
es reducir dos errores con impacto directo en la calidad: llamadas innecesarias
a NBA Stats y respuestas documentales usadas para cifras actuales.

## Flujo de decision

1. Se normaliza el texto (minusculas, acentos y espacios).
2. Se resuelven entidades conocidas: equipo y jugador.
3. Se extraen temporada, fecha, conferencia, division, ronda, ranking y metrica.
4. Se exige una intencion viva explicita y los argumentos obligatorios del
   intent. Reconocer solamente `Lakers` o la palabra `base` no basta.
5. El plan inmutable se entrega al handler. El handler reutiliza los IDs y la
   fecha validados y no vuelve a inferirlos desde el texto.
6. Si NBA Stats devuelve un error, se mantiene habilitado el RAG documental. Un
   resultado valido sin filas (por ejemplo, ningun partido ese dia) se conserva
   como respuesta autoritativa.

## Contrato del plan

`NbaQueryPlan` contiene `intent`, confianza, IDs y nombres de equipo/jugador,
conferencia, division, ronda de playoff, estadistica, temporada, ranking y fecha
objetivo. Su clave de cache incluye todos esos campos, evitando reutilizar una
respuesta de otra consulta semantica.

Los 14 intents registrados tienen un handler determinista: clasificacion, MVP,
lideres y medias de liga, campeon, playoff picture, trayectoria y calendario de
playoffs, calendario, marcador, roster, estadisticas de jugador, partidos
recientes y estadisticas de equipo.

## Controles de seguridad semantica

- Los aliases se comparan por limites de palabra; `ast` ya no coincide dentro de
  `hasta`.
- Las consultas historicas, tacticas, reglamentarias o de salary cap no se
  convierten en consultas vivas solo por mencionar una franquicia.
- Roster y posiciones requieren un equipo reconocible.
- Las fechas invalidas no se sustituyen silenciosamente por la fecha actual.
- Se admiten fechas ISO y numericas, ademas de hoy/manana/ayer y sus equivalentes
  ingleses.
- Calendario y marcador usan el equipo y la fecha del plan validado.

## Generacion de respuesta

Cuando existe exactamente un resultado valido, las respuestas de NBA Stats se
construyen de forma determinista y se citan como `[NBA API 1]`. Esto evita que el
modelo altere marcadores o estadisticas. Se incorporan nombres ingleses de
metricas y los porcentajes se muestran en formato humano (`0.421` -> `42.1%`).
Las preguntas mixtas activan tambien recuperacion documental.

## Evaluacion reproducible

El benchmark se ejecuta con:

```bash
python scripts/evaluate_nba_planner.py
```

El corpus `config/nba_planner_eval.json` contiene casos positivos de los 14
intents y negativos adversariales. El evaluador acepta explicitamente
`expected_intent: null`, por lo que mide tanto cobertura como falsos positivos.
La revision del 10 de julio de 2026 obtuvo 22/22 casos correctos y cobertura
14/14 de intents. La suite unitaria valida ademas parsing de fechas, reutilizacion
del plan, fallback RAG y formato de respuesta.

## Limitaciones

- La deteccion es declarativa y no sustituye una evaluacion con preguntas reales
  de usuarios; el corpus debe crecer con errores observados.
- NBA Stats puede aplicar rate limiting o cambiar campos de endpoints.
- Un nombre ambiguo de jugador se rechaza antes de elegir arbitrariamente.
- MVP se presenta como proxy por produccion/eficiencia, no como premio oficial.

