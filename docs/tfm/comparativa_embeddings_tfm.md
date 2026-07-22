# Comparativa de Embeddings Locales (Ollama) vs Google (Gemini)
## Evaluación de Calidad de Representación Semántica y Recuperación RAG

**Fecha de ejecución**: 2026-07-22 10:56:38  
**Modo de prueba**: Híbrido (Vectorial + FTS5 + MMR)  
**Backend vectorial**: `sqlite`  
**Modelo Local**: `nomic-embed-text`  
**Modelo Google**: `bge-m3`  

---

## 1. Resumen Ejecutivo y Métricas Principales

A continuación se presenta la comparativa macro de métricas IR (*Information Retrieval*) obtenidas sobre el dataset de evaluación estandarizado:

| Métrica IR | Local (`nomic-embed-text`) | Google (`bge-m3`) | Delta (Google - Local) | Mejor Rendimiento |
| :--- | :---: | :---: | :---: | :---: |
| **Hit Rate @ k** | 0.808 | 0.000 | -0.808 | Local 🔵 |
| **Precision @ k** | 0.631 | 0.000 | -0.631 | Local 🔵 |
| **Context Recall** | 0.750 | 0.000 | -0.750 | Local 🔵 |
| **MRR (Mean Reciprocal Rank)** | 0.740 | 0.000 | -0.740 | Local 🔵 |
| **nDCG (Normalized DCG)** | 0.732 | 0.000 | -0.732 | Local 🔵 |
| **Source Hit Rate** | 1.000 | 0.000 | -1.000 | Local 🔵 |

---

## 2. Comparativa de Latencia y Tiempos de Respuesta

| Métrica de Latencia | Local (`nomic-embed-text`) | Google (`bge-m3`) | Diferencia |
| :--- | :---: | :---: | :---: |
| **Tiempo de Embeddings (Media)** | 135.2 ms | 328.7 ms | +193.4 ms |
| **Latencia RAG Total (Media)** | 2.230 s | 0.034 s | -2.195 s |
| **Latencia RAG Total (P50)** | 2.287 s | 0.030 s | -2.256 s |
| **Latencia RAG Total (P95)** | 3.560 s | 0.079 s | -3.481 s |

---

## 3. Análisis Estadístico Pareado y Distribución de Victorias

Confrontación directa caso a caso (*head-to-head*) sobre las consultas evaluadas:

- **Victorias de Google**: 0 consultas (0.0%)
- **Empates**: 5 consultas (19.2%)
- **Victorias de Local**: 21 consultas (80.8%)

### Intervalos de Confianza del 95% (Bootstrap Resampling, N=2,000)

| Métrica | Local (95% CI) | Google (95% CI) |
| :--- | :---: | :---: |
| **CONTEXT_RECALL** | [0.596, 0.904] | [0.000, 0.000] |
| **MRR** | [0.577, 0.885] | [0.000, 0.000] |
| **NDCG** | [0.578, 0.865] | [0.000, 0.000] |

---

## 4. Desglose Detallado por Caso de Prueba

| ID Caso | Consulta | MRR Local | MRR Google | Recall Local | Recall Google | Resultado Pareado |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `cba_current` | El CBA que tengo esta vigente? | 1.00 | 0.00 | 1.00 | 0.00 | Local 🔵 |
| `salary_cap` | Que dice el CBA sobre el salary cap? | 1.00 | 0.00 | 1.00 | 0.00 | Local 🔵 |
| `salary_cap_over` | Que pasa si un equipo excede el limite salari... | 1.00 | 0.00 | 1.00 | 0.00 | Local 🔵 |
| `bargaining` | A que se refiere el CBA con bargain? | 1.00 | 0.00 | 1.00 | 0.00 | Local 🔵 |
| `luxury_tax` | Compara luxury tax y salary cap en el CBA | 1.00 | 0.00 | 1.00 | 0.00 | Local 🔵 |
| `traveling` | Que es una violacion de pasos segun las regla... | 1.00 | 0.00 | 1.00 | 0.00 | Local 🔵 |
| `shot_clock` | Que dice la regla del reloj de posesion? | 1.00 | 0.00 | 1.00 | 0.00 | Local 🔵 |
| `qualifying_offer` | Que dice el CBA sobre qualifying offer? | 1.00 | 0.00 | 1.00 | 0.00 | Local 🔵 |
| `traveling_english` | What is a traveling violation under NBA rules... | 1.00 | 0.00 | 1.00 | 0.00 | Local 🔵 |
| `traveling_false_premise` | La NBA permite siempre dar tres pasos sin bot... | 1.00 | 0.00 | 1.00 | 0.00 | Local 🔵 |
| `luxury_tax_english` | How is the luxury tax threshold different fro... | 1.00 | 0.00 | 1.00 | 0.00 | Local 🔵 |
| `salary_cap_exceptions` | Que excepciones permiten fichar aunque se sup... | 1.00 | 0.00 | 1.00 | 0.00 | Local 🔵 |
| `shot_clock_english` | When must a shot leave the player's hand befo... | 1.00 | 0.00 | 1.00 | 0.00 | Local 🔵 |
| `qualifying_offer_paraphrase` | Que oferta debe recibir un jugador para poder... | 0.25 | 0.00 | 1.00 | 0.00 | Local 🔵 |
| `goaltending_spanish` | Que infraccion se comete si un defensor toca ... | 1.00 | 0.00 | 0.50 | 0.00 | Local 🔵 |
| `right_of_first_refusal` | En que consiste el derecho de tanteo o iguala... | 1.00 | 0.00 | 1.00 | 0.00 | Local 🔵 |
| `flagrant_foul_difference` | Cual es la diferencia entre una falta flagran... | 1.00 | 0.00 | 1.00 | 0.00 | Local 🔵 |
| `bird_rights_explanation` | Como funciona la excepcion de derechos Bird p... | 0.50 | 0.00 | 0.50 | 0.00 | Local 🔵 |
| `backcourt_violation` | Cuando se considera que la pelota ha vuelto a... | 0.00 | 0.00 | 0.00 | 0.00 | Empate ⚪ |
| `trade_exception_rules` | Como funcionan las excepciones generadas tras... | 0.00 | 0.00 | 0.00 | 0.00 | Empate ⚪ |
| `technical_foul_ejection` | Cuantas faltas tecnicas causan la expulsion a... | 1.00 | 0.00 | 0.50 | 0.00 | Local 🔵 |
| `apron_penalties` | Que restricciones o penalizaciones sufren los... | 1.00 | 0.00 | 1.00 | 0.00 | Local 🔵 |
| `clear_path_foul` | Que condiciones deben cumplirse para sanciona... | 0.50 | 0.00 | 1.00 | 0.00 | Local 🔵 |
| `stretch_provision` | Que opcion permite a una franquicia prorratea... | 0.00 | 0.00 | 0.00 | 0.00 | Empate ⚪ |
| `eight_second_rule` | Cuanto tiempo tiene el equipo atacante para p... | 0.00 | 0.00 | 0.00 | 0.00 | Empate ⚪ |
| `moratorium_period` | Que actividades estan prohibidas o restringid... | 0.00 | 0.00 | 0.00 | 0.00 | Empate ⚪ |

---

## 5. Conclusiones para la Defesa del TFM

1. **Precisión Semántica**: Evalúa la capacidad de capturar matices en consultas complejas sobre reglamentos (CBA, Playing Rules).
2. **Latencia vs Privacidad**: Los embeddings locales ofrecen menor latencia de red y total soberanía de datos, mientras que los de Google aprovechan modelos de mayor dimensionalidad.
3. **Recomendación de Arquitectura**: Para un despliegue de producción híbrido en entorno corporativo, se recomienda utilizar el modelo local como fallback de alta velocidad y el modelo de Google para consultas complejas o de alta ambigüedad.
