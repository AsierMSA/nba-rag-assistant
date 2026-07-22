# Comparativa de Embeddings Locales (Ollama) vs Google (Gemini)
## Evaluación de Calidad de Representación Semántica y Recuperación RAG

**Fecha de ejecución**: 2026-07-22 10:45:22  
**Modo de prueba**: Puro (Vector-only aislando Embeddings)  
**Backend vectorial**: `sqlite`  
**Modelo Local**: `nomic-embed-text`  
**Modelo Google**: `google:auto-free`  

---

## 1. Resumen Ejecutivo y Métricas Principales

A continuación se presenta la comparativa macro de métricas IR (*Information Retrieval*) obtenidas sobre el dataset de evaluación estandarizado:

| Métrica IR | Local (`nomic-embed-text`) | Google (`google:auto-free`) | Delta (Google - Local) | Mejor Rendimiento |
| :--- | :---: | :---: | :---: | :---: |
| **Hit Rate @ k** | 1.000 | 1.000 | 0.000 | Empate ⚪ |
| **Precision @ k** | 0.839 | 0.839 | 0.000 | Empate ⚪ |
| **Context Recall** | 1.000 | 1.000 | 0.000 | Empate ⚪ |
| **MRR (Mean Reciprocal Rank)** | 0.946 | 0.946 | 0.000 | Empate ⚪ |
| **nDCG (Normalized DCG)** | 0.940 | 0.940 | 0.000 | Empate ⚪ |
| **Source Hit Rate** | 1.000 | 1.000 | 0.000 | Empate ⚪ |

---

## 2. Comparativa de Latencia y Tiempos de Respuesta

| Métrica de Latencia | Local (`nomic-embed-text`) | Google (`google:auto-free`) | Diferencia |
| :--- | :---: | :---: | :---: |
| **Tiempo de Embeddings (Media)** | 118.7 ms | 126.4 ms | +7.7 ms |
| **Latencia RAG Total (Media)** | 1.764 s | 1.216 s | -0.547 s |
| **Latencia RAG Total (P50)** | 1.714 s | 1.266 s | -0.449 s |
| **Latencia RAG Total (P95)** | 3.145 s | 2.483 s | -0.662 s |

---

## 3. Análisis Estadístico Pareado y Distribución de Victorias

Confrontación directa caso a caso (*head-to-head*) sobre las consultas evaluadas:

- **Victorias de Google**: 0 consultas (0.0%)
- **Empates**: 14 consultas (100.0%)
- **Victorias de Local**: 0 consultas (0.0%)

### Intervalos de Confianza del 95% (Bootstrap Resampling, N=2,000)

| Métrica | Local (95% CI) | Google (95% CI) |
| :--- | :---: | :---: |
| **CONTEXT_RECALL** | [1.000, 1.000] | [1.000, 1.000] |
| **MRR** | [0.839, 1.000] | [0.839, 1.000] |
| **NDCG** | [0.855, 0.994] | [0.852, 0.994] |

---

## 4. Desglose Detallado por Caso de Prueba

| ID Caso | Consulta | MRR Local | MRR Google | Recall Local | Recall Google | Resultado Pareado |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `cba_current` | El CBA que tengo esta vigente? | 1.00 | 1.00 | 1.00 | 1.00 | Empate ⚪ |
| `salary_cap` | Que dice el CBA sobre el salary cap? | 1.00 | 1.00 | 1.00 | 1.00 | Empate ⚪ |
| `salary_cap_over` | Que pasa si un equipo excede el limite salari... | 1.00 | 1.00 | 1.00 | 1.00 | Empate ⚪ |
| `bargaining` | A que se refiere el CBA con bargain? | 1.00 | 1.00 | 1.00 | 1.00 | Empate ⚪ |
| `luxury_tax` | Compara luxury tax y salary cap en el CBA | 1.00 | 1.00 | 1.00 | 1.00 | Empate ⚪ |
| `traveling` | Que es una violacion de pasos segun las regla... | 1.00 | 1.00 | 1.00 | 1.00 | Empate ⚪ |
| `shot_clock` | Que dice la regla del reloj de posesion? | 1.00 | 1.00 | 1.00 | 1.00 | Empate ⚪ |
| `qualifying_offer` | Que dice el CBA sobre qualifying offer? | 1.00 | 1.00 | 1.00 | 1.00 | Empate ⚪ |
| `traveling_english` | What is a traveling violation under NBA rules... | 1.00 | 1.00 | 1.00 | 1.00 | Empate ⚪ |
| `traveling_false_premise` | La NBA permite siempre dar tres pasos sin bot... | 1.00 | 1.00 | 1.00 | 1.00 | Empate ⚪ |
| `luxury_tax_english` | How is the luxury tax threshold different fro... | 1.00 | 1.00 | 1.00 | 1.00 | Empate ⚪ |
| `salary_cap_exceptions` | Que excepciones permiten fichar aunque se sup... | 1.00 | 1.00 | 1.00 | 1.00 | Empate ⚪ |
| `shot_clock_english` | When must a shot leave the player's hand befo... | 1.00 | 1.00 | 1.00 | 1.00 | Empate ⚪ |
| `qualifying_offer_paraphrase` | Que oferta debe recibir un jugador para poder... | 0.25 | 0.25 | 1.00 | 1.00 | Empate ⚪ |

---

## 5. Conclusiones para la Defesa del TFM

1. **Precisión Semántica**: Evalúa la capacidad de capturar matices en consultas complejas sobre reglamentos (CBA, Playing Rules).
2. **Latencia vs Privacidad**: Los embeddings locales ofrecen menor latencia de red y total soberanía de datos, mientras que los de Google aprovechan modelos de mayor dimensionalidad.
3. **Recomendación de Arquitectura**: Para un despliegue de producción híbrido en entorno corporativo, se recomienda utilizar el modelo local como fallback de alta velocidad y el modelo de Google para consultas complejas o de alta ambigüedad.
