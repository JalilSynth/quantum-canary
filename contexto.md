# contexto.md · Quantum Canary

Archivo vivo de contexto del proyecto (preferencia de Amo: cada proyecto lleva uno).

## Qué es
Tercer proyecto del portafolio de "data scientist agéntico" (después de Sentinel y Lever).
Blockchain + riesgo cuántico: cuánto BTC tiene la llave pública expuesta, cuánto tardaría
migrar a firmas post-cuánticas, cuándo podría llegar el Q-day y un detector "canario" de ataques,
todo consultable por un agente LangGraph y por MCP.

## Decisiones
| Fecha | Decisión |
|---|---|
| 2026-12-12 | Amo eligió Quantum Canary entre 3 ideas (las otras: Q-Day Risk Engine y PQ Signature Lab; el Monte Carlo de Q-day quedó como módulo). |
| 2026-12-12 | Todo gratis: BigQuery sandbox o Kaggle para datos; Ollama/Groq/Gemini free para el LLM; Streamlit Community Cloud para la demo. |
| 2026-12-12 | Datos sintéticos calibrados a cifras públicas (DefiLlama, dic 2026) para que el repo corra sin credenciales; se etiquetan siempre como sintéticos. |
| 2026-12-23 | Amo pidió tenerlo público para darse a conocer: se publica la 0.1 con un aviso al inicio del README (datos sintéticos, SQL sin probar en las tablas reales y qué falta). |
| 2026-12-12 | README, demo y código en inglés; este archivo en español. Commits con autor JalilSynth, sin Co-Authored-By. |

## Estado
| Fase | Contenido | Estado |
|---|---|---|
| 0.1 | Taxonomía de exposición, SQL BigQuery, migración, Q-day, canario + CanaryBench, agente con verificación de números, MCP, consola Streamlit, CLI, notebook, CI, 27 tests | Hecho; publicado en GitHub el 2026-12-23 |
| 0.2 | Correr notebook 01 con datos reales y actualizar cifras del README | Pendiente (Amo: BigQuery sandbox o Kaggle) |
| 0.3 | Grabar replay con un LLM real (`qcanary ask ... --record demo/answers.jsonl`) y desplegar en share.streamlit.io | Pendiente |
| 0.4 | Señales a nivel dirección para el canario (llaves P2PK distintas por día, destinos nuevos) para atrapar stealth-drain y reused-whale | Idea |
| 0.5 | Ethereum (cuentas con llave expuesta = toda cuenta que firmó) | Idea |

## Hechos clave (con fuente)
- Google Quantum AI + Boneh + Drake (arXiv 2603.28846): ECDLP-256 con <1,200 qubits lógicos / <500k físicos, en minutos.
- DefiLlama (dic 2026): 6.57M BTC expuestos (32.6%): 4.69M reutilizadas, 1.69M P2PK, 0.18M Taproot.
- BIP-360 = P2MR (Pay-to-Merkle-Root), propuesta sin activación; BIP-361 propone congelar monedas no migradas.
- P vs NP no es la amenaza; Shor (BQP) sí.

## Cómo correr
`pip install -e ".[agents,demo,dev]"` → `qcanary report`, `qcanary bench`, `qcanary ask "..."`,
`streamlit run streamlit_app.py`, `qcanary mcp`.
