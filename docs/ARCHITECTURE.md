# Architecture Notes

## Ingestion
- Source: GCS bucket of compliance policies, audit reports, security standards.
- Chunking: 800-char sliding window, 120-char overlap.
- Embedding: Vertex AI `text-embedding-004` (production) or MiniLM (local).
- Storage: Vertex AI Vector Search index (production), FAISS flat (local demo).
- Orchestration: Cloud Composer (Airflow) DAG runs nightly with data-quality gates.

## Retrieval
- Hybrid: dense cosine + BM25, linear fusion with tunable alpha (default 0.55).
- Re-rank: optional cross-encoder rerank on top-50 to top-8.

## Generation
- Model: Gemini 1.5 Pro via Vertex AI.
- Prompt: strict "answer only from context, cite sources" system prompt.
- Guardrails: Presidio PII redaction on input, citation grounding + hallucination score on output.

## Observability
- BigQuery audit table logs question, context doc_ids, answer, scores.
- Cloud Logging captures tracebacks.
- MLflow + Grafana dashboards for release-over-release quality tracking.
