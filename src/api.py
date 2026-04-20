"""FastAPI service exposing /ask for the compliance copilot."""
from __future__ import annotations
import os
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from dotenv import load_dotenv
from .retriever import HybridRetriever
from .guardrails import redact_pii, grounded, hallucination_score
from .generator import answer

load_dotenv()

app = FastAPI(title="RAG Compliance Copilot", version="0.1.0")


class Question(BaseModel):
    question: str


class Answer(BaseModel):
    answer: str
    sources: list[str]
    hallucination_score: float
    grounded: bool


# In production this is loaded from a Vertex AI Vector Search endpoint.
# Demo: tiny in-memory corpus with a random-style embedder stub.
import numpy as np
_rng = np.random.default_rng(42)


def _embed_stub(text: str) -> np.ndarray:
    vec = _rng.standard_normal(384).astype("float32")
    return vec / (np.linalg.norm(vec) + 1e-9)


_corpus = [
    {"doc_id": "SOC2-AC-01", "text": "SOC 2 requires quarterly access reviews for all privileged accounts.", "source": "policies/soc2.md"},
    {"doc_id": "HIPAA-PR-04", "text": "HIPAA Privacy Rule requires minimum-necessary disclosure of PHI.", "source": "policies/hipaa.md"},
    {"doc_id": "GDPR-DP-12", "text": "Data subjects have the right to request erasure of their personal data.", "source": "policies/gdpr.md"},
]
_retriever = HybridRetriever(_corpus, _embed_stub, top_k=3)


@app.get("/healthz")
def healthz():
    return {"ok": True}


@app.post("/ask", response_model=Answer)
def ask(q: Question):
    question = redact_pii(q.question)
    if not question.strip():
        raise HTTPException(status_code=400, detail="empty question")
    chunks = _retriever.retrieve(question)
    contexts = [{"doc_id": c.doc_id, "text": c.text} for c in chunks]
    ans = answer(question, contexts) if os.getenv("GCP_PROJECT_ID") else (
        "Demo mode (no GCP credentials). Top context: "
        + contexts[0]["text"] + f" [source: {contexts[0]['doc_id']}]"
    )
    ctx_texts = [c["text"] for c in contexts]
    return Answer(
        answer=ans,
        sources=[c["doc_id"] for c in contexts],
        hallucination_score=hallucination_score(ans, ctx_texts),
        grounded=grounded(ans, ctx_texts),
    )
