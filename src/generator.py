"""LLM generator wrapper around Gemini 1.5 Pro via Vertex AI."""
from __future__ import annotations
import os
from typing import List
from langchain_google_vertexai import ChatVertexAI
from langchain_core.prompts import ChatPromptTemplate

SYSTEM = (
    "You are a compliance copilot. Answer ONLY using the provided context. "
    "If the answer is not in the context, say you do not know. "
    "Cite sources inline using [source: doc_id]."
)


def build_llm() -> ChatVertexAI:
    return ChatVertexAI(
        model=os.getenv("VERTEX_CHAT_MODEL", "gemini-1.5-pro"),
        project=os.getenv("GCP_PROJECT_ID"),
        location=os.getenv("GCP_REGION", "us-central1"),
        temperature=0.1,
        max_output_tokens=1024,
    )


def answer(question: str, contexts: List[dict]) -> str:
    llm = build_llm()
    context_block = "\n\n".join(
        f"[source: {c['doc_id']}] {c['text']}" for c in contexts
    )
    prompt = ChatPromptTemplate.from_messages(
        [("system", SYSTEM), ("human", "Context:\n{ctx}\n\nQuestion: {q}")]
    )
    chain = prompt | llm
    return chain.invoke({"ctx": context_block, "q": question}).content
