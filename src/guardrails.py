"""Guardrails: PII redaction, citation grounding, hallucination scoring."""
from __future__ import annotations
from typing import List
from presidio_analyzer import AnalyzerEngine
from presidio_anonymizer import AnonymizerEngine

_analyzer = AnalyzerEngine()
_anonymizer = AnonymizerEngine()


def redact_pii(text: str, language: str = "en") -> str:
    results = _analyzer.analyze(text=text, language=language)
    return _anonymizer.anonymize(text=text, analyzer_results=results).text


def grounded(answer: str, contexts: List[str], threshold: float = 0.3) -> bool:
    """Cheap citation-grounding check: fraction of answer tokens present in context."""
    a_tokens = set(answer.lower().split())
    if not a_tokens:
        return False
    ctx_tokens = set(" ".join(contexts).lower().split())
    overlap = len(a_tokens & ctx_tokens) / len(a_tokens)
    return overlap >= threshold


def hallucination_score(answer: str, contexts: List[str]) -> float:
    """Lower is better. 0 means every answer token appears in context."""
    a_tokens = set(answer.lower().split())
    if not a_tokens:
        return 1.0
    ctx_tokens = set(" ".join(contexts).lower().split())
    novel = a_tokens - ctx_tokens
    return len(novel) / len(a_tokens)
