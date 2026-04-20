"""Ingest policy docs from GCS, chunk them, embed, and write to Vector Search."""
from __future__ import annotations
import os
from typing import Iterable
from google.cloud import storage


def iter_docs(bucket: str, prefix: str = "") -> Iterable[tuple[str, str]]:
    client = storage.Client()
    for blob in client.list_blobs(bucket, prefix=prefix):
        if blob.name.endswith((".md", ".txt", ".pdf")):
            yield blob.name, blob.download_as_text(encoding="utf-8")


def chunk(text: str, size: int = 800, overlap: int = 120) -> list[str]:
    out, i = [], 0
    while i < len(text):
        out.append(text[i : i + size])
        i += size - overlap
    return out
