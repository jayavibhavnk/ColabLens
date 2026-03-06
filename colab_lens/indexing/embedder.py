"""Generate embeddings via OpenAI, with batching and caching."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Optional

import tiktoken
from openai import OpenAI

from ..config import cfg


class Embedder:
    def __init__(self, api_key: Optional[str] = None):
        self.client = OpenAI(api_key=api_key or cfg.openai_api_key)
        self.model = cfg.embedding_model
        self.dims = cfg.embedding_dimensions
        self._enc = tiktoken.encoding_for_model(self.model)
        self._cache_dir = cfg.index_dir / "embed_cache"
        self._cache_dir.mkdir(parents=True, exist_ok=True)

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of texts, using disk cache to skip redundant calls."""
        results: list[Optional[list[float]]] = [None] * len(texts)
        to_fetch: list[tuple[int, str]] = []

        for i, text in enumerate(texts):
            cached = self._cache_get(text)
            if cached is not None:
                results[i] = cached
            else:
                truncated = self._truncate(text)
                to_fetch.append((i, truncated))

        if to_fetch:
            batch_texts = [t for _, t in to_fetch]
            embeddings = self._call_api(batch_texts)
            for (orig_idx, _), emb in zip(to_fetch, embeddings):
                results[orig_idx] = emb
                self._cache_put(texts[orig_idx], emb)

        return results  # type: ignore[return-value]

    def embed_text(self, text: str) -> list[float]:
        return self.embed_texts([text])[0]

    # ------------------------------------------------------------------
    def _call_api(self, texts: list[str]) -> list[list[float]]:
        """Call OpenAI API in chunks of 2048 inputs max."""
        all_embeddings: list[list[float]] = []
        chunk_size = 2048
        for start in range(0, len(texts), chunk_size):
            chunk = texts[start : start + chunk_size]
            resp = self.client.embeddings.create(input=chunk, model=self.model)
            all_embeddings.extend([d.embedding for d in resp.data])
        return all_embeddings

    def _truncate(self, text: str, max_tokens: int = 8000) -> str:
        tokens = self._enc.encode(text)
        if len(tokens) > max_tokens:
            tokens = tokens[:max_tokens]
            return self._enc.decode(tokens)
        return text

    def _cache_key(self, text: str) -> str:
        return hashlib.sha256((self.model + text).encode()).hexdigest()

    def _cache_get(self, text: str) -> Optional[list[float]]:
        p = self._cache_dir / f"{self._cache_key(text)}.json"
        if p.exists():
            return json.loads(p.read_text())
        return None

    def _cache_put(self, text: str, embedding: list[float]):
        p = self._cache_dir / f"{self._cache_key(text)}.json"
        p.write_text(json.dumps(embedding))

    def count_tokens(self, text: str) -> int:
        return len(self._enc.encode(text))
