"""Retrievers behind one interface: a local TF-IDF index, or Databricks Vector Search."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

from .config import AgentConfig
from .corpus import Chunk, load_chunks
from .text import analyzer


@dataclass(frozen=True)
class Retrieved:
    chunk_id: str
    title: str
    text: str
    score: float


class Retriever(Protocol):
    def search(self, query: str, k: int) -> list[Retrieved]: ...


class LocalRetriever:
    """Stemmed TF-IDF over the policy chunks. Used in tests, and on workspaces without Vector Search."""

    def __init__(self, chunks: list[Chunk]) -> None:
        self._chunks = chunks
        self._vectorizer = TfidfVectorizer(analyzer=analyzer, sublinear_tf=True)
        self._matrix = self._vectorizer.fit_transform([f"{c.title} {c.text}" for c in chunks])

    def search(self, query: str, k: int) -> list[Retrieved]:
        scores = linear_kernel(self._vectorizer.transform([query]), self._matrix).ravel()
        ranked = scores.argsort()[::-1][:k]
        return [
            Retrieved(self._chunks[i].chunk_id, self._chunks[i].title, self._chunks[i].text, float(scores[i]))
            for i in ranked
            if scores[i] > 0
        ]


class VectorSearchRetriever:
    """Databricks Vector Search: a Delta Sync index over the chunks table, embeddings managed by Databricks."""

    def __init__(self, endpoint: str, index: str, client: Any | None = None) -> None:
        if client is None:
            from databricks.vector_search.client import VectorSearchClient

            client = VectorSearchClient(disable_notice=True)
        self._index = client.get_index(endpoint_name=endpoint, index_name=index)

    def search(self, query: str, k: int) -> list[Retrieved]:
        result = self._index.similarity_search(query_text=query, columns=["chunk_id", "title", "text"], num_results=k)
        rows = result.get("result", {}).get("data_array", [])
        # Each row is [chunk_id, title, text, score].
        return [Retrieved(r[0], r[1], r[2], float(r[3])) for r in rows]


def build_retriever(config: AgentConfig) -> Retriever:
    if config.retriever == "vector_search":
        if not (config.vector_search_endpoint and config.vector_search_index):
            raise ValueError("vector_search needs vector_search_endpoint and vector_search_index")
        return VectorSearchRetriever(config.vector_search_endpoint, config.vector_search_index)
    if config.corpus is not None:
        return LocalRetriever([Chunk(**c) for c in config.corpus])
    return LocalRetriever(load_chunks(config.policies_path))
