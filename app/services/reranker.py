from __future__ import annotations

from typing import Any, Dict, List, Tuple

from sentence_transformers import CrossEncoder
from app.config import settings


class Reranker:
    def __init__(self) -> None:
        self.model = CrossEncoder(settings.reranker_model)

    def rerank(
        self,
        query: str,
        documents: List[str],
        metadatas: List[Dict[str, Any]],
        top_k: int,
    ) -> List[Tuple[str, Dict[str, Any], float]]:
        if not documents:
            return []

        pairs = [[query, doc] for doc in documents]
        scores = self.model.predict(pairs)

        results = list(zip(documents, metadatas, scores))
        results.sort(key=lambda x: float(x[2]), reverse=True)
        return results[:top_k]

    def score_lines(self, query: str, lines: List[str]) -> List[float]:
        """Semantic score per line using cross-encoder."""
        if not lines:
            return []
        pairs = [[query, ln] for ln in lines]
        scores = self.model.predict(pairs)
        return [float(s) for s in scores]


reranker = Reranker()