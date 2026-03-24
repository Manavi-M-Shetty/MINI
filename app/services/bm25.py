# app/services/bm25.py
from __future__ import annotations

import os
import re
import pickle
from typing import Any, Dict, List, Optional, Tuple

from rank_bm25 import BM25Okapi

BM25_PATH = os.getenv("BM25_INDEX_PATH", "bm25_index.pkl")


def _tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", (text or "").lower())


def _match_where(meta: Dict[str, Any], where: Optional[Dict[str, Any]]) -> bool:
    """Minimal where-filter support similar to Chroma for common cases."""
    if not where:
        return True

    if "$and" in where:
        return all(_match_where(meta, w) for w in where["$and"])
    if "$or" in where:
        return any(_match_where(meta, w) for w in where["$or"])

    for k, v in where.items():
        if isinstance(v, dict) and "$eq" in v:
            if meta.get(k) != v["$eq"]:
                return False
        else:
            if meta.get(k) != v:
                return False
    return True


class BM25Service:
    def __init__(self, path: str = BM25_PATH) -> None:
        self.path = path
        self.bm25: Optional[BM25Okapi] = None
        self.docs: List[str] = []
        self.metas: List[Dict[str, Any]] = []
        self._load()

    def _load(self) -> None:
        if not os.path.exists(self.path):
            return
        with open(self.path, "rb") as f:
            payload = pickle.load(f)

        self.docs = payload.get("docs", [])
        self.metas = payload.get("metas", [])
        tokenized = payload.get("tokenized")

        if tokenized is None and self.docs:
            tokenized = [_tokenize(d) for d in self.docs]

        if tokenized:
            self.bm25 = BM25Okapi(tokenized)

    def save(self) -> None:
        tokenized = [_tokenize(d) for d in self.docs]
        payload = {"docs": self.docs, "metas": self.metas, "tokenized": tokenized}
        with open(self.path, "wb") as f:
            pickle.dump(payload, f)

    def build(self, docs: List[str], metas: List[Dict[str, Any]]) -> None:
        self.docs = docs
        self.metas = metas
        tokenized = [_tokenize(d) for d in docs]
        self.bm25 = BM25Okapi(tokenized)
        self.save()

    def query(
        self,
        q: str,
        top_k: int = 10,
        where: Optional[Dict[str, Any]] = None,
    ) -> Tuple[List[str], List[Dict[str, Any]]]:
        if not self.bm25 or not self.docs:
            return [], []

        qt = _tokenize(q)
        if not qt:
            return [], []

        scores = self.bm25.get_scores(qt)

        pre_k = min(len(scores), max(top_k * 5, top_k))
        idx_sorted = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:pre_k]

        out_docs: List[str] = []
        out_metas: List[Dict[str, Any]] = []
        for i in idx_sorted:
            if scores[i] <= 0:
                continue
            meta = self.metas[i]
            if not _match_where(meta, where):
                continue

            out_docs.append(self.docs[i])
            out_metas.append(meta)

            if len(out_docs) >= top_k:
                break

        return out_docs, out_metas


bm25_service = BM25Service()