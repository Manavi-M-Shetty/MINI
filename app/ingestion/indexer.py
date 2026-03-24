# app/ingestion/indexer.py
from __future__ import annotations

import re
from typing import Any, Dict, List, Tuple

from sentence_transformers import SentenceTransformer

from app.config import settings
from app.services.vector_store import vector_store


class DocumentIndexer:
    def __init__(self) -> None:
        self.embedding_model = SentenceTransformer(settings.embedding_model)

    def _use_bge_prefix(self) -> bool:
        name = (settings.embedding_model or "").lower()
        return "bge" in name

    def _embed_texts(self, texts: List[str]) -> List[List[float]]:
        if self._use_bge_prefix():
            texts = [f"passage: {t}" for t in texts]

        emb = self.embedding_model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return emb.tolist()

    def _make_id(self, meta: Dict[str, Any], fallback_i: int) -> str:
        source = str(meta.get("source") or "unknown")
        chunk_index = meta.get("chunk_index", fallback_i)

        # sanitize id
        source = re.sub(r"\s+", "_", source)
        source = source.replace("\\", "/")
        return f"{source}::{chunk_index}"

    def index_documents(self, documents: List[Tuple[str, Dict[str, Any]]]) -> None:
        if not documents:
            return

        texts = [doc[0] for doc in documents]
        metadatas = [doc[1] for doc in documents]

        embeddings = self._embed_texts(texts)

        # Stable IDs prevent duplicates and allow safe re-ingestion/upserts
        ids = [self._make_id(md, i) for i, md in enumerate(metadatas)]

        # Chroma metadata must be scalar; remove None and stringify complex values
        sanitized_metadatas: List[Dict[str, Any]] = []
        for md in metadatas:
            sanitized: Dict[str, Any] = {}
            for key, value in md.items():
                if value is None:
                    sanitized[key] = ""
                elif isinstance(value, (dict, list, set, tuple)):
                    sanitized[key] = str(value)
                else:
                    sanitized[key] = value
            sanitized_metadatas.append(sanitized)

        vector_store.upsert_documents(
            documents=texts,
            embeddings=embeddings,
            metadatas=sanitized_metadatas,
            ids=ids,
        )


indexer = DocumentIndexer()