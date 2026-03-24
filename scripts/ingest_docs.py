import os
import sys
import argparse
from typing import Any, Dict, List, Tuple

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from app.config import settings
from app.ingestion.loader import document_loader
from app.ingestion.chunker import chunker
from app.ingestion.indexer import indexer
from app.services.vector_store import vector_store
from app.services.bm25 import bm25_service


def reset_collection(reset_bm25: bool = True) -> None:
    try:
        vector_store.client.delete_collection(settings.chroma_collection)
        print(f"Deleted collection: {settings.chroma_collection}")
    except Exception as e:
        print(f"Collection delete skipped: {e}")

    vector_store.collection = vector_store.client.get_or_create_collection(
        name=settings.chroma_collection,
        metadata={"hnsw:space": "cosine"},
    )
    print(f"Ready collection: {settings.chroma_collection}")

    if reset_bm25:
        bm25_path = os.getenv("BM25_INDEX_PATH", "bm25_index.pkl")
        try:
            if os.path.exists(bm25_path):
                os.remove(bm25_path)
                print(f"Deleted BM25 index: {bm25_path}")
        except Exception as e:
            print(f"BM25 delete skipped: {e}")


def ingest_docs(reset: bool = False, build_bm25: bool = True) -> None:
    docs_dir = os.path.join(ROOT, "docs")
    if not os.path.exists(docs_dir):
        print(f"Docs directory not found: {docs_dir}")
        return

    if reset:
        reset_collection(reset_bm25=build_bm25)

    all_chunks: List[Tuple[str, Dict[str, Any]]] = []

    for file_name in os.listdir(docs_dir):
        file_path = os.path.join(docs_dir, file_name)
        if not os.path.isfile(file_path):
            continue

        try:
            text, metadata = document_loader.load_file(file_path)

            # Make source more unique than basename if you later add subfolders
            metadata["source"] = os.path.relpath(file_path, start=docs_dir).replace("\\", "/")

            # IMPORTANT: prevent stale chunks from earlier chunking/doc versions
            try:
                vector_store.delete_where({"source": metadata["source"]})
            except Exception as e:
                print(f"Delete-by-source skipped for {metadata['source']}: {e}")

            chunks = chunker.chunk_text(text, metadata)

            # Index per-file (after delete) for safe incremental re-ingestion
            indexer.index_documents(chunks)

            all_chunks.extend(chunks)
            print(f"Replaced+indexed {len(chunks)} chunks from {file_name}")

        except Exception as e:
            print(f"Error loading {file_name}: {e}")

    if not all_chunks:
        print("No documents to index")
        return

    print(f"Indexed {len(all_chunks)} total chunks into collection={settings.chroma_collection}")

    # Build BM25 from the same chunks
    if build_bm25:
        texts = [t for (t, _m) in all_chunks if t and t.strip()]
        metas = [m for (t, m) in all_chunks if t and t.strip()]
        bm25_service.build(texts, metas)
        print(f"Built BM25 index with {len(texts)} chunks")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--reset", action="store_true", help="Delete and recreate the Chroma collection before indexing")
    parser.add_argument("--no-bm25", action="store_true", help="Skip building BM25 index")
    args = parser.parse_args()

    ingest_docs(reset=args.reset, build_bm25=(not args.no_bm25))