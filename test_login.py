#!/usr/bin/env python3
"""Test script to diagnose login query issue."""

import os
import sys

# Add project root to path
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from app.services.vector_store import vector_store
from app.services.rag import rag_pipeline
from app.agents.registry import get_agent
from sentence_transformers import SentenceTransformer

def test_vector_retrieval():
    """Test if login content is in vector store."""
    print("=== Testing Vector Retrieval ===")

    emb_model = SentenceTransformer('BAAI/bge-small-en-v1.5')
    query_emb = emb_model.encode(['query: login'], normalize_embeddings=True)[0].tolist()

    results = vector_store.query(query_emb, n_results=3)
    docs = results.get('documents', [[]])[0]
    metas = results.get('metadatas', [[]])[0]
    dists = results.get('distances', [[]])[0]

    print(f"Found {len(docs)} documents")
    for i, (doc, meta, dist) in enumerate(zip(docs, metas, dists)):
        print(f"\n{i+1}. Source: {meta.get('source')}, Distance: {dist:.3f}")
        content = doc[:200].replace('\n', ' ')
        print(f"   Content: {content}...")
        print(f"   Has login: {'login' in doc.lower()}")

def test_rag_pipeline():
    """Test full RAG pipeline."""
    print("\n=== Testing RAG Pipeline ===")

    os.environ['RAG_DEBUG'] = 'true'
    agent = get_agent('general')
    result = rag_pipeline.run('how do I login to the agent desktop', agent)

    is_fallback = result['answer'] == "I couldn't find that in the internal company documents."
    print(f"Is fallback: {is_fallback}")
    print(f"Cached: {result['cached']}")
    print(f"Answer preview: {result['answer'][:200]}")

if __name__ == "__main__":
    test_vector_retrieval()
    test_rag_pipeline()