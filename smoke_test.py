#!/usr/bin/env python3
"""Smoke test script for the chatbot."""

import os
import sys
import subprocess

def run_command(cmd, description):
    """Run a command and check for success."""
    print(f"\n=== {description} ===")
    try:
        result = subprocess.run(cmd, shell=True, check=True, capture_output=True, text=True)
        print("✓ SUCCESS")
        return True
    except subprocess.CalledProcessError as e:
        print(f"✗ FAILED: {e}")
        print(f"STDOUT: {e.stdout}")
        print(f"STDERR: {e.stderr}")
        return False

def main():
    """Run full smoke test."""
    print("🚀 Starting Chatbot Smoke Test")

    # Set environment
    os.environ['RAG_DEBUG'] = 'true'

    # 1. Reset and ingest documents
    if not run_command("python scripts/ingest_docs.py --reset", "Reset and ingest documents"):
        return False

    # 2. Run pytest
    if not run_command("python -m pytest test_login_regression.py -v", "Run regression tests"):
        return False

    # 3. Test retrieval debug
    print("\n=== Testing Retrieval Debug ===")
    try:
        from app.services.vector_store import vector_store
        from sentence_transformers import SentenceTransformer

        emb_model = SentenceTransformer('BAAI/bge-small-en-v1.5')
        query_emb = emb_model.encode(['query: login'], normalize_embeddings=True)[0].tolist()

        results = vector_store.query(query_emb, n_results=3)
        docs = results.get('documents', [[]])[0]
        metas = results.get('metadatas', [[]])[0]
        dists = results.get('distances', [[]])[0]

        print(f"Found {len(docs)} chunks for 'login' query:")
        for i, (doc, meta, dist) in enumerate(zip(docs, metas, dists)):
            print(f"  {i+1}. {meta.get('source')} (dist: {dist:.3f})")
            print(f"     {doc[:100]}...")

    except Exception as e:
        print(f"✗ Retrieval test failed: {e}")
        return False

    print("\n✅ All smoke tests passed!")
    return True

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)