"""Tests for login query regression."""

import pytest
import os
import sys
from unittest.mock import patch, MagicMock

# Add project root to path
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from app.ingestion.loader import document_loader
from app.services.vector_store import vector_store
from app.services.rag import rag_pipeline, FALLBACK
from app.services.cache import cache_service
from app.agents.registry import get_agent
from sentence_transformers import SentenceTransformer


class TestLoginRegression:
    """Test that login queries work correctly."""

    @pytest.fixture
    def login_doc_content(self):
        """Load the actual DOCX content for testing."""
        text, metadata = document_loader.load_file("docs/AD_UserGuide_v1.4.docx")
        return text, metadata

    def test_docx_contains_login_content(self, login_doc_content):
        """Verify the DOCX contains the expected login content."""
        text, metadata = login_doc_content
        text_lower = text.lower()

        assert "login" in text_lower
        assert "ldap" in text_lower
        assert "station id" in text_lower
        assert "agent desktop" in text_lower

        # Check for the specific login steps
        assert "enter your ldap id" in text_lower
        assert "enter your ldap password" in text_lower
        assert "enter your station id" in text_lower
        assert "click log in" in text_lower

    def test_vector_store_has_login_chunk(self):
        """Test that vector store contains a chunk with login content."""
        emb_model = SentenceTransformer('BAAI/bge-small-en-v1.5')
        query_emb = emb_model.encode(['query: how do I login to the agent desktop'],
                                   normalize_embeddings=True)[0].tolist()

        results = vector_store.query(query_emb, n_results=5)
        docs = results.get('documents', [[]])[0]

        # At least one chunk should contain login-related content
        login_found = False
        for doc in docs:
            doc_lower = doc.lower()
            if ('login' in doc_lower and
                ('ldap' in doc_lower or 'station' in doc_lower)):
                login_found = True
                break

        assert login_found, f"No login content found in top 5 chunks: {[d[:100] for d in docs]}"

    @patch('app.services.llm_google.google_llm.generate')
    def test_rag_pipeline_returns_answer_not_fallback(self, mock_generate):
        """Test that RAG pipeline returns a real answer, not fallback."""
        # Mock the LLM to return a proper answer
        mock_generate.return_value = "To login: 1. Enter LDAP ID [1]. 2. Enter password [1]. 3. Enter station ID [1]. 4. Click login [1]."

        agent = get_agent('general')
        result = rag_pipeline.run('how do I login to the agent desktop', agent)

        assert result['answer'] != FALLBACK
        assert '[1]' in result['answer']  # Should have citations
        assert 'login' in result['answer'].lower()

    def test_rag_pipeline_ignores_cached_fallback(self):
        """Cached fallback should not be reused."""
        query = 'how do I login to the agent desktop'
        normalized_query = query.lower().strip()
        agent = get_agent('general')

        fallback_payload = {
            'answer': FALLBACK,
            'citations': [],
            'agent': agent.name,
            'query_type': 'unknown',
            'cached': False,
        }
        cache_service.set(agent.name, 'default', normalized_query, fallback_payload)

        # Rag should ignore cached fallback and re-run retrieval
        result = rag_pipeline.run(query, agent)
        assert result['answer'] != FALLBACK
        assert result['cached'] is False

    def test_rag_pipeline_with_real_llm(self):
        """Test RAG pipeline with real LLM (may be slow)."""
        agent = get_agent('general')
        result = rag_pipeline.run('how do I login to the agent desktop', agent)

        # Should not be fallback
        assert result['answer'] != "I couldn't find that in the internal company documents."

        # Should contain login-related content
        answer_lower = result['answer'].lower()
        assert 'login' in answer_lower or 'log in' in answer_lower

        # Should have citations
        assert '[1]' in result['answer']

        # Should have evidence section
        assert 'Evidence:' in result['answer']


if __name__ == "__main__":
    pytest.main([__file__, "-v"])