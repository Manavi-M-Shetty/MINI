from app.agents.base import BaseAgent

ProductInfoAgent = BaseAgent(
    name="product_info",
    description="Handles product information, policies, guides, and manual queries",
    prompt_instructions=(
        "Use ONLY information from the provided context. "
        "Focus on explicit product information, policies, and procedures. "
        "If the context does not contain the answer, respond with: "
        "'I couldn't find that in the internal company documents.' "
    ),
    retrieval_where=None,
    allowed_doc_types=["pdf", "docx", "json"],
    top_k_retrieval=30,
    top_k_final=8,
    min_rerank_score=None,
)