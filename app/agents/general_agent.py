from app.agents.base import BaseAgent

GeneralAgent = BaseAgent(
    name="general",
    description="Handles general queries with broad document coverage",
    prompt_instructions=(
        "Use ONLY information from the provided context. "
        "If the context does not contain an answer, respond exactly with: "
        "'I couldn't find that in the internal company documents.' "
    ),
    retrieval_where=None,
    allowed_doc_types=["pdf", "docx", "txt", "md", "json"],
    top_k_retrieval=25,
    top_k_final=6,
    min_rerank_score=None,
)

